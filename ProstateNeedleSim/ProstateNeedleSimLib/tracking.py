"""Points and surfaces that follow the simulated tissue (display, targets)."""
from __future__ import annotations
import numpy as np

# ----------------------------------------------------------------------------
# Surface warping (display): move segment surface vertices with the particles
# ----------------------------------------------------------------------------
class SurfaceWarper:
    """Interpolates particle displacements onto surface vertices of the same segment
    (inverse-distance weights over the k nearest particles, computed once)."""

    def __init__(self, model: PelvisModel, segment_name, vertices_ras, k=8):
        from scipy.spatial import cKDTree
        labels = [i for i, L in enumerate(model.labels) if L["seg"]["name"] == segment_name]
        pidx = np.flatnonzero(np.isin(model.label, labels))
        self.ok = len(pidx) >= 1
        self.rest = np.asarray(vertices_ras, np.float64)
        if not self.ok:
            return
        k = min(k, len(pidx))
        d, nn = cKDTree(model.ras0[pidx]).query(self.rest, k=k)
        if k == 1:
            d, nn = d[:, None], nn[:, None]
        w = 1.0 / np.maximum(d, 0.25 * model.h_mm) ** 2
        self.w = (w / w.sum(1, keepdims=True)).astype(np.float32)
        self.idx = pidx[nn]

    def warp(self, disp_mm):
        """disp_mm: (n_particles, 3) displacement in RAS mm -> deformed vertices (RAS mm)."""
        if not self.ok:
            return self.rest
        u = np.einsum("vk,vkc->vc", self.w, disp_mm[self.idx])
        return self.rest + u




class DisplacementField:
    """Particle displacements resampled on a regular RAS grid covering the tissue (inverse-distance weights
    over the k nearest particles in the reference configuration, computed once). Grid nodes farther from
    the nearest particle than that particle's spacing (outside the tissue) get zero displacement.
    Used to show the deformation as a Slicer grid transform (reference -> deformed)."""

    def __init__(self, model, spacing_mm=3.0, k=8):
        from scipy.spatial import cKDTree
        X = model.ras0
        h = np.asarray(getattr(model, "h_p", np.full(len(X), model.h_mm)), np.float64)
        self.spacing = float(spacing_mm)
        lo = np.floor(X.min(0) / self.spacing) * self.spacing
        hi = np.ceil(X.max(0) / self.spacing) * self.spacing
        self.origin = lo
        self.dims = (np.round((hi - lo) / self.spacing).astype(int) + 1)          # (ni, nj, nk) along R, A, S
        ii = [lo[c] + self.spacing * np.arange(self.dims[c]) for c in range(3)]
        # node order: R fastest (VTK image point order), array shape (nk, nj, ni)
        S, A, R = np.meshgrid(ii[2], ii[1], ii[0], indexing="ij")
        nodes = np.column_stack([R.ravel(), A.ravel(), S.ravel()])
        k = min(k, len(X))
        d, nn = cKDTree(X).query(nodes, k=k)
        if k == 1:
            d, nn = d[:, None], nn[:, None]
        self.inside = d[:, 0] <= h[nn[:, 0]]
        w = 1.0 / np.maximum(d, 0.25 * model.h_mm) ** 2
        self.w = (w / w.sum(1, keepdims=True)).astype(np.float32)
        self.idx = nn

    def evaluate(self, disp_mm):
        """disp_mm (n_particles, 3) -> displacement on the grid, shape (nk, nj, ni, 3) (S, A, R order), mm."""
        u = np.einsum("vk,vkc->vc", self.w, np.asarray(disp_mm, np.float32)[self.idx])
        u[~self.inside] = 0.0
        ni, nj, nk = self.dims
        return u.reshape(nk, nj, ni, 3)


class TissuePoint:
    """A point embedded in the tissue (e.g. the target): it follows the k nearest particles
    of the structure it lies in (inverse-distance weights).

    attach(pos, x_ras) anchors it at pos given the current particle positions x_ras;
    position(x_ras) returns where it is now. If no tissue is within max_dist_mm it stays fixed.
    """

    def __init__(self, model, k=8, max_dist_mm=10.0):
        from scipy.spatial import cKDTree
        self.model, self.k, self.max_dist = model, k, max_dist_mm
        self._cKDTree = cKDTree
        self.p0 = None; self.idx = None; self.w = None; self.base = None; self.structure = None

    def attach(self, pos, x_ras):
        pos = np.asarray(pos, float)
        m = self.model
        d0, i0 = self._cKDTree(x_ras).query(pos)
        self.p0 = pos.copy()
        if d0 > self.max_dist:
            self.idx = None; self.structure = None
            return None
        seg_name = m.labels[m.label[i0]]["seg"]["name"]
        same = np.flatnonzero(np.isin(m.label, [i for i, L in enumerate(m.labels) if L["seg"]["name"] == seg_name]))
        k = min(self.k, len(same))
        d, nn = self._cKDTree(x_ras[same]).query(pos, k=k)
        d, nn = np.atleast_1d(d), np.atleast_1d(nn)
        w = 1.0 / np.maximum(d, 0.25 * m.h_mm) ** 2
        self.idx = same[nn]; self.w = w / w.sum(); self.base = x_ras[self.idx].copy()
        self.structure = seg_name
        return seg_name

    def position(self, x_ras):
        if self.idx is None:
            return self.p0.copy()
        return self.p0 + self.w @ (x_ras[self.idx] - self.base)

    def reference_position(self):
        """Where this tissue point is in the undeformed (rest / planning) anatomy."""
        return self.position(self.model.ras0)

    def attach_reference(self, ref_pos):
        """Attach at a point given in the undeformed (planning) anatomy."""
        return self.attach(ref_pos, self.model.ras0)
