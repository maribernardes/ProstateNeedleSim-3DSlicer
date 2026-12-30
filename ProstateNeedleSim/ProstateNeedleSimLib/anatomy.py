"""Anatomy model: particles, materials, bone surface and anchors built from a segmentation
and an anatomy configuration (JSON). Independent of the tissue solver and of Slicer."""
from __future__ import annotations
import copy, json, time
import numpy as np
from .seg_io import read_seg_nrrd
from .config import apply_profile

# ----------------------------------------------------------------------------
# Config helpers
# ----------------------------------------------------------------------------
def _match(name, patterns):
    n = name.lower()
    return any(p.lower() in n for p in patterns)


def lame(mat):
    if mat["model"] == "fluid":
        return 0.0, float(mat["bulk_modulus"])
    E, nu = float(mat["E"]), float(mat["nu"])
    return E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))


def wave_speed(mat):
    mu, lam = lame(mat)
    return np.sqrt((lam + 2 * mu) / float(mat["rho"])) if mat["model"] != "fluid" else np.sqrt(lam / float(mat["rho"]))


# ----------------------------------------------------------------------------
# Model builder
# ----------------------------------------------------------------------------
class PelvisModel:
    """Particles, materials, bone SDF and anchors built from a segmentation."""

    def __init__(self, seg_path, config_path, dx_mm=5.0, ppc=2, pad_cells=3, log=print, target_ras=None,
                 entry_point_ras=None):
        from scipy import ndimage as ndi
        self.ndi, self.log = ndi, log
        t0 = time.time()
        # config_path: a path or a dict (e.g. from load_config); the grid profile for dx_mm is merged once
        self.cfg = copy.deepcopy(config_path) if isinstance(config_path, dict) else json.load(open(config_path))
        self.config_warning = apply_profile(self.cfg, dx_mm)
        if self.config_warning:
            log(f"[pelvis] WARNING: {self.config_warning}")
        self.data, self.ijk2lps, self.segments = read_seg_nrrd(seg_path)
        self.ijk2ras = np.diag([-1, -1, 1, 1]) @ self.ijk2lps
        self.ras2ijk = np.linalg.inv(self.ijk2ras)
        self.spacing = np.linalg.norm(self.ijk2ras[:3, :3], axis=0)
        self.shape = self.data.shape[1:]
        self.dx_mm, self.ppc, self.h_mm = float(dx_mm), int(ppc), float(dx_mm) / ppc
        self._classify()
        self._build_labels()
        # multi-level grid (config "refinement"): fine around the planned needle path and the structures listed
        rcfg = self.cfg.get("refinement", {}) or {}
        self.hier = None
        self.plev = None
        if rcfg.get("enabled", False) and int(rcfg.get("levels", 1)) > 1:
            self._build_particles_ml(pad_cells, rcfg, target_ras, entry_point_ras)
        else:
            self._build_particles(pad_cells)
        self._build_bone_sdf()
        if self.hier is not None:
            self._finalize_ml(rcfg)
        self._build_anchors()
        self._build_boundary_pins()
        log(f"[pelvis] model built in {time.time() - t0:.1f} s: {self.n} particles, "
            f"grid {self.n_grid}^3 at dx={self.dx_mm} mm, {len(self.anchor_p)} anchor springs, "
            f"{int(self.fixed.sum())} pinned particles")

    # --- segment roles -----------------------------------------------------
    def _classify(self):
        cfg = self.cfg
        self.mask_cache = {}
        for s in self.segments:
            entry = next((e for e in cfg["segments"] if _match(s["name"], e["match"])), cfg["default"])
            s["role"] = entry.get("role", "soft")
            s["material"] = entry.get("material", cfg["default"]["material"])
            s["priority"] = entry.get("priority", cfg["default"]["priority"])
            s["hollow"] = entry.get("hollow")
        roles = {}
        for s in self.segments:
            roles.setdefault(s["role"], []).append(s["name"])
        for r, names in roles.items():
            self.log(f"[pelvis] {r}: {', '.join(names)}")

    def seg_mask(self, s):
        key = s["name"]
        if key not in self.mask_cache:
            self.mask_cache[key] = self.data[s["layer"]] == s["value"]
        return self.mask_cache[key]

    def find(self, pattern):
        return [s for s in self.segments if pattern.lower() in s["name"].lower()]

    # --- native-resolution label volume -------------------------------------
    def _build_labels(self):
        ndi = self.ndi
        self.rigid = np.zeros(self.shape, bool)
        for s in self.segments:
            if s["role"] == "rigid":
                self.rigid |= self.seg_mask(s)
        # soft label volume: paint in ascending priority (higher priority wins)
        self.labels = []          # list of dicts: name, material, color, seg
        lab = np.zeros(self.shape, np.int16)
        soft = sorted([s for s in self.segments if s["role"] == "soft"], key=lambda s: s["priority"])
        for s in soft:
            m = self.seg_mask(s)
            self.labels.append(dict(name=s["name"], material=s["material"], color=s["color"], seg=s))
            lab[m] = len(self.labels)
            if s.get("hollow"):
                inner = ndi.distance_transform_edt(m, sampling=self.spacing) > float(s["hollow"]["wall_mm"])
                self.labels.append(dict(name=s["name"] + " (contents)", material=s["hollow"]["core_material"],
                                        color=[0.95, 0.95, 0.4], seg=s))
                lab[inner & (lab == len(self.labels) - 1)] = len(self.labels)
        lab[self.rigid] = 0       # bone wins over any overlapping soft tissue
        self.label_vol = lab

    # --- particles -------------------------------------------------------------
    def ras_to_ijk(self, ras):
        return ras @ self.ras2ijk[:3, :3].T + self.ras2ijk[:3, 3]

    def ijk_to_ras(self, ijk):
        return ijk @ self.ijk2ras[:3, :3].T + self.ijk2ras[:3, 3]

    def _uniform_lattice(self, h):
        """Particle lattice of spacing h (mm) over the labelled tissue: RAS positions and label indices."""
        idx = np.argwhere(self.label_vol > 0)
        corners = self.ijk_to_ras(np.array([idx.min(0), idx.max(0)], float))
        lo, hi = corners.min(0) - 1.0, corners.max(0) + 1.0
        g = [np.arange(a + h / 2, b, h) for a, b in zip(lo, hi)]
        pts = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
        ijk = np.rint(self.ras_to_ijk(pts)).astype(int)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        pts, ijk = pts[ok], ijk[ok]
        lbl = self.label_vol[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        keep = lbl > 0
        if self.rigid.any():      # drop lattice points that fall inside bone after interpolation
            keep &= ~self.rigid[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
        return pts[keep], lbl[keep].astype(np.int32) - 1

    def _build_particles(self, pad_cells):
        h = self.h_mm
        self.ras0, self.label = self._uniform_lattice(h)      # initial particle positions (RAS mm), labels
        self.n = len(self.ras0)
        self.h_p = np.full(self.n, h, np.float32)        # particle spacing (mm) of each particle
        dx = self.dx_mm
        ext = self.ras0.max(0) - self.ras0.min(0)
        self.n_grid = int(np.ceil(ext.max() / dx)) + 2 * pad_cells + 1
        self.origin_ras = self.ras0.min(0) - pad_cells * dx
        self._particle_materials()

    def _particle_materials(self):
        # per-particle material
        mats = self.cfg["materials"]
        self.mu = np.zeros(self.n, np.float32); self.lam = np.zeros(self.n, np.float32)
        self.rho = np.zeros(self.n, np.float32); self.model_id = np.zeros(self.n, np.int32)
        cmax = 0.0
        # selective mass scaling: a material whose wave speed exceeds simulation.max_wave_speed_m_s gets
        # the density that brings it down to the cap (a larger stable time step; the stiffness is unchanged,
        # so the quasi-static response is nearly the same). null = off
        ccap = self.cfg.get("simulation", {}).get("max_wave_speed_m_s")
        self.density_scaled = {}
        for li, L in enumerate(self.labels):
            sel = self.label == li
            if not sel.any():
                continue
            mat = mats[L["material"]]
            mu, lam = lame(mat)
            rho, c = float(mat["rho"]), wave_speed(mat)
            if ccap and c > float(ccap):
                rho = rho * (c / float(ccap)) ** 2; c = float(ccap)
                self.density_scaled[L["material"]] = rho / float(mat["rho"])
            self.mu[sel], self.lam[sel], self.rho[sel] = mu, lam, rho
            self.model_id[sel] = 1 if mat["model"] == "fluid" else 0
            cmax = max(cmax, c)
            L["count"] = int(sel.sum())
        self.c_max = cmax
        for m, f in self.density_scaled.items():
            self.log(f"[pelvis] {m}: density x {f:.2f} (wave speed capped at {float(ccap):.1f} m/s)")
        # simulation frame: cubic grid (origin_ras, n_grid set by the seeding)
        self.x0 = ((self.ras0 - self.origin_ras) / 1000.0).astype(np.float32)
        self.vol = ((self.h_p.astype(np.float64) / 1000.0) ** 3).astype(np.float32)
        self.mass = (self.rho * self.vol).astype(np.float32)
        counts = ", ".join(f"{L['name']}: {L.get('count', 0)}" for L in self.labels if L.get("count"))
        self.log(f"[pelvis] particles per label: {counts}")

    # --- multi-level grid ------------------------------------------------------
    def refinement_paths(self, target_ras=None, entry_point_ras=None):
        """Planned needle path(s) used for the refinement: (start, end) RAS mm segments from below the skin
        entry to beyond the target. Default target and direction from the needle config."""
        ncfg = self.cfg.get("needle", {})
        ecfg = ncfg.get("entry", {})
        if target_ras is None:
            dt = ncfg.get("default_target", {"segment": "prostate", "offset_mm": [0, 0, 0]})
            m = np.zeros(self.shape, bool)
            for sg in self.find(dt.get("segment", "prostate")):
                m |= self.seg_mask(sg)
            if not m.any():
                return []
            target_ras = self.ijk_to_ras(np.argwhere(m).mean(0)) + np.asarray(dt.get("offset_mm", [0, 0, 0]), float)
        t = np.asarray(target_ras, float)
        d = np.asarray(ecfg.get("direction", [0, 0, 1]), float)
        if entry_point_ras is not None and np.linalg.norm(t - np.asarray(entry_point_ras, float)) >= 1.0:
            d = t - np.asarray(entry_point_ras, float)
        d = d / np.linalg.norm(d)
        e = self.find_skin_entry(t, d, skin=ecfg.get("skin_segment", "skin"), gap_mm=0.0)
        if e is None:
            e = t - 80.0 * d
        rc = self.cfg.get("refinement", {})
        beyond = float(rc.get("beyond_target_mm", 20.0))
        self._path_dir = d
        return [(e - 10.0 * d, t + beyond * d)]

    def _build_particles_ml(self, pad_cells, rcfg, target_ras, entry_point_ras):
        from .solvers.multilevel import Hierarchy, desired_levels
        assert self.ppc == 2, "the multi-level grid seeds 2 particles per cell and direction"
        nlev = int(rcfg.get("levels", 3)); dx = self.dx_mm; blk = 2 ** (nlev - 1)
        idx = np.argwhere(self.label_vol > 0)
        corners = self.ijk_to_ras(np.array([idx.min(0), idx.max(0)], float))
        lo, hi = corners.min(0) - 1.0, corners.max(0) + 1.0
        # padding: pad_cells cells of the coarsest level on each side (coarse stencils stay inside the domain)
        n0 = int(np.ceil(((hi - lo).max() / dx + 2 * pad_cells * blk) / blk)) * blk
        self.origin_ras = lo - pad_cells * blk * dx
        self.n_grid = n0 + 1                                   # finest lattice (bone SDF, edges)
        # desired level of each finest cell
        self.refine_paths = self.refinement_paths(target_ras, entry_point_ras)
        segs = [((a - self.origin_ras) / 1000.0, (b - self.origin_ras) / 1000.0) for a, b in self.refine_paths]
        radii = [float(r) / 1000.0 for r in rcfg.get("path_radius_mm", [])]
        cc = (np.indices((n0, n0, n0)).reshape(3, -1).T + 0.5) * dx + self.origin_ras
        cijk = np.rint(self.ras_to_ijk(cc)).astype(int)
        cok = np.all((cijk >= 0) & (cijk < self.shape), axis=1)
        structs = []
        for name, margins in (rcfg.get("structures", {}) or {}).items():
            m = np.zeros(self.shape, bool)
            for sg in self.find(name):
                m |= self.seg_mask(sg)
            if not m.any():
                continue
            mc = np.zeros(len(cc), bool)
            mc[cok] = m[cijk[cok, 0], cijk[cok, 1], cijk[cok, 2]]
            structs.append((mc.reshape(n0, n0, n0), [float(r) / 1000.0 for r in margins]))
        del cc
        want = desired_levels(n0, dx / 1000.0, nlev, segs, radii, structs)
        # optional extra refinement around the skin entry (the perineum deforms widely before the skin puncture)
        er = [float(r) / 1000.0 for r in rcfg.get("entry_radius_mm", []) or []]
        if er and self.refine_paths:
            e = (self.refine_paths[0][0] + 10.0 * self._path_dir - self.origin_ras) / 1000.0
            want = np.minimum(want, desired_levels(n0, dx / 1000.0, nlev, [(e, e)], er))
        self.hier = Hierarchy(want, dx / 1000.0, nlev)

        def inside(X):
            ras = X.astype(np.float64) * 1000.0 + self.origin_ras
            ijk = np.rint(self.ras_to_ijk(ras)).astype(int)
            ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
            keep = np.zeros(len(X), bool)
            ii = ijk[ok]
            keep[ok] = (self.label_vol[ii[:, 0], ii[:, 1], ii[:, 2]] > 0) & ~self.rigid[ii[:, 0], ii[:, 1], ii[:, 2]]
            return keep
        X, LV, H = self.hier.seed(inside, margin=float(rcfg.get("particle_margin_mm", 3.0)) / 1000.0)
        self.ras0 = X.astype(np.float64) * 1000.0 + self.origin_ras
        ijk = np.rint(self.ras_to_ijk(self.ras0)).astype(int)
        self.label = self.label_vol[ijk[:, 0], ijk[:, 1], ijk[:, 2]].astype(np.int32) - 1
        self.n = len(self.ras0)
        self.plev = LV.astype(np.int32)
        self.h_p = (H * 1000.0).astype(np.float32)
        self._particle_materials()
        self.log(f"[pelvis] multi-level grid: {nlev} levels {[dx * 2 ** L for L in range(nlev)]} mm; particles "
                 f"per level {[int((self.plev == L).sum()) for L in range(nlev)]}; finest cells per level "
                 f"{[int((self.hier.act == L).sum()) for L in range(nlev)]}")

    def in_bone(self, ras):
        """True where the RAS point(s) lie inside a rigid (bone) segment (nearest voxel)."""
        P = np.atleast_2d(np.asarray(ras, float))
        ijk = np.rint(self.ras_to_ijk(P)).astype(int)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        out = np.zeros(len(P), bool)
        out[ok] = self.rigid[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
        return out if np.ndim(ras) > 1 else bool(out[0])

    def bone_on_path(self, a_ras, b_ras, step_mm=0.5):
        """Length (mm) of the straight segment a-b inside bone, and the first point in bone (or None)."""
        a, b = np.asarray(a_ras, float), np.asarray(b_ras, float)
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_mm)) + 1)
        pts = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
        hit = self.in_bone(pts)
        if not hit.any():
            return 0.0, None
        return float(hit.sum() * np.linalg.norm(b - a) / (n - 1)), pts[np.argmax(hit)]

    def path_levels(self, a_ras, b_ras, step_mm=1.0):
        """Grid level of the finest cells along the segment a-b (RAS mm); zeros for a uniform grid."""
        a, b = np.asarray(a_ras, float), np.asarray(b_ras, float)
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / step_mm)) + 1)
        P = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
        if self.hier is None:
            return np.zeros(n, int)
        c = np.clip(np.floor((P - self.origin_ras) / self.dx_mm).astype(int), 0, self.hier.n0 - 1)
        return self.hier.act[c[:, 0], c[:, 1], c[:, 2]].astype(int)

    def level_summary(self):
        """Short text: particles per grid level (multi-level) or the uniform spacing."""
        if self.hier is None:
            return f"uniform {self.dx_mm:g} mm grid"
        sp = " / ".join(f"{self.dx_mm * 2 ** L:g}" for L in range(self.hier.nlev))
        cnt = " / ".join(f"{int((self.plev == L).sum()):,}" for L in range(self.hier.nlev))
        return f"multi-level grid {sp} mm ({cnt} particles)"

    def _finalize_ml(self, rcfg):
        h = self.hier
        h.finalize(self.x0, self.plev, motion=float(rcfg.get("particle_margin_mm", 3.0)) / 1000.0)
        P = np.rint(h.node_x / h.dx0).astype(int)
        if self.sdf is not None:
            ng = self.n_grid
            fl = (P[:, 0] * ng + P[:, 1]) * ng + P[:, 2]
            self.node_sdf = self.sdf[fl].copy(); self.node_sdf_grad = self.sdf_grad[fl].copy()
        self.log(f"[pelvis] multi-level grid: {h.n_nodes} lattice nodes ({int(h.real.sum())} real), "
                 f"{len(h.cons_src)} constraint weights")

    def sim_to_ras(self, x):
        return np.asarray(x, np.float64) * 1000.0 + self.origin_ras

    def ras_to_sim(self, ras):
        return ((np.asarray(ras, np.float64) - self.origin_ras) / 1000.0).astype(np.float32)

    def surface_slope(self, L, p_ras, d, sigma_mm=2.0, search_mm=10.0, max_slope=1.0):
        """Slope of the surface of label L (index into self.labels) where the line p + t d enters it,
        from the segmentation (reference configuration, independent of the MPM grid). The entry is the
        not-L -> L crossing along +d closest to p within +/- search_mm. The normal is the gradient of the
        indicator smoothed with a Gaussian (sigma_mm). Returns g (RAS, perpendicular to d): the surface
        is s = g.l locally (s along d, l lateral), i.e. it recedes toward +g, and |g| = tan(angle between
        the surface normal and d), capped at max_slope. None if no crossing is found."""
        d = np.asarray(d, float) / np.linalg.norm(d)
        t = np.arange(-search_mm, search_mm + 1e-9, 0.25)
        ijk = np.rint(self.ras_to_ijk(p_ras[None, :] + t[:, None] * d[None, :])).astype(int)
        ok = np.all((ijk >= 0) & (ijk < self.shape), axis=1)
        inside = np.zeros(len(t), bool)
        inside[ok] = self.label_vol[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]] == L + 1
        cross = np.nonzero(~inside[:-1] & inside[1:])[0]
        if len(cross) == 0:
            return None
        k = cross[np.argmin(np.abs(t[cross]))]
        q = p_ras + 0.5 * (t[k] + t[k + 1]) * d
        c = np.rint(self.ras_to_ijk(q)).astype(int)
        rad = np.ceil(3.0 * sigma_mm / self.spacing).astype(int) + 2
        lo = np.maximum(c - rad, 0); hi = np.minimum(c + rad + 1, self.shape)
        win = (self.label_vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == L + 1).astype(np.float32)
        win = self.ndi.gaussian_filter(win, sigma_mm / self.spacing, mode="nearest")
        gi = np.array([np.gradient(win, axis=a)[tuple(c - lo)] for a in range(3)])   # d/d(ijk)
        n_in = self.ras2ijk[:3, :3].T @ gi                                            # d/d(RAS), into L
        nn = np.linalg.norm(n_in)
        if nn <= 0.0:
            return None
        n_in = n_in / nn
        cz = float(np.dot(n_in, d))
        lat = n_in - cz * d
        if cz <= 1e-6:
            g = -lat / max(np.linalg.norm(lat), 1e-12) * max_slope
        else:
            g = -lat / cz
        gn = float(np.linalg.norm(g))
        if gn > max_slope:
            g = g * (max_slope / gn)
        return g

    # --- bone signed distance field on the MPM grid ---------------------------
    def _sample_native(self, vol, ras, outside):
        ijk = self.ras_to_ijk(ras)
        return self.ndi.map_coordinates(vol, ijk.T, order=1, mode="constant", cval=outside)

    def _build_bone_sdf(self):
        ndi, ng, dx = self.ndi, self.n_grid, self.dx_mm
        if not self.rigid.any():
            self.sdf = None; return
        d_out = ndi.distance_transform_edt(~self.rigid, sampling=self.spacing).astype(np.float32)
        d_in = ndi.distance_transform_edt(self.rigid, sampling=self.spacing).astype(np.float32)
        sdf_native = d_out - d_in
        self._sdf_native = sdf_native
        gi = np.arange(ng) * dx
        nodes = np.stack(np.meshgrid(gi, gi, gi, indexing="ij"), -1).reshape(-1, 3) + self.origin_ras
        sdf = self._sample_native(sdf_native, nodes, outside=1e3).reshape(ng, ng, ng)
        grad = np.stack(np.gradient(sdf, dx), -1).reshape(-1, 3)
        self.sdf = (sdf.reshape(-1) / 1000.0).astype(np.float32)        # metres
        self.sdf_grad = grad.astype(np.float32)                          # unitless direction
        inside = self._sample_native(sdf_native, self.ras0, outside=1e3) < 0
        # also drop particles the solver would see inside bone (grid SDF, trilinear), so the
        # model starts exactly at rest
        node_idx = (self.ras0 - self.origin_ras) / dx
        inside |= ndi.map_coordinates(sdf, node_idx.T, order=1, mode="nearest") < 0
        if inside.any():          # particles on the interpolated bone surface: drop them
            keep = ~inside
            for a in ("ras0", "label", "mu", "lam", "rho", "model_id", "x0", "vol", "mass", "h_p", "plev"):
                if getattr(self, a, None) is not None:
                    setattr(self, a, getattr(self, a)[keep])
            self.n = len(self.ras0)
        self.log(f"[pelvis] bone SDF on grid: {(self.sdf < 0).sum()} nodes inside bone; "
                 f"dropped {inside.sum()} particles inside the bone surface")

    # --- anchors from the anatomy table ----------------------------------------
    def _label_particles(self, pattern):
        """Particle indices whose label belongs to a segment matching pattern."""
        names = [i for i, L in enumerate(self.labels) if pattern.lower() in L["seg"]["name"].lower()]
        return np.flatnonzero(np.isin(self.label, names))

    def _dist_to_segments(self, segs, ras):
        m = np.zeros(self.shape, bool)
        for s in segs:
            m |= self.seg_mask(s)
        if not m.any():
            return np.full(len(ras), np.inf)
        # crop around the query points for speed
        ijk = self.ras_to_ijk(ras)
        marg = np.ceil(20.0 / self.spacing).astype(int)
        lo = np.maximum(np.floor(ijk.min(0)).astype(int) - marg, 0)
        hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + marg + 1, self.shape)
        sub = m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        if not sub.any():
            return np.full(len(ras), np.inf)
        d = self.ndi.distance_transform_edt(~sub, sampling=self.spacing).astype(np.float32)
        return self.ndi.map_coordinates(d, (ijk - lo).T, order=1, mode="nearest")

    def _label_idx(self, pattern, label):
        names = [i for i, L in enumerate(self.labels) if pattern.lower() in L["seg"]["name"].lower()]
        return np.flatnonzero(np.isin(label, names))

    def _anchor_springs(self, ras0, label, h_p):
        """Springs of the attachment table for particles (ras0, label, spacing h_p). Returns
        (P, T, J, K, L0, AI, report, totals): particle, target point (RAS), partner particle or -1, k (N/m),
        rest length (mm), attachment index; report rows and total stiffness (N/mm) per attachment."""
        from scipy.spatial import cKDTree
        cfg = self.cfg
        dflt = cfg.get("anchor_defaults", {})
        P, T, J, K, L0, AI = [], [], [], [], [], []
        report, totals = [], []
        for a in cfg.get("attachments", []):
            src = self._label_idx(a["structure"], label)
            tgt_segs = self.find(a["to"])
            r = float(a.get("radius_mm", dflt.get("radius_mm", 3.0)))
            # stiffness per unit attachment area (kPa of traction per mm of displacement), so that an
            # attachment's total stiffness does not depend on the particle spacing h. The band is at
            # least one spacing thick (rigid target: max(r, h) from its surface; soft target: a target
            # particle within max(r, 1.5 h), source band ~ that radius - h/2 thick), and each spring gets
            # k = k_area * V_p / band thickness. Legacy configs: stiffness_per_particle (N/m per spring).
            k_area = a.get("stiffness_kPa_per_mm", dflt.get("stiffness_kPa_per_mm"))
            k_pp = a.get("stiffness_per_particle", None if k_area is not None else dflt.get("stiffness_per_particle", 50.0))
            h, vol_mm3 = self.h_mm, self.h_mm ** 3
            if len(src) == 0 or not tgt_segs:
                report.append((a["structure"], a["to"], 0, "missing structure or target"))
                totals.append(0.0)
                continue
            sel = src
            if "near" in a:
                near_segs = self.find(a["near"]["segment"])
                dn = self._dist_to_segments(near_segs, ras0[sel])
                sel = sel[dn <= float(a["near"]["radius_mm"])]
            rigid_target = all(s["role"] == "rigid" for s in tgt_segs)
            hs = h_p[sel].astype(np.float64)                 # particle spacing (multi-level: per particle)
            if rigid_target:
                d = self._dist_to_segments(tgt_segs, ras0[sel])
                r_eff = np.full(len(sel), r) if k_pp is not None else np.maximum(r, hs)
                kk = np.full(len(sel), float(k_pp)) if k_pp is not None else float(k_area) * hs ** 3 / r_eff
                ok = d <= r_eff
                hit = sel[ok]
                P += list(hit); T += list(ras0[hit]); J += [-1] * len(hit); K += list(kk[ok]); L0 += [0.0] * len(hit); AI += [len(totals)] * len(hit)
            else:
                tgt = self._label_idx(a["to"], label)
                tgt = np.setdiff1d(tgt, sel)
                if len(tgt) == 0:
                    report.append((a["structure"], a["to"], 0, "target has no particles"))
                    totals.append(0.0); continue
                tree = cKDTree(ras0[tgt])
                r_eff = np.full(len(sel), r) if k_pp is not None else np.maximum(r, 1.5 * hs)
                kk = np.full(len(sel), float(k_pp)) if k_pp is not None else float(k_area) * hs ** 3 / (r_eff - 0.5 * hs)
                dist, nn = tree.query(ras0[sel], distance_upper_bound=float(r_eff.max()))
                ok = np.isfinite(dist) & (dist <= r_eff)
                hit = sel[ok]
                P += list(hit); T += list(ras0[hit]); J += list(tgt[nn[ok]]); K += list(kk[ok]); L0 += list(dist[ok]); AI += [len(totals)] * len(hit)
            report.append((a["structure"], a["to"], len(hit), "rigid" if rigid_target else "soft"))
            totals.append(float(kk[ok].sum()) / 1000.0)
        return P, T, J, K, L0, AI, report, totals

    def _build_anchors(self):
        P, T, J, K, L0, AI, self.anchor_report, self.anchor_total_N_per_mm = \
            self._anchor_springs(self.ras0, self.label, self.h_p)
        rc = self.cfg.get("refinement", {}) or {}
        if self.hier is not None and rc.get("anchor_normalize", True) and len(K):
            # multi-level: coarse particles sample the attachment bands coarsely (geometry-dependent bias of
            # +-25 % per attachment); scale each attachment to the total stiffness the uniform model at the
            # finest spacing would have (computed on that particle lattice: positions and labels only)
            ras_u, lab_u = self._uniform_lattice(self.h_mm)
            if self.sdf is not None:            # as in the uniform build: drop points inside the grid bone SDF
                ng = self.n_grid
                ni = (ras_u - self.origin_ras) / self.dx_mm
                ins = self.ndi.map_coordinates((self.sdf * 1000.0).reshape(ng, ng, ng), ni.T, order=1, mode="nearest") < 0
                ras_u, lab_u = ras_u[~ins], lab_u[~ins]
            ref = self._anchor_springs(ras_u, lab_u, np.full(len(ras_u), self.h_mm, np.float32))[7]
            K = np.asarray(K, float); AI = np.asarray(AI, int)
            for i, (t_ml, t_u) in enumerate(zip(self.anchor_total_N_per_mm, ref)):
                if t_ml > 0.0:
                    K[AI == i] *= t_u / t_ml
                    self.anchor_total_N_per_mm[i] = float(t_u)
            K = list(K)
        self.anchor_p = np.array(P, np.int32)
        self.anchor_target = self.ras_to_sim(np.array(T).reshape(-1, 3)) if T else np.zeros((0, 3), np.float32)
        self.anchor_j = np.array(J, np.int32)
        self.anchor_k = np.array(K, np.float32)
        self.anchor_l0 = (np.array(L0) / 1000.0).astype(np.float32)
        for (s, t, n, kind), kt in zip(self.anchor_report, self.anchor_total_N_per_mm):
            self.log(f"[pelvis] anchor {s} -> {t}: {n} springs ({kind}), {kt:.1f} N/mm")

    # --- tissue cut by the image field of view ---------------------------------
    def _build_boundary_pins(self):
        pin = float(self.cfg.get("boundary", {}).get("pin_mm", 6.0))
        ijk = self.ras_to_ijk(self.ras0)
        dist = np.minimum(ijk, (np.array(self.shape) - 1) - ijk) * self.spacing
        self.fixed = (dist.min(1) < pin).astype(np.int32)

    # --- probe placement ---------------------------------------------------------
    def find_probe_start(self, target="prostate", radius_mm=5.0, clearance_mm=1.0):
        """A point in empty space below (inferior to) the target structure, as close to it
        as possible, where a sphere of radius_mm touches no particle."""
        from scipy.spatial import cKDTree
        P = self.ras0[self._label_particles(target)]
        tree = cKDTree(self.ras0)
        c = P.mean(0); best = None
        for x in np.arange(c[0] - 15, c[0] + 15.1, 2.5):
            for y in np.arange(c[1] - 10, c[1] + 10.1, 2.5):
                col = P[(np.abs(P[:, 0] - x) < 2.5) & (np.abs(P[:, 1] - y) < 2.5)]
                if len(col) == 0:
                    continue
                zb = col[:, 2].min()
                for z in np.arange(zb - radius_mm - 2, zb - 60, -1.0):
                    if tree.query([x, y, z])[0] > radius_mm + clearance_mm:
                        if best is None or zb - z < best[0]:
                            best = (zb - z, np.array([x, y, z]))
                        break
        return None if best is None else best[1]

    def find_skin_entry(self, target_ras, direction=(0, 0, 1), skin="skin", gap_mm=2.0, max_mm=300.0):
        """Needle guide position: on the straight line through the target along `direction`
        (default I->S), gap_mm before the outer skin surface (walking from the target against
        `direction`, the last skin sample before leaving the body, plus 0.5 mm). gap_mm 0 =
        guide touching the skin. None if the line never meets the skin."""
        d = np.asarray(direction, float); d /= np.linalg.norm(d)
        segs = self.find(skin)
        if not segs:
            return None
        m = np.zeros(self.shape, bool)
        for s in segs:
            m |= self.seg_mask(s)
        t = np.asarray(target_ras, float)
        last = None
        for s in np.arange(0.0, max_mm, 0.5):
            ijk = np.rint(self.ras_to_ijk(t - s * d)).astype(int)
            if np.any(ijk < 0) or np.any(ijk >= self.shape):
                break
            if m[tuple(ijk)]:
                last = s
        if last is None:
            return None
        return t - (last + 0.5 + gap_mm) * d

    def find_needle_entry(self, target_ras, direction=(0, 0, 1), radius_mm=None, below_mm=5.0, max_mm=150.0):
        """Needle start: on the line through target along -direction, just below (before) the
        first modelled tissue the needle would meet. Returns the tip start point (RAS mm)."""
        from scipy.spatial import cKDTree
        d = np.asarray(direction, float); d /= np.linalg.norm(d)
        r = radius_mm or 1.5 * self.h_mm
        tree = cKDTree(self.ras0)
        t = np.asarray(target_ras, float)
        lowest = None
        for s in np.arange(0.0, max_mm, 0.5 * self.h_mm):
            q = t - s * d
            if tree.query(q)[0] < r:
                lowest = s
        if lowest is None:
            return t - below_mm * d
        return t - (lowest + r + below_mm) * d

    # --- time step ---------------------------------------------------------------
    def stable_dt(self, cfl=0.3):
        return cfl * (self.dx_mm / 1000.0) / self.c_max
