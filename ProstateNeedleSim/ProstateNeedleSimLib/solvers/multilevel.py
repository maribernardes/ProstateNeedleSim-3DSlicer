"""Multi-level (adaptive, octree) background grid for MLS-MPM. IN DEVELOPMENT: not used by the solver yet.

Method: Gao M, Tampubolon AP, Jiang C, Sifakis E. "An adaptive generalized interpolation material point method for
simulating elastoplastic materials." ACM Trans Graph 36(6):223, 2017. The adaptive basis is the C0 trilinear hat
basis of an octree whose hanging (T-junction) nodes are constrained to their coarse parents; its GIMP convolution
with a cell-sized particle domain is, on any uniform region, the quadratic B-spline of MLS-MPM.

Implementation: every particle has a level and scatters / gathers on the uniform lattice of that level with the
usual quadratic B-spline stencil. Lattice nodes that are not degrees of freedom of the octree ("ghost": hanging
nodes, nodes inside coarser cells, and nodes collocated with a coarser real node) are tied to real nodes by fixed
trilinear embedding weights: P2G contributions are restricted to the real nodes, and after the grid update the
real velocities are prolonged back to them. A particle's level is chosen so that its stencil only touches cells of
its own level or coarser; then the fine-lattice B-spline weights times the embedding are exactly the adaptive
weights. Restriction of the APIC momentum uses the real node position (moment correction with the per-node sum
of m w C), so affine velocity fields transfer exactly; the stress part uses the lattice node positions, which is
the gradient of the adaptive basis.

All levels share the simulation frame origin; level L has spacing dx0 * 2^L. Positions in metres.
"""
import numpy as np


# ----------------------------------------------------------------------------------------------------------
# Level assignment (phase 0): desired level per finest cell
# ----------------------------------------------------------------------------------------------------------
def segment_distance(pts, a, b):
    """Distance from points (N, 3) to the segment a-b."""
    ab = b - a
    t = np.clip(((pts - a) @ ab) / max(float(ab @ ab), 1e-30), 0.0, 1.0)
    return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)


def desired_levels(n0, dx0, nlev, segments=(), radii=(), structures=()):
    """Desired (coarsest allowed) level of every finest cell, int8 array (n0, n0, n0).
    segments: [(a, b)] needle path segments (sim frame, m); radii: [r_0, ..., r_(nlev-2)] (m): cells within r_k of
    a segment are at level k or finer. structures: [(mask (n0,n0,n0) bool of cells inside, [m_0, m_1, ...] (m))]:
    inside -> level 0; within m_k of the structure -> level k or finer."""
    from scipy import ndimage as ndi
    want = np.full((n0, n0, n0), nlev - 1, np.int8)
    if len(segments) and len(radii):
        c = (np.indices((n0, n0, n0)).reshape(3, -1).T + 0.5) * dx0
        d = np.full(len(c), np.inf)
        for a, b in segments:
            d = np.minimum(d, segment_distance(c, np.asarray(a, float), np.asarray(b, float)))
        d = d.reshape(n0, n0, n0)
        for k, r in enumerate(radii):
            want[d < r] = np.minimum(want[d < r], k)
    for mask, margins in structures:
        want[mask] = 0
        if len(margins):
            dist = ndi.distance_transform_edt(~mask) * dx0
            for k, r in enumerate(margins):
                sel = dist < r
                want[sel] = np.minimum(want[sel], k)
    return want


# ----------------------------------------------------------------------------------------------------------
# Octree hierarchy and constraints
# ----------------------------------------------------------------------------------------------------------
class Hierarchy:
    """Octree of nlev levels over a cubic domain of n0 finest cells (n0 divisible by 2^(nlev-1)).

    act[c]: level of the active (leaf) cell containing finest cell c.
    Global node arrays: the lattice box of every level, concatenated (off[L], lo[L], dim[L]).
    real[g]: 1 if node g is a degree of freedom. cons_src/cons_dst/cons_w: ghost node -> real node weights."""

    def __init__(self, want, dx0, nlev, box_pad=3, edge=2):
        n0 = want.shape[0]
        assert want.shape == (n0, n0, n0) and n0 % (2 ** (nlev - 1)) == 0
        self.n0, self.dx0, self.nlev = n0, float(dx0), int(nlev)
        # active level of each finest cell: the coarsest L whose block (of 2^L finest cells) allows L
        act = np.zeros((n0, n0, n0), np.int8)
        for L in range(1, nlev):
            s = 2 ** L; nL = n0 // s
            bmin = want.reshape(nL, s, nL, s, nL, s).min(axis=(1, 3, 5))
            ok = np.repeat(np.repeat(np.repeat(bmin >= L, s, 0), s, 1), s, 2)
            act[ok] = L
        self.act = act
        # coarsest active level among the (up to 8) finest cells around every finest-lattice node
        pad = np.full((n0 + 2, n0 + 2, n0 + 2), -1, np.int8); pad[1:-1, 1:-1, 1:-1] = act
        M = np.full((n0 + 1, n0 + 1, n0 + 1), -1, np.int8)
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    M = np.maximum(M, pad[a:a + n0 + 1, b:b + n0 + 1, c:c + n0 + 1])
        self.Mnode = M
        self.edge_cells = int(edge)
        self.lo = self.dim = self.off = None

    def finalize(self, X, LV, motion=0.003):
        """Level boxes from the particles' stencils (each particle moved by up to +/- motion, m) and the active
        cells of each level; then the global nodes and the constraints."""
        n0, nlev = self.n0, self.nlev
        self.lo, self.dim, self.off = [], [], []
        tot = 0
        for L in range(nlev):
            s = 2 ** L; nL = n0 // s; dx = self.dx0 * s
            pts = []
            cells = np.argwhere(self.act[::s, ::s, ::s] == L)
            if len(cells):
                pts += [cells.min(0), cells.max(0) + 1]
            sel = X[LV == L]
            if len(sel):
                pts += [np.floor((sel.min(0) - motion) / dx - 0.5).astype(int) - 1,
                        np.floor((sel.max(0) + motion) / dx - 0.5).astype(int) + 3]
            if L == nlev - 1:
                pts += [np.zeros(3, int), np.full(3, nL)]
            if not pts:
                self.lo.append(np.zeros(3, int)); self.dim.append(np.zeros(3, int)); self.off.append(tot); continue
            pts = np.array(pts)
            lo = np.clip(pts.min(0), 0, nL); hi = np.clip(pts.max(0), 0, nL)
            dim = hi - lo + 1
            self.lo.append(lo); self.dim.append(dim); self.off.append(tot); tot += int(np.prod(dim))
        self.n_nodes = tot
        self._build_nodes(self.edge_cells)
        return self

    # finest-lattice position (int) of node idx of level L
    def _real_id(self, P):
        """Global id of the real node at finest-lattice position P (tuple)."""
        Mv = int(self.Mnode[P]); s = 2 ** Mv
        idx = np.asarray(P) // s - self.lo[Mv]
        assert np.all(np.asarray(P) % s == 0) and np.all(idx >= 0) and np.all(idx < self.dim[Mv]), (P, Mv)
        d = self.dim[Mv]
        return self.off[Mv] + int((idx[0] * d[1] + idx[1]) * d[2] + idx[2])

    def _resolve(self, P, memo):
        """Real nodes and weights that a lattice node at finest position P is embedded in."""
        if P in memo:
            return memo[P]
        Mv = int(self.Mnode[P]); s = 2 ** Mv
        Pa = np.asarray(P)
        if np.all(Pa % s == 0):
            out = {self._real_id(P): 1.0}
        else:
            # an active level-Mv cell containing P: among the finest cells around P, one at level Mv
            n0 = self.n0; cell = None
            for a in (-1, 0):
                for b in (-1, 0):
                    for c in (-1, 0):
                        q = Pa + np.array([a, b, c])
                        if np.all(q >= 0) and np.all(q < n0) and self.act[tuple(q)] == Mv:
                            cell = q; break
                    if cell is not None: break
                if cell is not None: break
            Q = (cell // s) * s
            t = (Pa - Q) / s
            out = {}
            for a in (0, 1):
                for b in (0, 1):
                    for c in (0, 1):
                        w = (t[0] if a else 1 - t[0]) * (t[1] if b else 1 - t[1]) * (t[2] if c else 1 - t[2])
                        if w <= 0.0:
                            continue
                        corner = tuple(int(v) for v in Q + s * np.array([a, b, c]))
                        for g, wg in self._resolve(corner, memo).items():
                            out[g] = out.get(g, 0.0) + w * wg
        memo[P] = out
        return out

    def _build_nodes(self, edge):
        n0 = self.n0
        self.node_x = np.zeros((self.n_nodes, 3), np.float32)
        self.real = np.zeros(self.n_nodes, np.int32)
        self.edge = np.zeros(self.n_nodes, np.int32)
        self.node_level = np.zeros(self.n_nodes, np.int32)
        self.finer = np.zeros(self.n_nodes, np.int32)     # lattice node of level L inside a finer region
        src, dst, wts = [], [], []
        memo = {}
        for L in range(self.nlev):
            d = self.dim[L]
            if np.prod(d) == 0:
                continue
            s = 2 ** L
            ijk = np.indices(tuple(d)).reshape(3, -1).T + self.lo[L]
            P = ijk * s
            g = self.off[L] + np.arange(len(P))
            self.node_x[g] = P * self.dx0
            self.edge[g] = np.any((P < edge) | (P > n0 - edge), axis=1)
            Mv = self.Mnode[P[:, 0], P[:, 1], P[:, 2]].astype(int)
            self.node_level[g] = L
            self.finer[g] = Mv < L
            is_real = (Mv == L) & np.all(P % (2 ** np.maximum(Mv, 0))[:, None] == 0, axis=1)
            self.real[g[is_real]] = 1
            for gi, Pi in zip(g[~is_real], P[~is_real]):
                for gr, w in self._resolve(tuple(int(v) for v in Pi), memo).items():
                    src.append(gi); dst.append(gr); wts.append(w)
        self.cons_src = np.array(src, np.int32); self.cons_dst = np.array(dst, np.int32)
        self.cons_w = np.array(wts, np.float32)
        assert np.all(self.real[self.cons_dst] == 1)
        # ghost nodes that need the APIC moment term: all but aliases (one weight-1 constraint to a real node at the
        # same position, whose moment term A (x_d - x_g) is zero)
        self.need_moment = (self.real == 0).astype(np.int32)
        if len(self.cons_src):
            cnt = np.bincount(self.cons_src, minlength=self.n_nodes)
            same = np.all(np.abs(self.node_x[self.cons_src] - self.node_x[self.cons_dst]) < 1e-9, axis=1)
            alias = np.zeros(self.n_nodes, bool)
            alias[self.cons_src[same & (self.cons_w > 0.999999)]] = True
            self.need_moment[(cnt == 1) & alias] = 0

    # ---------- particles ----------
    def box_clear(self, L, X, reach):
        """True where the box X +- reach (m) overlaps no finest cell finer than level L (exact box query on a
        summed-area table of the indicator act < L; outside the domain counts as clear)."""
        n0, dx0 = self.n0, self.dx0
        fin = (self.act < L).astype(np.int32)
        S = np.zeros((n0 + 1, n0 + 1, n0 + 1), np.int64)
        S[1:, 1:, 1:] = fin.cumsum(0).cumsum(1).cumsum(2)
        a = np.clip(np.floor((X - reach) / dx0).astype(int), 0, n0)
        b = np.clip(np.floor((X + reach) / dx0).astype(int) + 1, 0, n0)
        q = lambda i, j, k: S[i, j, k]
        cnt = (q(b[:, 0], b[:, 1], b[:, 2]) - q(a[:, 0], b[:, 1], b[:, 2]) - q(b[:, 0], a[:, 1], b[:, 2])
               - q(b[:, 0], b[:, 1], a[:, 2]) + q(a[:, 0], a[:, 1], b[:, 2]) + q(a[:, 0], b[:, 1], a[:, 2])
               + q(b[:, 0], a[:, 1], a[:, 2]) - q(a[:, 0], a[:, 1], a[:, 2]))
        return cnt == 0

    def seed(self, inside=None, margin=0.0):
        """Particles at the centres of nested cubes: a cube of level L has side dx_L / 2 (8 particles per level-L
        cell) and is kept at level L only if the particle's GIMP domain (+-dx_L/2, plus margin) lies in cells of
        level >= L; otherwise it is split into 8 cubes of level L-1. inside(x) -> bool keeps tissue points.
        Returns positions (N, 3) m, level (N,), cube side (N,) m."""
        n0, dx0, top = self.n0, self.dx0, self.nlev - 1
        h = dx0 * 2 ** top / 2.0
        m = int(round(n0 * dx0 / h))
        cent = (np.indices((m, m, m)).reshape(3, -1).T + 0.5) * h
        X, LV, H = [], [], []
        for L in range(top, -1, -1):
            hL = dx0 * 2 ** L / 2.0
            if L == 0:
                keep = np.ones(len(cent), bool)
            else:
                # quadratic B-spline = GIMP with a particle domain of one cell (Gao et al. 2017): the weights
                # are those of the adaptive basis as long as the domain (+-dx_L/2) plus the motion margin lies
                # in cells of level >= L (stencil nodes beyond it get zero weight or are constrained correctly)
                reach = 0.5 * dx0 * 2 ** L + margin
                keep = self.box_clear(L, cent, reach)
            X.append(cent[keep]); LV.append(np.full(keep.sum(), L, np.int32)); H.append(np.full(keep.sum(), hL))
            sub = cent[~keep]
            q = hL / 4.0
            offs = np.array([[a, b, c] for a in (-q, q) for b in (-q, q) for c in (-q, q)])
            cent = (sub[:, None, :] + offs[None]).reshape(-1, 3)
            if len(cent) == 0:
                break
        X = np.concatenate(X); LV = np.concatenate(LV); H = np.concatenate(H)
        if inside is not None:
            k = inside(X); X, LV, H = X[k], LV[k], H[k]
        # order: by level, then raster order of the particle lattice (x slowest), the fastest P2G order measured
        ci = np.floor(X / H[:, None]).astype(np.int64)
        o = np.lexsort((ci[:, 2], ci[:, 1], ci[:, 0], LV))
        return X[o].astype(np.float32), LV[o], H[o].astype(np.float32)

    def level_params(self):
        return (np.array([1.0 / (self.dx0 * 2 ** L) for L in range(self.nlev)], np.float32),
                np.array(self.off, np.int32), np.array(self.lo, np.int32), np.array(self.dim, np.int32))


# ----------------------------------------------------------------------------------------------------------
# Warp kernels and a minimal single-field MLS-MPM solver for the prototype (phase 1)
# ----------------------------------------------------------------------------------------------------------
def make_kernels(wp):
    @wp.func
    def bw(fx: float, i: int) -> float:
        if i == 0:
            d = 1.5 - fx
            return 0.5 * d * d
        elif i == 1:
            d = fx - 1.0
            return 0.75 - d * d
        d = fx - 0.5
        return 0.5 * d * d

    @wp.func
    def node_id(gi: int, gj: int, gk: int, L: int, off: wp.array(dtype=int), lo: wp.array(dtype=wp.vec3i),
                dim: wp.array(dtype=wp.vec3i)) -> int:
        a = gi - lo[L][0]; b = gj - lo[L][1]; c = gk - lo[L][2]
        d = dim[L]
        if a < 0 or b < 0 or c < 0 or a >= d[0] or b >= d[1] or c >= d[2]:
            return -1
        return off[L] + (a * d[1] + b) * d[2] + c

    @wp.kernel
    def p2g(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
            C: wp.array(dtype=wp.mat33), m_p: wp.array(dtype=float), vol_p: wp.array(dtype=float),
            mu_p: wp.array(dtype=float), lam_p: wp.array(dtype=float), plev: wp.array(dtype=int),
            lv_inv_dx: wp.array(dtype=float), off: wp.array(dtype=int), lo: wp.array(dtype=wp.vec3i),
            dim: wp.array(dtype=wp.vec3i), real: wp.array(dtype=int),
            grid_m: wp.array(dtype=float), grid_v: wp.array(dtype=wp.vec3), grid_A: wp.array(dtype=wp.mat33),
            miss: wp.array(dtype=int), dt: float):
        p = wp.tid()
        L = plev[p]; inv_dx = lv_inv_dx[L]; dx = 1.0 / inv_dx
        xp = x[p]; mp = m_p[p]; Vp = vol_p[p]
        Fp = F[p]; J = wp.determinant(Fp)
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        Js = wp.max(J, 0.1)
        tau = mu_p[p] * (Fp @ wp.transpose(Fp) - I3) + lam_p[p] * wp.log(Js) * I3
        stress = (-4.0 * dt * inv_dx * inv_dx * Vp) * tau
        mC = mp * C[p]
        bx = int(wp.floor(xp[0] * inv_dx - 0.5)); by = int(wp.floor(xp[1] * inv_dx - 0.5)); bz = int(wp.floor(xp[2] * inv_dx - 0.5))
        fx = xp[0] * inv_dx - float(bx); fy = xp[1] * inv_dx - float(by); fz = xp[2] * inv_dx - float(bz)
        for di in range(3):
            wx = bw(fx, di)
            for dj in range(3):
                wy = bw(fy, dj)
                for dk in range(3):
                    w = wx * wy * bw(fz, dk)
                    g = node_id(bx + di, by + dj, bz + dk, L, off, lo, dim)
                    if g < 0:
                        wp.atomic_add(miss, 0, 1)
                        continue
                    dpos = wp.vec3(float(bx + di) * dx, float(by + dj) * dx, float(bz + dk) * dx) - xp
                    wp.atomic_add(grid_v, g, w * (mp * v[p] + (stress + mC) @ dpos))
                    wp.atomic_add(grid_m, g, w * mp)
                    if real[g] == 0:
                        wp.atomic_add(grid_A, g, w * mC)

    @wp.kernel
    def restrict(src: wp.array(dtype=int), dst: wp.array(dtype=int), cw: wp.array(dtype=float),
                 node_x: wp.array(dtype=wp.vec3), grid_m: wp.array(dtype=float), grid_v: wp.array(dtype=wp.vec3),
                 grid_A: wp.array(dtype=wp.mat33), moment: int):
        e = wp.tid()
        s = src[e]; d = dst[e]; w = cw[e]
        ms = grid_m[s]
        if ms == 0.0:
            return
        mom = grid_v[s]
        if moment != 0:
            mom = mom + grid_A[s] @ (node_x[d] - node_x[s])
        wp.atomic_add(grid_m, d, w * ms)
        wp.atomic_add(grid_v, d, w * mom)

    @wp.kernel
    def update(grid_m: wp.array(dtype=float), grid_v: wp.array(dtype=wp.vec3), real: wp.array(dtype=int),
               edge: wp.array(dtype=int), dt: float, gravity: wp.vec3, damping: float):
        g = wp.tid()
        m = grid_m[g]
        if real[g] == 0 or m <= 0.0 or edge[g] != 0:
            grid_v[g] = wp.vec3(0.0, 0.0, 0.0)
        else:
            grid_v[g] = (grid_v[g] / m + dt * gravity) * damping

    @wp.kernel
    def prolong(src: wp.array(dtype=int), dst: wp.array(dtype=int), cw: wp.array(dtype=float),
                grid_v: wp.array(dtype=wp.vec3)):
        e = wp.tid()
        wp.atomic_add(grid_v, src[e], cw[e] * grid_v[dst[e]])

    @wp.kernel
    def g2p(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
            C: wp.array(dtype=wp.mat33), fixed: wp.array(dtype=int), plev: wp.array(dtype=int),
            lv_inv_dx: wp.array(dtype=float), off: wp.array(dtype=int), lo: wp.array(dtype=wp.vec3i),
            dim: wp.array(dtype=wp.vec3i), grid_v: wp.array(dtype=wp.vec3), dt: float, update_x: int):
        p = wp.tid()
        L = plev[p]; inv_dx = lv_inv_dx[L]; dx = 1.0 / inv_dx
        xp = x[p]
        bx = int(wp.floor(xp[0] * inv_dx - 0.5)); by = int(wp.floor(xp[1] * inv_dx - 0.5)); bz = int(wp.floor(xp[2] * inv_dx - 0.5))
        fx = xp[0] * inv_dx - float(bx); fy = xp[1] * inv_dx - float(by); fz = xp[2] * inv_dx - float(bz)
        nv = wp.vec3(0.0, 0.0, 0.0)
        nC = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for di in range(3):
            wx = bw(fx, di)
            for dj in range(3):
                wy = bw(fy, dj)
                for dk in range(3):
                    w = wx * wy * bw(fz, dk)
                    g = node_id(bx + di, by + dj, bz + dk, L, off, lo, dim)
                    if g < 0:
                        continue
                    vi = grid_v[g]
                    dpos = wp.vec3(float(bx + di) * dx, float(by + dj) * dx, float(bz + dk) * dx) - xp
                    nv = nv + w * vi
                    nC = nC + (4.0 * inv_dx * inv_dx * w) * wp.outer(vi, dpos)
        if update_x == 0:
            v[p] = nv; C[p] = nC
            return
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        F[p] = (I3 + dt * nC) @ F[p]
        C[p] = nC
        if fixed[p] == 0:
            v[p] = nv
            x[p] = xp + dt * nv

    @wp.kernel
    def zero(grid_m: wp.array(dtype=float), grid_v: wp.array(dtype=wp.vec3), grid_A: wp.array(dtype=wp.mat33)):
        g = wp.tid()
        grid_m[g] = 0.0; grid_v[g] = wp.vec3(0.0, 0.0, 0.0)
        grid_A[g] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @wp.kernel
    def zero_ghost_v(real: wp.array(dtype=int), grid_v: wp.array(dtype=wp.vec3)):
        g = wp.tid()
        if real[g] == 0:
            grid_v[g] = wp.vec3(0.0, 0.0, 0.0)

    return dict(p2g=p2g, restrict=restrict, update=update, prolong=prolong, g2p=g2p, zero=zero,
                zero_ghost_v=zero_ghost_v, _bw=bw, _node_id=node_id)


class MultiLevelMPM:
    """Single-field neo-Hookean MLS-MPM on a Hierarchy (prototype; no needle, bone or sliding)."""

    def __init__(self, wp, hier, x, plev, mass, vol, mu, lam, fixed=None, dt=1e-5, damping=1.0, moment=True,
                 device="cuda:0"):
        self.wp, self.h, self.dt, self.damping, self.moment = wp, hier, float(dt), float(damping), int(moment)
        self.K = make_kernels(wp)
        n = len(x); self.n = n
        with wp.ScopedDevice(device):
            A = lambda a, t: wp.array(np.ascontiguousarray(a), dtype=t)
            self.x = A(x, wp.vec3); self.v = wp.zeros(n, dtype=wp.vec3)
            self.F = A(np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)), wp.mat33); self.C = wp.zeros(n, dtype=wp.mat33)
            self.m_p = A(mass.astype(np.float32), float); self.vol_p = A(vol.astype(np.float32), float)
            self.mu_p = A(np.broadcast_to(mu, n).astype(np.float32), float)
            self.lam_p = A(np.broadcast_to(lam, n).astype(np.float32), float)
            self.plev = A(plev.astype(np.int32), int)
            self.fixed = A((np.zeros(n) if fixed is None else fixed).astype(np.int32), int)
            inv, off, lo, dim = hier.level_params()
            self.lv_inv = A(inv, float); self.off = A(off, int)
            self.lo = A(lo, wp.vec3i); self.dim = A(dim, wp.vec3i)
            N = hier.n_nodes
            self.gm = wp.zeros(N, dtype=float); self.gv = wp.zeros(N, dtype=wp.vec3); self.gA = wp.zeros(N, dtype=wp.mat33)
            self.real = A(hier.real, int); self.edge = A(hier.edge, int); self.node_x = A(hier.node_x, wp.vec3)
            self.cs = A(hier.cons_src, int); self.cd = A(hier.cons_dst, int); self.cw = A(hier.cons_w, float)
            self.miss = wp.zeros(1, dtype=int)
        self.device = device
        self.gravity = wp.vec3(0.0, 0.0, 0.0)
        self.grid_hook = None                           # f(sim) after the grid update (velocity BCs)

    def transfer_to_grid(self):
        wp, K, h = self.wp, self.K, self.h
        wp.launch(K["zero"], dim=h.n_nodes, inputs=[self.gm, self.gv, self.gA])
        wp.launch(K["p2g"], dim=self.n, inputs=[self.x, self.v, self.F, self.C, self.m_p, self.vol_p, self.mu_p,
                                                self.lam_p, self.plev, self.lv_inv, self.off, self.lo, self.dim,
                                                self.real, self.gm, self.gv, self.gA, self.miss, self.dt])
        if len(h.cons_src):
            wp.launch(K["restrict"], dim=len(h.cons_src),
                      inputs=[self.cs, self.cd, self.cw, self.node_x, self.gm, self.gv, self.gA, self.moment])

    def grid_velocity(self, damping=None, gravity=None):
        wp, K, h = self.wp, self.K, self.h
        wp.launch(K["update"], dim=h.n_nodes, inputs=[self.gm, self.gv, self.real, self.edge, self.dt,
                                                      gravity if gravity is not None else self.gravity,
                                                      self.damping if damping is None else damping])
        if self.grid_hook is not None:
            self.grid_hook(self)
        if len(h.cons_src):
            wp.launch(K["zero_ghost_v"], dim=h.n_nodes, inputs=[self.real, self.gv])
            wp.launch(K["prolong"], dim=len(h.cons_src), inputs=[self.cs, self.cd, self.cw, self.gv])

    def transfer_to_particles(self, update_x=1):
        self.wp.launch(self.K["g2p"], dim=self.n, inputs=[self.x, self.v, self.F, self.C, self.fixed, self.plev,
                                                          self.lv_inv, self.off, self.lo, self.dim, self.gv,
                                                          self.dt, update_x])

    def step(self, n=1):
        with self.wp.ScopedDevice(self.device):
            for _ in range(n):
                self.transfer_to_grid(); self.grid_velocity(); self.transfer_to_particles()


# ----------------------------------------------------------------------------------------------------------
# Solver kernels (two velocity fields, fluid, bone slip) used by mpm_explicit.PelvisMPM on a Hierarchy
# ----------------------------------------------------------------------------------------------------------
def make_solver_kernels(wp):
    base = make_kernels(wp)
    bw, node_id = base["_bw"], base["_node_id"]

    @wp.func
    def bdw(fx: float, i: int) -> float:
        if i == 0:
            return fx - 1.5
        elif i == 1:
            return -2.0 * (fx - 1.0)
        return fx - 0.5

    @wp.kernel
    def p2g_ml(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
               C: wp.array(dtype=wp.mat33), m_p: wp.array(dtype=float), vol_p: wp.array(dtype=float),
               mu_p: wp.array(dtype=float), lam_p: wp.array(dtype=float), model: wp.array(dtype=int),
               field: wp.array(dtype=int), partner: wp.array(dtype=int), sliding: int,
               plev: wp.array(dtype=int), lv_inv_dx: wp.array(dtype=float), off: wp.array(dtype=int),
               lo: wp.array(dtype=wp.vec3i), dim: wp.array(dtype=wp.vec3i), real: wp.array(dtype=int),
               finer: wp.array(dtype=int),
               gv: wp.array(dtype=wp.vec3), gm: wp.array(dtype=float), gA: wp.array(dtype=wp.mat33),
               gv1: wp.array(dtype=wp.vec3), gm1: wp.array(dtype=float), gA1: wp.array(dtype=wp.mat33),
               g1: wp.array(dtype=wp.vec3), gmp: wp.array(dtype=float), diag: wp.array(dtype=int), dt: float,
               moment: int):
        """mpm_explicit.p2g_fields (or p2g_mat if sliding == 0) on the particle's level lattice; per ghost node
        also the APIC moment sum m w C. diag[0]: stencil nodes outside the level box, diag[1]: inside a finer
        region (the particle's level is too coarse there: it moved more than the margin)."""
        p = wp.tid()
        L = plev[p]; inv_dx = lv_inv_dx[L]; dx = 1.0 / inv_dx
        xp = x[p]; mp = m_p[p]; Vp = vol_p[p]
        Fp = F[p]; J = wp.determinant(Fp)
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        tau = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if model[p] == 1:
            tau = lam_p[p] * J * (J - 1.0) * I3
        else:
            Js = wp.max(J, 0.1)
            tau = mu_p[p] * (Fp @ wp.transpose(Fp) - I3) + lam_p[p] * wp.log(Js) * I3
        mC = mp * C[p]
        affine = (-4.0 * dt * inv_dx * inv_dx * Vp) * tau + mC
        f = int(0); pa = int(0)
        if sliding != 0:
            f = field[p]; pa = partner[p]
        bx = int(wp.floor(xp[0] * inv_dx - 0.5)); by = int(wp.floor(xp[1] * inv_dx - 0.5)); bz = int(wp.floor(xp[2] * inv_dx - 0.5))
        fx = xp[0] * inv_dx - float(bx); fy = xp[1] * inv_dx - float(by); fz = xp[2] * inv_dx - float(bz)
        for di in range(3):
            wx = bw(fx, di)
            for dj in range(3):
                wy = bw(fy, dj)
                for dk in range(3):
                    wz = bw(fz, dk)
                    w = wx * wy * wz
                    g = node_id(bx + di, by + dj, bz + dk, L, off, lo, dim)
                    if g < 0:
                        wp.atomic_add(diag, 0, 1)
                        continue
                    if finer[g] != 0:
                        wp.atomic_add(diag, 1, 1)
                    dpos = wp.vec3(float(bx + di) * dx, float(by + dj) * dx, float(bz + dk) * dx) - xp
                    mom = w * (mp * v[p] + affine @ dpos)
                    ghost = moment != 0 and real[g] == 0          # 0 = ghost needing the moment term
                    if f == 1:
                        wp.atomic_add(gv1, g, mom)
                        wp.atomic_add(gm1, g, w * mp)
                        if ghost:
                            wp.atomic_add(gA1, g, w * mC)
                        gw = wp.vec3(bdw(fx, di) * wy * wz, wx * bdw(fy, dj) * wz, wx * wy * bdw(fz, dk))
                        wp.atomic_add(g1, g, (-mp * inv_dx) * gw)
                    else:
                        wp.atomic_add(gv, g, mom)
                        wp.atomic_add(gm, g, w * mp)
                        if ghost:
                            wp.atomic_add(gA, g, w * mC)
                        if pa != 0:
                            wp.atomic_add(gmp, g, w * mp)

    @wp.kernel
    def restrict_ml(src: wp.array(dtype=int), dst: wp.array(dtype=int), cw: wp.array(dtype=float),
                    node_x: wp.array(dtype=wp.vec3), sliding: int,
                    gv: wp.array(dtype=wp.vec3), gm: wp.array(dtype=float), gA: wp.array(dtype=wp.mat33),
                    gv1: wp.array(dtype=wp.vec3), gm1: wp.array(dtype=float), gA1: wp.array(dtype=wp.mat33),
                    g1: wp.array(dtype=wp.vec3), gmp: wp.array(dtype=float)):
        e = wp.tid()
        s = src[e]; d = dst[e]; w = cw[e]
        dxn = node_x[d] - node_x[s]
        m0 = gm[s]
        if m0 > 0.0:
            wp.atomic_add(gm, d, w * m0)
            wp.atomic_add(gv, d, w * (gv[s] + gA[s] @ dxn))
            if sliding != 0:
                mps = gmp[s]
                if mps > 0.0:
                    wp.atomic_add(gmp, d, w * mps)
        if sliding != 0:
            m1 = gm1[s]
            if m1 > 0.0:
                wp.atomic_add(gm1, d, w * m1)
                wp.atomic_add(gv1, d, w * (gv1[s] + gA1[s] @ dxn))
                wp.atomic_add(g1, d, w * g1[s])

    @wp.kernel
    def zero_ml(gv: wp.array(dtype=wp.vec3), gm: wp.array(dtype=float), gA: wp.array(dtype=wp.mat33)):
        g = wp.tid()
        gm[g] = 0.0; gv[g] = wp.vec3(0.0, 0.0, 0.0)
        gA[g] = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @wp.kernel
    def zero_aux(g1: wp.array(dtype=wp.vec3), gmp: wp.array(dtype=float)):
        g = wp.tid()
        g1[g] = wp.vec3(0.0, 0.0, 0.0); gmp[g] = 0.0

    @wp.kernel
    def sdf_slip_ml(gv: wp.array(dtype=wp.vec3), real: wp.array(dtype=int), sdf: wp.array(dtype=float),
                    sdf_grad: wp.array(dtype=wp.vec3), band: wp.array(dtype=float)):
        """mpm_explicit.grid_sdf_slip on real nodes, band = the node's level spacing."""
        g = wp.tid()
        if real[g] == 0:
            return
        if sdf[g] < band[g]:
            n = sdf_grad[g]
            ln = wp.length(n)
            if ln > 1.0e-8:
                n = n / ln
                v = gv[g]
                vn = wp.dot(v, n)
                if vn < 0.0:
                    gv[g] = v - vn * n

    @wp.kernel
    def g2p_ml(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
               C: wp.array(dtype=wp.mat33), fixed: wp.array(dtype=int), field: wp.array(dtype=int), sliding: int,
               plev: wp.array(dtype=int), lv_inv_dx: wp.array(dtype=float), off: wp.array(dtype=int),
               lo: wp.array(dtype=wp.vec3i), dim: wp.array(dtype=wp.vec3i),
               gv: wp.array(dtype=wp.vec3), gv1: wp.array(dtype=wp.vec3), dt: float):
        p = wp.tid()
        L = plev[p]; inv_dx = lv_inv_dx[L]; dx = 1.0 / inv_dx
        xp = x[p]
        f = int(0)
        if sliding != 0:
            f = field[p]
        bx = int(wp.floor(xp[0] * inv_dx - 0.5)); by = int(wp.floor(xp[1] * inv_dx - 0.5)); bz = int(wp.floor(xp[2] * inv_dx - 0.5))
        fx = xp[0] * inv_dx - float(bx); fy = xp[1] * inv_dx - float(by); fz = xp[2] * inv_dx - float(bz)
        nv = wp.vec3(0.0, 0.0, 0.0)
        nC = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for di in range(3):
            wx = bw(fx, di)
            for dj in range(3):
                wy = bw(fy, dj)
                for dk in range(3):
                    w = wx * wy * bw(fz, dk)
                    g = node_id(bx + di, by + dj, bz + dk, L, off, lo, dim)
                    if g < 0:
                        continue
                    vi = gv[g]
                    if f == 1:
                        vi = gv1[g]
                    dpos = wp.vec3(float(bx + di) * dx, float(by + dj) * dx, float(bz + dk) * dx) - xp
                    nv = nv + w * vi
                    nC = nC + (4.0 * inv_dx * inv_dx * w) * wp.outer(vi, dpos)
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        F[p] = (I3 + dt * nC) @ F[p]
        C[p] = nC
        if fixed[p] == 0:
            v[p] = nv
            x[p] = xp + dt * nv

    k = dict(base)
    k.update(p2g_ml=p2g_ml, restrict_ml=restrict_ml, zero_ml=zero_ml, zero_aux=zero_aux, sdf_slip_ml=sdf_slip_ml,
             g2p_ml=g2p_ml)
    return k
