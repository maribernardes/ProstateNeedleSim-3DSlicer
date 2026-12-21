"""Explicit MLS-MPM tissue solver with a flexible needle.

Uses three kernels from Steve Pieper's SlicerTissue (newton_tissue/mpm.py): _bspline_w,
_zero_grid, _g2p. Everything else (per-particle materials, fluid, bone contact, anchors,
needle coupling) is defined here.
"""
from __future__ import annotations
import numpy as np
from ..anatomy import PelvisModel
from ..needle import needle_label_params

def make_simulator_class(mpm):
    """Build the simulator using Warp and Steve's helper kernels from mpm.py."""
    import warp as wp
    _bspline_w = mpm._bspline_w

    @wp.kernel
    def p2g_mat(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
                C: wp.array(dtype=wp.mat33), m_p: wp.array(dtype=float), vol_p: wp.array(dtype=float),
                mu_p: wp.array(dtype=float), lam_p: wp.array(dtype=float), model: wp.array(dtype=int),
                grid_v: wp.array(dtype=wp.vec3), grid_m: wp.array(dtype=float),
                n_grid: int, inv_dx: float, dt: float):
        p = wp.tid()
        xp = x[p]; mp = m_p[p]; Vp = vol_p[p]; dx = 1.0 / inv_dx
        Fp = F[p]; J = wp.determinant(Fp)
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        tau = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if model[p] == 1:
            tau = lam_p[p] * J * (J - 1.0) * I3                      # fluid: Kirchhoff = J * K (J-1) I
        else:
            Js = wp.max(J, 0.1)
            tau = mu_p[p] * (Fp @ wp.transpose(Fp) - I3) + lam_p[p] * wp.log(Js) * I3
        affine = (-4.0 * dt * inv_dx * inv_dx * Vp) * tau + mp * C[p]
        bx = int(wp.floor(xp[0] * inv_dx - 0.5)); by = int(wp.floor(xp[1] * inv_dx - 0.5)); bz = int(wp.floor(xp[2] * inv_dx - 0.5))
        fx = xp[0] * inv_dx - float(bx); fy = xp[1] * inv_dx - float(by); fz = xp[2] * inv_dx - float(bz)
        for di in range(3):
            gi = bx + di
            if gi < 0 or gi >= n_grid:
                continue
            wx = _bspline_w(fx, di)
            for dj in range(3):
                gj = by + dj
                if gj < 0 or gj >= n_grid:
                    continue
                wy = _bspline_w(fy, dj)
                for dk in range(3):
                    gk = bz + dk
                    if gk < 0 or gk >= n_grid:
                        continue
                    w = wx * wy * _bspline_w(fz, dk)
                    flat = gi * n_grid * n_grid + gj * n_grid + gk
                    dpos = wp.vec3(float(gi) * dx, float(gj) * dx, float(gk) * dx) - xp
                    wp.atomic_add(grid_v, flat, w * (mp * v[p] + affine @ dpos))
                    wp.atomic_add(grid_m, flat, w * mp)

    @wp.kernel
    def grid_update(grid_v: wp.array(dtype=wp.vec3), grid_m: wp.array(dtype=float), n_grid: int,
                    dt: float, gravity: wp.vec3, damping: float, edge: int):
        flat = wp.tid()
        m = grid_m[flat]
        if m > 0.0:
            i = flat // (n_grid * n_grid); j = (flat // n_grid) % n_grid; k = flat % n_grid
            if i < edge or j < edge or k < edge or i >= n_grid - edge or j >= n_grid - edge or k >= n_grid - edge:
                grid_v[flat] = wp.vec3(0.0, 0.0, 0.0)
            else:
                grid_v[flat] = (grid_v[flat] / m + dt * gravity) * damping
        else:
            grid_v[flat] = wp.vec3(0.0, 0.0, 0.0)

    @wp.kernel
    def sphere_bc(grid_v: wp.array(dtype=wp.vec3), grid_m: wp.array(dtype=float), n_grid: int, dx: float,
                  center: wp.vec3, radius: float, vel: wp.vec3, dt: float, impulse: wp.array(dtype=wp.vec3)):
        flat = wp.tid()
        i = flat // (n_grid * n_grid); j = (flat // n_grid) % n_grid; k = flat % n_grid
        xi = wp.vec3(float(i) * dx, float(j) * dx, float(k) * dx)
        if wp.length(xi - center) < radius and grid_m[flat] > 0.0:
            dv = vel - grid_v[flat]
            wp.atomic_add(impulse, 0, grid_m[flat] * dv)              # impulse given to tissue
            grid_v[flat] = vel



    @wp.kernel
    def grid_sdf_slip(grid_v: wp.array(dtype=wp.vec3), sdf: wp.array(dtype=float),
                      sdf_grad: wp.array(dtype=wp.vec3), band: float):
        """Bone is frictionless and impenetrable: near or inside bone, remove only the
        velocity component pointing into bone (no zeroing, so tissue never sticks)."""
        flat = wp.tid()
        if sdf[flat] < band:
            n = sdf_grad[flat]
            ln = wp.length(n)
            if ln > 1.0e-8:
                n = n / ln
                v = grid_v[flat]
                vn = wp.dot(v, n)
                if vn < 0.0:
                    grid_v[flat] = v - vn * n

    @wp.kernel
    def particle_sdf_project(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), fixed: wp.array(dtype=int),
                             sdf: wp.array(dtype=float), sdf_grad: wp.array(dtype=wp.vec3),
                             n_grid: int, inv_dx: float):
        """Push particles that ended up inside bone back to the surface, using the SDF
        trilinearly interpolated at the particle position (not the nearest node)."""
        p = wp.tid()
        if fixed[p] != 0:
            return
        xp = x[p]
        gx = xp[0] * inv_dx; gy = xp[1] * inv_dx; gz = xp[2] * inv_dx
        i0 = int(wp.floor(gx)); j0 = int(wp.floor(gy)); k0 = int(wp.floor(gz))
        if i0 < 0 or j0 < 0 or k0 < 0 or i0 >= n_grid - 1 or j0 >= n_grid - 1 or k0 >= n_grid - 1:
            return
        fx = gx - float(i0); fy = gy - float(j0); fz = gz - float(k0)
        d = float(0.0)
        g = wp.vec3(0.0, 0.0, 0.0)
        for di in range(2):
            wx = wp.where(di == 0, 1.0 - fx, fx)
            for dj in range(2):
                wy = wp.where(dj == 0, 1.0 - fy, fy)
                for dk in range(2):
                    wz = wp.where(dk == 0, 1.0 - fz, fz)
                    flat = (i0 + di) * n_grid * n_grid + (j0 + dj) * n_grid + (k0 + dk)
                    w = wx * wy * wz
                    d += w * sdf[flat]
                    g += w * sdf_grad[flat]
        if d < 0.0:
            lg = wp.length(g)
            if lg > 1.0e-8:
                n = g / lg
                x[p] = xp - d * n
                vn = wp.dot(v[p], n)
                if vn < 0.0:
                    v[p] = v[p] - vn * n

    @wp.func
    def beam_interp(W: wp.array(dtype=wp.vec3), z: float, ds: float, depth: float, n: int):
        """Lateral needle deflection (world vector, m) at axial position z beyond the template."""
        if n < 2:
            return wp.vec3(0.0, 0.0, 0.0)
        j = int(wp.floor(z / ds))
        if j > n - 2:
            j = n - 2
        if j < 0:
            j = 0
        z0 = float(j) * ds
        z1 = wp.min(float(j + 1) * ds, depth)
        f = wp.clamp((z - z0) / wp.max(z1 - z0, 1.0e-9), 0.0, 1.0)
        return W[j] * (1.0 - f) + W[j + 1] * f

    @wp.kernel
    def shaft_accumulate(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), m_p: wp.array(dtype=float),
                         fixed: wp.array(dtype=int), label: wp.array(dtype=int), captured: wp.array(dtype=int),
                         offset: wp.array(dtype=wp.vec3), s0: wp.array(dtype=float), T: wp.vec3, d: wp.vec3,
                         depth: float, zcap: float, ds: float, n: int,
                         W: wp.array(dtype=wp.vec3), r_cap: float, klab: wp.array(dtype=float),
                         fmax_lab: wp.array(dtype=float), kax_f: float, dt: float,
                         Kn: wp.array(dtype=float), Bn: wp.array(dtype=wp.vec3), imp: wp.array(dtype=float)):
        """Shaft coupling, part 1. Tissue within r_cap of the (bent) shaft is captured and keeps
        its lateral offset from the needle at capture (the track the tip cut). Each captured
        particle is a lateral spring k between the needle and (its lateral position - offset);
        spring stiffness and targets are summed onto the two nearest beam nodes. Axial
        stick-slip friction is applied here too (imp[1]): each captured particle is tied to the
        needle point where it was captured by an axial spring (stick) whose force is capped at the
        Coulomb limit; beyond it the tie point slides along the needle (slip).
        New captures only up to zcap, the depth the tip has reached while not pressing: the shaft
        touches the track the tip cut, not tissue tented ahead of the tip before puncture."""
        p = wp.tid()
        if fixed[p] != 0:
            return
        rel = x[p] - T
        z = wp.dot(rel, d)
        if z <= 0.0 or z > depth:
            captured[p] = 0
            return
        lat = rel - z * d
        wz = beam_interp(W, z, ds, depth, n)
        if captured[p] == 0:
            if z > zcap:
                return
            perp = lat - wz
            if wp.length(perp) >= r_cap:
                return
            captured[p] = 1
            offset[p] = perp
            s0[p] = z - depth
        lab = label[p]
        k = klab[lab]
        a = lat - offset[p]
        j = int(wp.floor(z / ds))
        if j > n - 2:
            j = n - 2
        if j < 0:
            j = 0
        z0 = float(j) * ds
        z1 = wp.min(float(j + 1) * ds, depth)
        f = wp.clamp((z - z0) / wp.max(z1 - z0, 1.0e-9), 0.0, 1.0)
        wp.atomic_add(Kn, j, k * (1.0 - f)); wp.atomic_add(Kn, j + 1, k * f)
        wp.atomic_add(Bn, j, (k * (1.0 - f)) * a); wp.atomic_add(Bn, j + 1, (k * f) * a)
        # axial stick-slip friction (spring to the needle point it is stuck to, Coulomb-capped)
        mp = m_p[p]
        fm = fmax_lab[lab]
        kax = kax_f * k
        if kax <= 0.0:
            return
        slip = (z - depth) - s0[p]              # > 0: particle ahead of its needle point
        fa = -kax * slip                        # force on the particle along d
        if fa > fm:
            fa = fm
            s0[p] = (z - depth) + fm / kax
        if fa < -fm:
            fa = -fm
            s0[p] = (z - depth) - fm / kax
        v[p] = v[p] + (fa * dt / mp) * d
        wp.atomic_add(imp, 1, fa * dt)

    @wp.kernel
    def shaft_apply(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), m_p: wp.array(dtype=float),
                    label: wp.array(dtype=int), captured: wp.array(dtype=int), offset: wp.array(dtype=wp.vec3),
                    T: wp.vec3, d: wp.vec3, depth: float, ds: float, n: int, W: wp.array(dtype=wp.vec3),
                    klab: wp.array(dtype=float), dt: float):
        """Shaft coupling, part 2: after the beam solve, each captured particle is pulled
        laterally toward the needle (equal and opposite to the force on the needle)."""
        p = wp.tid()
        if captured[p] == 0:
            return
        rel = x[p] - T
        z = wp.dot(rel, d)
        if z <= 0.0 or z > depth:
            return
        lat = rel - z * d
        wz = beam_interp(W, z, ds, depth, n)
        f = klab[label[p]] * (wz - (lat - offset[p]))
        f = f - wp.dot(f, d) * d
        v[p] = v[p] + f * (dt / m_p[p])

    @wp.kernel
    def tip_region(x: wp.array(dtype=wp.vec3), m_p: wp.array(dtype=float), fixed: wp.array(dtype=int),
                   label: wp.array(dtype=int), tip: wp.vec3, d: wp.vec3, r: float, back: float, front: float,
                   flag: wp.array(dtype=int), counts: wp.array(dtype=int), msum: wp.array(dtype=float)):
        """Mark tissue in the tip region (cylinder around the axis, from back behind to front
        ahead of the tip); count per label; total mass."""
        p = wp.tid()
        flag[p] = 0
        if fixed[p] != 0:
            return
        rel = x[p] - tip
        s = wp.dot(rel, d)
        if s < -back or s > front:
            return
        if wp.length(rel - s * d) >= r:
            return
        flag[p] = 1
        wp.atomic_add(counts, label[p], 1)
        wp.atomic_add(msum, 0, m_p[p])

    @wp.kernel
    def masked_centroid(x: wp.array(dtype=wp.vec3), m_p: wp.array(dtype=float), mask: wp.array(dtype=int),
                        acc: wp.array(dtype=wp.vec3), macc: wp.array(dtype=float)):
        p = wp.tid()
        if mask[p] != 0:
            wp.atomic_add(acc, 0, m_p[p] * x[p])
            wp.atomic_add(macc, 0, m_p[p])

    @wp.kernel
    def masked_push(v: wp.array(dtype=wp.vec3), mask: wp.array(dtype=int), dv: wp.vec3):
        """Same velocity change for every masked particle (a force spread by mass)."""
        p = wp.tid()
        if mask[p] != 0:
            v[p] = v[p] + dv

    @wp.kernel
    def fluid_reset(F: wp.array(dtype=wp.mat33), model: wp.array(dtype=int)):
        p = wp.tid()
        if model[p] == 1:
            J = wp.max(wp.determinant(F[p]), 1.0e-6)
            c = wp.pow(J, 1.0 / 3.0)
            F[p] = wp.mat33(c, 0.0, 0.0, 0.0, c, 0.0, 0.0, 0.0, c)

    @wp.kernel
    def anchor_forces(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), fixed: wp.array(dtype=int),
                      m_p: wp.array(dtype=float), a_p: wp.array(dtype=int), a_j: wp.array(dtype=int),
                      a_t: wp.array(dtype=wp.vec3), a_k: wp.array(dtype=float), a_l0: wp.array(dtype=float),
                      dt: float, force_out: wp.array(dtype=float)):
        b = wp.tid()
        p = a_p[b]; j = a_j[b]
        target = a_t[b]
        if j >= 0:
            target = x[j]
        d = x[p] - target
        l = wp.length(d)
        f = wp.vec3(0.0, 0.0, 0.0)
        if l > 1.0e-9:
            f = -a_k[b] * (l - a_l0[b]) * (d / l)
        force_out[b] = wp.length(f)
        if fixed[p] == 0:
            wp.atomic_add(v, p, f * (dt / m_p[p]))
        if j >= 0:
            if fixed[j] == 0:
                wp.atomic_add(v, j, -f * (dt / m_p[j]))

    class PelvisMPM:
        def __init__(self, model: PelvisModel, device=None, cfl=0.3, damping=0.999):
            self.model = model
            self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
            self.dt = model.stable_dt(cfl)
            self.damping = damping
            self.ng = model.n_grid
            self.dx = model.dx_mm / 1000.0
            self.inv_dx = 1.0 / self.dx
            self.time = 0.0
            self.probe = None                       # dict(center_ras, radius_mm, vel_ras_mps)
            self.probe_impulse = np.zeros(3)
            n = model.n
            with wp.ScopedDevice(self.device):
                A = lambda a, t: wp.array(a, dtype=t)
                self.x = A(model.x0, wp.vec3)
                self.v = wp.zeros(n, dtype=wp.vec3)
                I = np.tile(np.eye(3, dtype=np.float32), (n, 1, 1))
                self.F = A(I, wp.mat33)
                self.C = wp.zeros(n, dtype=wp.mat33)
                self.m_p = A(model.mass, float); self.vol_p = A(model.vol, float)
                self.mu_p = A(model.mu, float); self.lam_p = A(model.lam, float)
                self.model_id = A(model.model_id, int); self.fixed = A(model.fixed, int)
                self.grid_v = wp.zeros(self.ng ** 3, dtype=wp.vec3)
                self.grid_m = wp.zeros(self.ng ** 3, dtype=float)
                self.sdf = A(model.sdf, float) if model.sdf is not None else None
                self.sdf_grad = A(model.sdf_grad, wp.vec3) if model.sdf is not None else None
                self.na = len(model.anchor_p)
                if self.na:
                    self.a_p = A(model.anchor_p, int); self.a_j = A(model.anchor_j, int)
                    self.a_t = A(model.anchor_target, wp.vec3); self.a_k = A(model.anchor_k, float)
                    self.a_l0 = A(model.anchor_l0, float)
                    self.a_force = wp.zeros(self.na, dtype=float)
                self.impulse = wp.zeros(1, dtype=wp.vec3)
                self.label_d = A(model.label, int)
                self.on_shaft = wp.zeros(n, dtype=int)
                nl = len(model.labels)
                self.tip_counts = wp.zeros(nl, dtype=int)
                self.tip_msum = wp.zeros(1, dtype=float)
                self.tip_flag = wp.zeros(n, dtype=int)
                self.contact = wp.zeros(n, dtype=int)
                self.c_acc = wp.zeros(1, dtype=wp.vec3)
                self.c_macc = wp.zeros(1, dtype=float)
                self.needle_imp = wp.zeros(2, dtype=float)
                self.step_imp = wp.zeros(2, dtype=float)
            self.needle = None
            ncfg = model.cfg.get("needle", {})
            th, fm, kl, self.r_cap_mm = needle_label_params(model, ncfg)
            cf = ncfg.get("cutting_force_N", {})
            self.cut_lab = np.array([float(cf.get(L["material"], cf.get("default", 0.2))) for L in model.labels])
            self.thresh_np = th
            self.k_contact = float(ncfg.get("contact_stiffness_N_per_mm", 0.5)) * 1000.0   # N/m
            # lateral tip contact while pressing: the tip is tied to the tissue point it touched by a
            # lateral spring (factor x k_contact; 0 = off), optionally Coulomb-capped at mu x axial force
            self.k_tip_lat = float(ncfg.get("tip_lateral_stiffness_factor", 1.0)) * self.k_contact
            mu = ncfg.get("tip_friction_coef")
            self.mu_tip = None if mu is None else float(mu)
            # size scale s of the tip contact region (cylinder radius 1.5 s, 0.5 s behind to 1.5 s ahead
            # of the tip): fixed in mm so the tissue's resistance to the tip does not change with the grid;
            # null = particle spacing (grid-dependent, the behaviour of the 8 mm calibration, where s = 4 mm)
            ts = ncfg.get("tip_region_scale_mm")
            self.tip_scale_mm = float(ts) if ts else float(model.h_mm)
            nmax = int(np.ceil(float(ncfg.get("length_mm", 200.0)) / float(ncfg.get("element_mm", 2.5)))) + 3
            with wp.ScopedDevice(self.device):
                self.fmax_lab = A(fm, float); self.klab = A(kl, float)
                self.captured = wp.zeros(n, dtype=int); self.offset = wp.zeros(n, dtype=wp.vec3); self.s0 = wp.zeros(n, dtype=float)
                self.Kn = wp.zeros(nmax, dtype=float); self.Bn = wp.zeros(nmax, dtype=wp.vec3)
                self.Wn = wp.zeros(nmax, dtype=wp.vec3)
            self.nmax = nmax
            self.kax_f = float(ncfg.get("axial_stiffness_factor", 1.0))
            self.needle_force = np.zeros(2)
            model.log(f"[pelvis] simulator on {self.device}: dt={self.dt * 1e6:.1f} us "
                      f"(c_max={model.c_max:.1f} m/s, CFL={cfl})")

        def step(self, n_steps=1):
            ng, dt, inv_dx = self.ng, float(self.dt), float(self.inv_dx)
            n = self.model.n
            g = wp.vec3(0.0, 0.0, 0.0)
            imp_total = np.zeros(3)
            with wp.ScopedDevice(self.device):
                for _ in range(n_steps):
                    wp.launch(mpm._zero_grid, dim=ng ** 3, inputs=[self.grid_v, self.grid_m])
                    wp.launch(p2g_mat, dim=n, inputs=[self.x, self.v, self.F, self.C, self.m_p, self.vol_p,
                                                      self.mu_p, self.lam_p, self.model_id,
                                                      self.grid_v, self.grid_m, ng, inv_dx, dt])
                    wp.launch(grid_update, dim=ng ** 3, inputs=[self.grid_v, self.grid_m, ng, dt, g,
                                                                float(self.damping), 2])
                    if self.probe is not None:
                        pr = self.probe
                        c = self.model.ras_to_sim(pr["center_ras"])
                        vel = np.asarray(pr["vel_ras_mps"], np.float32)
                        self.impulse.zero_()
                        wp.launch(sphere_bc, dim=ng ** 3, inputs=[self.grid_v, self.grid_m, ng, float(self.dx),
                                                                  wp.vec3(*c), float(pr["radius_mm"]) / 1000.0,
                                                                  wp.vec3(*vel), dt, self.impulse])
                        imp_total += self.impulse.numpy()[0]
                        pr["center_ras"] = np.asarray(pr["center_ras"], float) + vel * dt * 1000.0

                    if self.sdf is not None:
                        wp.launch(grid_sdf_slip, dim=ng ** 3,
                                  inputs=[self.grid_v, self.sdf, self.sdf_grad, float(self.dx)])
                    wp.launch(mpm._g2p, dim=n, inputs=[self.x, self.v, self.F, self.C, self.fixed,
                                                       self.grid_v, ng, inv_dx, dt])
                    wp.launch(fluid_reset, dim=n, inputs=[self.F, self.model_id])
                    if self.sdf is not None:
                        wp.launch(particle_sdf_project, dim=n,
                                  inputs=[self.x, self.v, self.fixed, self.sdf, self.sdf_grad, ng, inv_dx])
                    if self.needle is not None:
                        self._needle_tip(n, dt)
                        self._needle_shaft(n, dt)
                    if self.na:
                        wp.launch(anchor_forces, dim=self.na,
                                  inputs=[self.x, self.v, self.fixed, self.m_p, self.a_p, self.a_j,
                                          self.a_t, self.a_k, self.a_l0, dt, self.a_force])
                    self.time += dt
            # reaction force on the probe (tissue pushes back): -impulse / time
            self.probe_force = -imp_total / (n_steps * dt) if self.probe is not None else np.zeros(3)
            if self.needle is not None:
                imp = self.needle_imp.numpy().astype(float)
                imp[0] = self._tip_imp_acc; self._tip_imp_acc = 0.0
                self.needle_force = imp / (n_steps * dt)          # [tip, friction] resistance (N), + = resisting insertion
                self.needle_imp.zero_()
                nd = self.needle
                nd.log.append((self.time, nd.depth_mm(), float(imp.sum() / (n_steps * dt)),
                               float(self.needle_force[0]), float(self.needle_force[1]), nd.tip_deflection_mm()))

        def set_needle(self, needle):
            self.needle = needle
            self.on_shaft.zero_(); self.needle_imp.zero_()
            self.captured.zero_(); self.offset.zero_(); self.s0.zero_(); self.Wn.zero_()
            self._F_tip_axial = 0.0
            self._tip_lat = None      # (k N/m, target lateral tip position (e1, e2) m) while pressing
            self._a0 = None           # tip position relative to the pressed tissue's centroid at touch (m)
            self.tip_lat_force = np.zeros(3)   # lateral tissue force on the needle tip (N, RAS)
            self.tip_mode, self.tip_label = "free", -1
            self._z_cut_mm = 0.0      # deepest tip depth reached while not pressing (end of the cut track)
            self._tip_imp_acc = 0.0
            self._no_contact = 0
            # steps the needle needs to travel one particle spacing at full speed
            self._free_after = int(np.ceil((self.model.h_mm / 1000.0) / (needle.vmax * self.dt)))
            self.mode_log = []
            self.events = []          # (time, depth_mm, label name, force N): punctures

        def _needle_tip(self, n, dt):
            """Advance the needle one step; tip contact (press -> puncture -> cut)."""
            nd = self.needle
            vna = nd.advance(dt)                                   # axial needle speed (m/s)
            self._vax = vna
            d = nd.tip_dir().astype(np.float32)                    # tip acts along the bent tip direction
            tip_sim = self.model.ras_to_sim(nd.tip)
            s = self.tip_scale_mm / 1000.0
            r, back, front = 1.5 * s, 0.5 * s, 1.5 * s
            self.tip_counts.zero_(); self.tip_msum.zero_()
            wp.launch(tip_region, dim=n, inputs=[self.x, self.m_p, self.fixed, self.label_d, wp.vec3(*tip_sim),
                                                 wp.vec3(*d), r, back, front, self.tip_flag, self.tip_counts, self.tip_msum])
            c = self.tip_counts.numpy()
            lab = int(np.argmax(c)) if c.max() > 0 else -1
            self._no_contact = self._no_contact + 1 if lab < 0 else 0
            if lab < 0 and self.tip_mode != "press":
                if self._no_contact > self._free_after:
                    self.tip_mode, self.tip_label = "free", -1
            elif lab >= 0 and (lab != self.tip_label or self.tip_mode == "free") and self.tip_mode != "press":
                # new structure at the tip: grab the tissue ahead and start pressing
                self.tip_mode, self.tip_label = "press", lab
                wp.copy(self.contact, self.tip_flag)
                self._g0 = None
            self.mode_log.append((self.time, self.tip_mode, self.tip_label))
            if self.tip_mode != "press":
                self._z_cut_mm = max(self._z_cut_mm, nd.depth)
            F = 0.0
            if self.tip_mode == "press":
                self.c_acc.zero_(); self.c_macc.zero_()
                wp.launch(masked_centroid, dim=n, inputs=[self.x, self.m_p, self.contact, self.c_acc, self.c_macc])
                M = float(self.c_macc.numpy()[0])
                if M <= 0.0:
                    self.tip_mode = "free"
                else:
                    cen = self.c_acc.numpy()[0] / M
                    gap = float(np.dot(cen - tip_sim, d))           # tissue centre ahead of the tip (m)
                    if self._g0 is None:
                        self._g0 = gap
                        self._a0 = tip_sim - cen
                    pen = self._g0 - gap                            # tip advance relative to the tissue
                    F = self.k_contact * max(pen, 0.0)
                    if F > 0.0:
                        wp.launch(masked_push, dim=n, inputs=[self.v, self.contact, wp.vec3(*(d * (F * dt / M)))])
                    self._press_lateral(nd, tip_sim, cen, F, M, n, dt)
                    if F > self.thresh_np[self.tip_label]:
                        self.events.append((self.time, nd.depth_mm(), self.model.labels[self.tip_label]["name"], F))
                        self.tip_mode = "cut"
                        self.contact.zero_()
            elif self.tip_mode == "cut" and vna > 0.0 and lab >= 0:
                M = float(self.tip_msum.numpy()[0])
                if M > 0.0:
                    F = float(self.cut_lab[lab])
                    wp.launch(masked_push, dim=n, inputs=[self.v, self.tip_flag, wp.vec3(*(d * (F * dt / M)))])
                if lab != self.tip_label:                           # crossed into another structure
                    self.tip_mode, self.tip_label = "press", lab
                    wp.copy(self.contact, self.tip_flag); self._g0 = None
            if self.tip_mode != "press":
                self._tip_lat = None; self._a0 = None; self.tip_lat_force = np.zeros(3)
            self._tip_imp_acc += F * dt
            self._F_tip_axial = F
            # bevel: lateral force on the needle tip; the opposite force goes to the tissue there
            if F > 0.0 and nd.bevel_ratio > 0.0:
                bdir, _ = nd.bevel_dir()
                M = float(self.tip_msum.numpy()[0])
                if M > 0.0:
                    wp.launch(masked_push, dim=n, inputs=[self.v, self.tip_flag,
                                                          wp.vec3(*(-bdir * nd.bevel_ratio * F * dt / M).astype(np.float32))])

        def _press_lateral(self, nd, tip_sim, cen, F, M, n, dt):
            """Lateral tip-tissue contact while pressing. The tip stays tied to the tissue point it
            touched (anchor = pressed tissue centroid + offset at touch): a lateral spring between the
            needle tip and the anchor. On the needle it enters the next beam solve implicitly (spring
            on the tip node); the opposite force, from the current deflection, pushes the tissue.
            With tip_friction_coef mu the spring force is capped at mu x axial force (the anchor
            slides along the tissue)."""
            if self.k_tip_lat <= 0.0 or self._a0 is None:
                self._tip_lat = None
                return
            dax = nd.dir
            e1, e2 = nd.basis()
            ref = self.model.ras_to_sim(nd.ref_tip())
            anchor = cen + self._a0
            rel = tip_sim - anchor
            rel = rel - np.dot(rel, dax) * dax                      # lateral tip offset from the anchor (m)
            f = self.k_tip_lat * float(np.linalg.norm(rel))
            if self.mu_tip is not None and f > self.mu_tip * F:      # slip: move the anchor toward the tip
                keep = (self.mu_tip * F / f) if f > 0.0 else 0.0
                shift = rel * (1.0 - keep)
                self._a0 = self._a0 + shift
                anchor = anchor + shift; rel = rel - shift
            a_rel = anchor - ref
            self._tip_lat = (self.k_tip_lat, np.array([np.dot(a_rel, e1), np.dot(a_rel, e2)]))
            f_tissue = self.k_tip_lat * rel                          # needle pushes the tissue toward the tip
            self.tip_lat_force = -f_tissue
            if M > 0.0 and np.any(f_tissue != 0.0):
                wp.launch(masked_push, dim=n, inputs=[self.v, self.contact,
                                                      wp.vec3(*(f_tissue * dt / M).astype(np.float32))])

        def _needle_shaft(self, n, dt):
            nd = self.needle
            z = nd.beam.nodes(nd.depth / 1000.0)
            nn = len(z)
            T = self.model.ras_to_sim(nd.T); d = nd.dir.astype(np.float32)
            depth_m, ds = nd.depth / 1000.0, nd.ds_mm / 1000.0
            self.Kn.zero_(); self.Bn.zero_()
            wp.launch(shaft_accumulate, dim=n,
                      inputs=[self.x, self.v, self.m_p, self.fixed, self.label_d, self.captured, self.offset, self.s0,
                              wp.vec3(*T), wp.vec3(*d), depth_m, min(depth_m, self._z_cut_mm / 1000.0), ds, nn,
                              self.Wn, self.r_cap_mm / 1000.0,
                              self.klab, self.fmax_lab, self.kax_f, dt,
                              self.Kn, self.Bn, self.needle_imp])
            if nn < 2:
                return
            e1, e2 = nd.basis()
            K = self.Kn.numpy()[:nn].astype(float)
            B = self.Bn.numpy()[:nn].astype(float)
            b2 = np.column_stack([B @ e1, B @ e2])
            _, bv = nd.bevel_dir()
            f_tip = bv * nd.bevel_ratio * self._F_tip_axial
            if self._tip_lat is not None:                            # lateral tip contact (implicit)
                kt, wt = self._tip_lat
                K[-1] += kt; b2[-1] += kt * wt
            w, th = nd.beam.solve(z, K, b2, f_tip)
            nd.z, nd.w, nd.theta = z, w, th
            Wworld = np.zeros((self.nmax, 3), np.float32)
            Wworld[:nn] = w[:, :1] * e1 + w[:, 1:2] * e2
            wp.copy(self.Wn, wp.array(Wworld, dtype=wp.vec3, device=self.device))
            wp.launch(shaft_apply, dim=n,
                      inputs=[self.x, self.v, self.m_p, self.label_d, self.captured, self.offset,
                              wp.vec3(*T), wp.vec3(*d), depth_m, ds, nn, self.Wn, self.klab, dt])

        def punctured(self):
            return list(self.events)

        def reset_state(self):
            """Back to the rest state (positions, deformation, velocities, time, needle contacts)."""
            n = self.model.n
            with wp.ScopedDevice(self.device):
                wp.copy(self.x, wp.array(self.model.x0, dtype=wp.vec3))
                wp.copy(self.F, wp.array(np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)), dtype=wp.mat33))
            self.v.zero_(); self.C.zero_()
            self.time = 0.0
            if self.needle is not None:
                self.set_needle(self.needle)

        def positions_ras(self):
            return self.model.sim_to_ras(self.x.numpy())

        def displacement_mm(self):
            """Particle displacement in RAS mm (sim axes are RAS axes, scaled by 1000)."""
            return (self.x.numpy() - self.model.x0) * 1000.0

        def anchor_forces_N(self):
            return self.a_force.numpy() if self.na else np.zeros(0)

    return PelvisMPM
