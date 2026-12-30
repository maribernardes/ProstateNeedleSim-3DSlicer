"""Explicit MLS-MPM tissue solver with a flexible needle.

Uses three kernels from Steve Pieper's SlicerTissue (newton_tissue/mpm.py): _bspline_w,
_zero_grid, _g2p. Everything else (per-particle materials, fluid, bone contact, anchors,
needle coupling) is defined here.
"""
from __future__ import annotations
import os
import numpy as np
from ..anatomy import PelvisModel
from ..needle import needle_label_params

def make_simulator_class(mpm):
    """Build the simulator using Warp and Steve's helper kernels from mpm.py."""
    import warp as wp
    _bspline_w = mpm._bspline_w

    @wp.kernel
    def gather_vec3(src: wp.array(dtype=wp.vec3), idx: wp.array(dtype=int), out: wp.array(dtype=wp.vec3)):
        i = wp.tid()
        out[i] = src[idx[i]]

    @wp.kernel
    def idw_disp(x: wp.array(dtype=wp.vec3), x0: wp.array(dtype=wp.vec3), idx: wp.array2d(dtype=int),
                 w: wp.array2d(dtype=float), k: int, out: wp.array(dtype=wp.vec3)):
        """Display: displacement (mm) of surface vertices, inverse-distance weighted over k particles."""
        v = wp.tid()
        acc = wp.vec3(0.0, 0.0, 0.0)
        for j in range(k):
            pi = idx[v, j]
            acc += w[v, j] * (x[pi] - x0[pi])
        out[v] = acc * 1000.0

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

    # --- two-field contact (sliding interfaces); used only when sliding_contact is enabled -------------
    @wp.func
    def _bspline_dw(fx: float, i: int) -> float:
        """Derivative of the quadratic B-spline weight with respect to fx."""
        if i == 0:
            return -(1.5 - fx)
        elif i == 1:
            return -2.0 * (fx - 1.0)
        else:
            return fx - 0.5

    @wp.kernel
    def p2g_fields(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
                   C: wp.array(dtype=wp.mat33), m_p: wp.array(dtype=float), vol_p: wp.array(dtype=float),
                   mu_p: wp.array(dtype=float), lam_p: wp.array(dtype=float), model: wp.array(dtype=int),
                   field: wp.array(dtype=int), partner: wp.array(dtype=int),
                   grid_v: wp.array(dtype=wp.vec3), grid_m: wp.array(dtype=float),
                   grid_v1: wp.array(dtype=wp.vec3), grid_m1: wp.array(dtype=float),
                   grid_g1: wp.array(dtype=wp.vec3), grid_mp: wp.array(dtype=float),
                   n_grid: int, inv_dx: float, dt: float):
        """p2g_mat into field 0 or 1 by particle; plus the mass gradient of field 1 (interface normal)
        and the mass of field-0 particles that are sliding partners."""
        p = wp.tid()
        xp = x[p]; mp = m_p[p]; Vp = vol_p[p]; dx = 1.0 / inv_dx
        Fp = F[p]; J = wp.determinant(Fp)
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        tau = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        if model[p] == 1:
            tau = lam_p[p] * J * (J - 1.0) * I3
        else:
            Js = wp.max(J, 0.1)
            tau = mu_p[p] * (Fp @ wp.transpose(Fp) - I3) + lam_p[p] * wp.log(Js) * I3
        affine = (-4.0 * dt * inv_dx * inv_dx * Vp) * tau + mp * C[p]
        f = field[p]; pa = partner[p]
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
                    wz = _bspline_w(fz, dk)
                    w = wx * wy * wz
                    flat = gi * n_grid * n_grid + gj * n_grid + gk
                    dpos = wp.vec3(float(gi) * dx, float(gj) * dx, float(gk) * dx) - xp
                    mom = w * (mp * v[p] + affine @ dpos)
                    if f == 1:
                        wp.atomic_add(grid_v1, flat, mom)
                        wp.atomic_add(grid_m1, flat, w * mp)
                        gw = wp.vec3(_bspline_dw(fx, di) * wy * wz, wx * _bspline_dw(fy, dj) * wz,
                                     wx * wy * _bspline_dw(fz, dk))
                        # dw/dx_node = -dw/dx_particle: mass gradient at the node, pointing into field 1
                        wp.atomic_add(grid_g1, flat, (-mp * inv_dx) * gw)
                    else:
                        wp.atomic_add(grid_v, flat, mom)
                        wp.atomic_add(grid_m, flat, w * mp)
                        if pa != 0:
                            wp.atomic_add(grid_mp, flat, w * mp)

    @wp.kernel
    def field_contact(grid_v: wp.array(dtype=wp.vec3), grid_m: wp.array(dtype=float),
                      grid_v1: wp.array(dtype=wp.vec3), grid_m1: wp.array(dtype=float),
                      grid_g1: wp.array(dtype=wp.vec3), grid_mp: wp.array(dtype=float),
                      partner_frac: float, mu: float):
        """Where both fields have mass: slip (common normal velocity = centre-of-mass value, no separation,
        tangential velocities kept, optionally Coulomb-damped) if the field-0 mass there is mostly sliding
        partners, else stick (common velocity). Conserves momentum."""
        i = wp.tid()
        m0 = grid_m[i]; m1 = grid_m1[i]
        if m0 <= 0.0 or m1 <= 0.0:
            return
        v0 = grid_v[i]; v1 = grid_v1[i]
        vcm = (m0 * v0 + m1 * v1) / (m0 + m1)
        g = grid_g1[i]
        gl = wp.length(g)
        if grid_mp[i] < partner_frac * m0 or gl <= 0.0:
            grid_v[i] = vcm; grid_v1[i] = vcm
            return
        n = g / gl
        vn = wp.dot(vcm, n)
        t0 = v0 - wp.dot(v0, n) * n
        t1 = v1 - wp.dot(v1, n) * n
        if mu > 0.0:
            # Coulomb: the tangential velocity difference is reduced by at most mu x the normal velocity
            # change (Bardenhagen et al. 2000 form, both bodies treated as approaching)
            tcm = (m0 * t0 + m1 * t1) / (m0 + m1)
            dvn = wp.abs(wp.dot(v1, n) - vn)
            d0 = t0 - tcm; d1 = t1 - tcm
            l0 = wp.length(d0); l1 = wp.length(d1)
            if l0 > 0.0:
                t0 = tcm + d0 * wp.max(0.0, 1.0 - mu * dvn * (m1 / (m0 + m1)) / l0)
            if l1 > 0.0:
                t1 = tcm + d1 * wp.max(0.0, 1.0 - mu * dvn * (m0 / (m0 + m1)) / l1)
        grid_v[i] = t0 + vn * n
        grid_v1[i] = t1 + vn * n

    @wp.kernel
    def g2p_fields(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), F: wp.array(dtype=wp.mat33),
                   C: wp.array(dtype=wp.mat33), fixed: wp.array(dtype=int), field: wp.array(dtype=int),
                   grid_v: wp.array(dtype=wp.vec3), grid_v1: wp.array(dtype=wp.vec3),
                   n_grid: int, inv_dx: float, dt: float):
        """SlicerTissue _g2p (same arithmetic), reading the particle's own velocity field."""
        p = wp.tid()
        xp = x[p]
        dx = 1.0 / inv_dx
        f = field[p]
        bx = int(wp.floor(xp[0] * inv_dx - 0.5))
        by = int(wp.floor(xp[1] * inv_dx - 0.5))
        bz = int(wp.floor(xp[2] * inv_dx - 0.5))
        fx_x = xp[0] * inv_dx - float(bx)
        fx_y = xp[1] * inv_dx - float(by)
        fx_z = xp[2] * inv_dx - float(bz)
        new_v = wp.vec3(0.0, 0.0, 0.0)
        new_C = wp.mat33(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        for di in range(3):
            wx = _bspline_w(fx_x, di)
            gi = bx + di
            if gi < 0 or gi >= n_grid:
                continue
            for dj in range(3):
                wy = _bspline_w(fx_y, dj)
                gj = by + dj
                if gj < 0 or gj >= n_grid:
                    continue
                for dk in range(3):
                    wz = _bspline_w(fx_z, dk)
                    gk = bz + dk
                    if gk < 0 or gk >= n_grid:
                        continue
                    w = wx * wy * wz
                    flat = gi * n_grid * n_grid + gj * n_grid + gk
                    vi = grid_v[flat]
                    if f == 1:
                        vi = grid_v1[flat]
                    xi = wp.vec3(float(gi) * dx, float(gj) * dx, float(gk) * dx)
                    dpos = xi - xp
                    new_v = new_v + w * vi
                    new_C = new_C + (4.0 * inv_dx * inv_dx * w) * wp.outer(vi, dpos)
        I3 = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        F[p] = (I3 + dt * new_C) @ F[p]
        C[p] = new_C
        if fixed[p] == 0:
            v[p] = new_v
            x[p] = xp + dt * new_v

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
        z1 = float(j + 1) * ds
        if j == n - 2:                          # last element ends at the tip (length 0.5-1.5 ds)
            z1 = depth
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
        z1 = float(j + 1) * ds
        if j == n - 2:                          # last element ends at the tip (length 0.5-1.5 ds)
            z1 = depth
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
    def scale_velocity(v: wp.array(dtype=wp.vec3), C: wp.array(dtype=wp.mat33), a: float):
        p = wp.tid()
        v[p] = v[p] * a
        C[p] = C[p] * a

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
            self.dt0 = self.dt                      # time step without mass scaling
            # mass scaling (quasi-static speed-up): every particle mass x s gives dt x sqrt(s) and is
            # equivalent to the unscaled model with the needle sqrt(s) times faster. Auto: s = (v_ref / v)^2
            # for a needle slower than v_ref, so the run behaves as the unscaled model at v_ref
            ms = model.cfg.get("simulation", {}).get("mass_scaling", {})
            self.ms_auto = bool(ms.get("enabled", False))
            self.ms_vref = float(ms.get("reference_speed_mm_s", 50.0)) / 1000.0
            self.ms_max = float(ms.get("max_scale", 100.0))
            self.mass_scale = 1.0
            # CUDA graph of the per-step MPM kernels (one launch instead of ~12); PNS_NO_GRAPH=1 disables it
            self._use_graph = str(self.device).startswith("cuda") and os.environ.get("PNS_NO_GRAPH", "") != "1"
            self._graph, self._graph_dt = None, None
            # needle coupling every k MPM steps with k x dt impulses (host-side cost / k; 1 = every step):
            # simulation.needle_every, or the most steps within simulation.needle_interval_us of unscaled time
            # (mass scaling leaves omega x dt of the contact springs unchanged, so dt0 is the right measure)
            scfg = model.cfg.get("simulation", {})
            if scfg.get("needle_every") is not None:
                self.needle_every = max(1, int(scfg["needle_every"]))
            else:
                iv = float(scfg.get("needle_interval_us", 0.0) or 0.0) * 1e-6
                self.needle_every = max(1, int(np.floor(iv / self.dt0 + 1e-9)))
            self._needle_sub = 0
            # velocity damping: simulation.damping_time_s tau (s) -> factor exp(-dt / tau) per step, the same
            # decay in time on every grid; null = the legacy fixed factor per step (grid-dependent)
            tau = model.cfg.get("simulation", {}).get("damping_time_s")
            self.damping = float(np.exp(-self.dt / float(tau))) if tau else damping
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
                # multi-level grid (model.hier): one node array for all level lattices (ghost nodes included)
                self.ml = getattr(model, "hier", None) is not None
                self.n_nodes = model.hier.n_nodes if self.ml else self.ng ** 3
                self.grid_v = wp.zeros(self.n_nodes, dtype=wp.vec3)
                self.grid_m = wp.zeros(self.n_nodes, dtype=float)
                if self.ml:
                    self._init_ml(model, A)
                self.sdf = A(model.sdf, float) if model.sdf is not None else None
                self._init_sliding(model, A)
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
                self.contact = wp.zeros(n, dtype=int); self.rel_mask = wp.zeros(n, dtype=int)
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
            # after a puncture, the tip force falls from the puncture force to the cutting force over this
            # much needle travel (crack growth), instead of in one step; 0 = instantly
            self.release_mm = float(ncfg.get("puncture_release_mm", 0.0))
            # lateral tip contact while pressing: the tip is tied to the tissue point it touched by a
            # lateral spring (factor x k_contact; 0 = off), optionally Coulomb-capped at mu x axial force
            self.k_tip_lat = float(ncfg.get("tip_lateral_stiffness_factor", 1.0)) * self.k_contact
            # cut-direction tip constraint (CP16, experimental, 0 = off): while cutting, the tip is tied by a
            # lateral spring (factor x k_contact) to an anchor that advances along the tip's own tangent, so the
            # tip cuts along its direction instead of moving sideways freely through uncut tissue (nonholonomic
            # tip, Webster et al. IJRR 2006); the opposite force goes to the tissue at the tip
            self.k_tip_cut = float(ncfg.get("tip_cut_tangent_factor", 0.0)) * self.k_contact
            mu = ncfg.get("tip_friction_coef")
            # normal reaction of a sloped tissue surface while pressing: lateral force = gain x axial force
            # x surface slope (tan of the angle between the surface normal and the needle), toward the
            # side where the surface recedes; slope estimated at touch from the pressed tissue (0 = off)
            # both may be a number (all structures) or a dict by material with "default" (like the puncture
            # forces): the tip can slide more easily on some structures (e.g. skin) than on others
            def per_label(v, dflt):
                if isinstance(v, dict):
                    vals = [v.get(L["material"], v.get("default", dflt)) for L in model.labels]
                else:
                    vals = [v] * len(model.labels)
                return [None if x is None else float(x) for x in vals]
            self.gain_lab = [0.0 if g is None else g for g in per_label(ncfg.get("tip_normal_reaction", 0.0), 0.0)]
            self.normal_gain = max(self.gain_lab) if self.gain_lab else 0.0      # > 0: some structure reacts
            self.max_slope = float(ncfg.get("tip_normal_max_slope", 1.0))
            self.mu_lab = per_label(mu, None)
            self.mu_tip = None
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
                # host mirrors for the per-step needle read-backs (pinned on CUDA: async copies, one sync)
                pin = str(self.device).startswith("cuda")
                H = lambda a: wp.zeros(a.shape, dtype=a.dtype, device="cpu", pinned=pin)
                self._h_counts, self._h_msum = H(self.tip_counts), H(self.tip_msum)
                self._h_cacc, self._h_cmacc = H(self.c_acc), H(self.c_macc)
                self._h_Kn, self._h_Bn, self._h_Wn = H(self.Kn), H(self.Bn), H(self.Wn)
            self.nmax = nmax
            self.kax_f = float(ncfg.get("axial_stiffness_factor", 1.0))
            self.needle_force = np.zeros(2)
            model.log(f"[pelvis] simulator on {self.device}: dt={self.dt * 1e6:.1f} us, needle every {self.needle_every} "
                      f"(c_max={model.c_max:.1f} m/s, CFL={cfl})")

        def set_mass_scale(self, s):
            """Particle masses = model masses x s, dt = dt0 x sqrt(s). Velocities (and C) are divided by
            sqrt(s_new / s_old), so the state is the same point of the equivalent unscaled trajectory."""
            s = max(float(s), 1.0)
            if abs(s - self.mass_scale) < 1e-9 * s:
                return
            r = s / self.mass_scale
            with wp.ScopedDevice(self.device):
                wp.copy(self.m_p, wp.array((self.model.mass * np.float32(s)).astype(np.float32), dtype=float))
                wp.launch(scale_velocity, dim=self.model.n, inputs=[self.v, self.C, float(1.0 / np.sqrt(r))])
            if getattr(self, "_release", None) is not None:
                Fp, z0, Mr = self._release; self._release = (Fp, z0, Mr * r)
            self.mass_scale = s
            self.dt = self.dt0 * float(np.sqrt(s))
            if self.needle is not None and self.needle.vmax > 0.0:
                self._free_after = int(np.ceil((self.model.h_mm / 1000.0) / (self.needle.vmax * self.dt * self.needle_every)))

        def auto_mass_scale(self):
            """Mass scale for the current needle speed (1 if off, the needle is faster than v_ref, or none)."""
            if not self.ms_auto or self.needle is None or self.needle.vmax <= 0.0:
                return 1.0
            return float(np.clip((self.ms_vref / self.needle.vmax) ** 2, 1.0, self.ms_max))

        def _init_ml(self, model, A):
            from . import multilevel as _ml
            h = model.hier
            self.mlk = _ml.make_solver_kernels(wp)
            inv, off, lo, dim = h.level_params()
            self.ml_inv = A(inv, float); self.ml_off = A(off, int)
            self.ml_lo = A(lo.astype(np.int32), wp.vec3i); self.ml_dim = A(dim.astype(np.int32), wp.vec3i)
            self.ml_plev = A(model.plev.astype(np.int32), int)
            self.ml_real = A(h.real, int); self.ml_edge = A(h.edge, int); self.ml_finer = A(h.finer, int)
            # p2g reads real[g] != 1 as "accumulate the APIC moment": 1 = real, 0 = ghost, 2 = alias ghost (no moment)
            self.ml_real_p2g = A(np.where(h.real == 1, 1, np.where(h.need_moment == 1, 0, 2)).astype(np.int32), int)
            self.ml_node_x = A(h.node_x, wp.vec3)
            self.ml_cs = A(h.cons_src, int); self.ml_cd = A(h.cons_dst, int); self.ml_cw = A(h.cons_w, float)
            self.ml_nc = len(h.cons_src)
            # APIC moment correction in the restriction (exact affine transfer across levels; costs ~2/3 of P2G)
            self.ml_moment = 1 if (model.cfg.get("refinement", {}) or {}).get("moment_correction", True) else 0
            self.grid_A = wp.zeros(self.n_nodes, dtype=wp.mat33)
            self.ml_diag = wp.zeros(2, dtype=int)
            self._ml_dummy_i = wp.zeros(1, dtype=int)
            if model.sdf is not None:
                self.ml_sdf = A(model.node_sdf, float); self.ml_sdf_grad = A(model.node_sdf_grad, wp.vec3)
                self.ml_band = A((h.dx0 * 2.0 ** h.node_level).astype(np.float32), float)

        def ml_diagnostics(self):
            """(stencil nodes outside the level boxes, stencil nodes inside a finer region), summed over steps."""
            return tuple(int(v) for v in self.ml_diag.numpy()) if self.ml else (0, 0)

        def _mpm_grid_ml(self, dt, n, g):
            K, N = self.mlk, self.n_nodes
            sl = 1 if self.sliding else 0
            wp.launch(K["zero_ml"], dim=N, inputs=[self.grid_v, self.grid_m, self.grid_A])
            if sl:
                wp.launch(K["zero_ml"], dim=N, inputs=[self.grid_v1, self.grid_m1, self.grid_A1])
                wp.launch(K["zero_aux"], dim=N, inputs=[self.grid_g1, self.grid_mp])
                f, pa, v1, m1, A1, g1, mp = (self.field, self.partner, self.grid_v1, self.grid_m1, self.grid_A1,
                                             self.grid_g1, self.grid_mp)
            else:
                f, pa = self._ml_dummy_i, self._ml_dummy_i
                v1, m1, A1, g1, mp = self.grid_v, self.grid_m, self.grid_A, self.grid_v, self.grid_m
            wp.launch(K["p2g_ml"], dim=n, inputs=[self.x, self.v, self.F, self.C, self.m_p, self.vol_p, self.mu_p,
                                                  self.lam_p, self.model_id, f, pa, sl, self.ml_plev, self.ml_inv,
                                                  self.ml_off, self.ml_lo, self.ml_dim, self.ml_real_p2g, self.ml_finer,
                                                  self.grid_v, self.grid_m, self.grid_A, v1, m1, A1, g1, mp,
                                                  self.ml_diag, dt, self.ml_moment])
            if self.ml_nc:
                wp.launch(K["restrict_ml"], dim=self.ml_nc,
                          inputs=[self.ml_cs, self.ml_cd, self.ml_cw, self.ml_node_x, sl, self.grid_v, self.grid_m,
                                  self.grid_A, v1, m1, A1, g1, mp])
            if sl:
                wp.launch(K["update"], dim=N, inputs=[self.grid_m1, self.grid_v1, self.ml_real, self.ml_edge, dt, g,
                                                      float(self.damping)])
            wp.launch(K["update"], dim=N, inputs=[self.grid_m, self.grid_v, self.ml_real, self.ml_edge, dt, g,
                                                  float(self.damping)])
            if sl:
                wp.launch(field_contact, dim=N,
                          inputs=[self.grid_v, self.grid_m, self.grid_v1, self.grid_m1, self.grid_g1,
                                  self.grid_mp, self.partner_frac, self.slide_mu])

        def _mpm_g2p_ml(self, dt, n):
            K, N = self.mlk, self.n_nodes
            sl = 1 if self.sliding else 0
            fields = [self.grid_v] + ([self.grid_v1] if sl else [])
            for gvf in fields:
                if self.sdf is not None:
                    wp.launch(K["sdf_slip_ml"], dim=N, inputs=[gvf, self.ml_real, self.ml_sdf, self.ml_sdf_grad,
                                                              self.ml_band])
                if self.ml_nc:
                    wp.launch(K["zero_ghost_v"], dim=N, inputs=[self.ml_real, gvf])
                    wp.launch(K["prolong"], dim=self.ml_nc, inputs=[self.ml_cs, self.ml_cd, self.ml_cw, gvf])
            wp.launch(K["g2p_ml"], dim=n, inputs=[self.x, self.v, self.F, self.C, self.fixed,
                                                  self.field if sl else self._ml_dummy_i, sl, self.ml_plev,
                                                  self.ml_inv, self.ml_off, self.ml_lo, self.ml_dim,
                                                  self.grid_v, self.grid_v1 if sl else self.grid_v, dt])
            wp.launch(fluid_reset, dim=n, inputs=[self.F, self.model_id])
            if self.sdf is not None:
                wp.launch(particle_sdf_project, dim=n,
                          inputs=[self.x, self.v, self.fixed, self.sdf, self.sdf_grad, self.ng, float(self.inv_dx)])

        def _mpm_grid(self, ng, dt, inv_dx, n, g):
            """P2G and grid update (graph-capturable: no host reads)."""
            if self.ml:
                return self._mpm_grid_ml(dt, n, g)
            wp.launch(mpm._zero_grid, dim=ng ** 3, inputs=[self.grid_v, self.grid_m])
            if self.sliding:
                wp.launch(mpm._zero_grid, dim=ng ** 3, inputs=[self.grid_v1, self.grid_m1])
                wp.launch(mpm._zero_grid, dim=ng ** 3, inputs=[self.grid_g1, self.grid_mp])
                wp.launch(p2g_fields, dim=n, inputs=[self.x, self.v, self.F, self.C, self.m_p, self.vol_p,
                                                     self.mu_p, self.lam_p, self.model_id,
                                                     self.field, self.partner,
                                                     self.grid_v, self.grid_m, self.grid_v1, self.grid_m1,
                                                     self.grid_g1, self.grid_mp, ng, inv_dx, dt])
                wp.launch(grid_update, dim=ng ** 3, inputs=[self.grid_v1, self.grid_m1, ng, dt, g,
                                                            float(self.damping), 2])
            else:
                wp.launch(p2g_mat, dim=n, inputs=[self.x, self.v, self.F, self.C, self.m_p, self.vol_p,
                                                  self.mu_p, self.lam_p, self.model_id,
                                                  self.grid_v, self.grid_m, ng, inv_dx, dt])
            wp.launch(grid_update, dim=ng ** 3, inputs=[self.grid_v, self.grid_m, ng, dt, g,
                                                        float(self.damping), 2])
            if self.sliding:
                wp.launch(field_contact, dim=ng ** 3,
                          inputs=[self.grid_v, self.grid_m, self.grid_v1, self.grid_m1, self.grid_g1,
                                  self.grid_mp, self.partner_frac, self.slide_mu])

        def _mpm_g2p(self, ng, dt, inv_dx, n):
            """Grid boundary conditions, G2P and particle projection (graph-capturable)."""
            if self.ml:
                return self._mpm_g2p_ml(dt, n)
            if self.sdf is not None:
                wp.launch(grid_sdf_slip, dim=ng ** 3,
                          inputs=[self.grid_v, self.sdf, self.sdf_grad, float(self.dx)])
                if self.sliding:
                    wp.launch(grid_sdf_slip, dim=ng ** 3,
                              inputs=[self.grid_v1, self.sdf, self.sdf_grad, float(self.dx)])
            if self.sliding:
                wp.launch(g2p_fields, dim=n, inputs=[self.x, self.v, self.F, self.C, self.fixed, self.field,
                                                     self.grid_v, self.grid_v1, ng, inv_dx, dt])
            else:
                wp.launch(mpm._g2p, dim=n, inputs=[self.x, self.v, self.F, self.C, self.fixed,
                                                   self.grid_v, ng, inv_dx, dt])
            wp.launch(fluid_reset, dim=n, inputs=[self.F, self.model_id])
            if self.sdf is not None:
                wp.launch(particle_sdf_project, dim=n,
                          inputs=[self.x, self.v, self.fixed, self.sdf, self.sdf_grad, ng, inv_dx])

        def step(self, n_steps=1):
            if self.ms_auto:
                self.set_mass_scale(self.auto_mass_scale())
            ng, dt, inv_dx = self.ng, float(self.dt), float(self.inv_dx)
            n = self.model.n
            g = wp.vec3(0.0, 0.0, 0.0)
            imp_total = np.zeros(3)
            with wp.ScopedDevice(self.device):
                use_graph = self._use_graph and self.probe is None
                if use_graph and self._graph_dt != dt:
                    with wp.ScopedCapture() as cap:
                        self._mpm_grid(ng, dt, inv_dx, n, g)
                        self._mpm_g2p(ng, dt, inv_dx, n)
                    self._graph, self._graph_dt = cap.graph, dt
                for _ in range(n_steps):
                    if use_graph:
                        wp.capture_launch(self._graph)
                    else:
                        self._mpm_grid(ng, dt, inv_dx, n, g)
                    if self.probe is not None:
                        if self.ml:
                            raise NotImplementedError("probe (sphere_bc) is not available on the multi-level grid")
                        pr = self.probe
                        c = self.model.ras_to_sim(pr["center_ras"])
                        vel = np.asarray(pr["vel_ras_mps"], np.float32)
                        self.impulse.zero_()
                        wp.launch(sphere_bc, dim=ng ** 3, inputs=[self.grid_v, self.grid_m, ng, float(self.dx),
                                                                  wp.vec3(*c), float(pr["radius_mm"]) / 1000.0,
                                                                  wp.vec3(*vel), dt, self.impulse])
                        imp_total += self.impulse.numpy()[0]
                        pr["center_ras"] = np.asarray(pr["center_ras"], float) + vel * dt * 1000.0
                    if not use_graph:
                        self._mpm_g2p(ng, dt, inv_dx, n)
                    if self.needle is not None:
                        self._needle_sub += 1
                        if self._needle_sub >= self.needle_every:
                            self._needle_sub = 0
                            dtn = dt * self.needle_every
                            self._needle_tip(n, dtn)
                            self._needle_shaft(n, dtn)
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

        def _init_sliding(self, model, A):
            """Two-field sliding contact (config 'sliding_contact'): field 1 = the body (materials in
            'body_materials'), field 0 = everything else. Partners = field-0 labels that slide on the body:
            the structures paired with a body segment in 'sliding_pairs' (name substrings), plus
            'extra_partner_materials'. Off unless sliding_contact.enabled."""
            sc = model.cfg.get("sliding_contact", {}) or {}
            self.sliding = bool(sc.get("enabled", False))
            self.slide_report = None
            if not self.sliding:
                return
            body_mat = set(sc.get("body_materials", ["prostate"]))
            body = np.array([L["material"] in body_mat for L in model.labels])
            body_names = [L["name"].lower() for L, b in zip(model.labels, body) if b]
            keys = set()
            for a, b in model.cfg.get("sliding_pairs", []):
                for x, y in ((a, b), (b, a)):
                    if any(x.lower() in nm for nm in body_names):
                        keys.add(y.lower())
            extra = set(sc.get("extra_partner_materials", []))
            partner = np.array([(not bb) and (any(k in L["name"].lower() for k in keys) or L["material"] in extra)
                                for L, bb in zip(model.labels, body)])
            self.field = A(body[model.label].astype(np.int32), int)
            self.partner = A(partner[model.label].astype(np.int32), int)
            self.partner_frac = float(sc.get("partner_fraction", 0.5))
            self.slide_mu = float(sc.get("friction_coef", 0.0))
            n3 = self.n_nodes
            self.grid_v1 = wp.zeros(n3, dtype=wp.vec3); self.grid_m1 = wp.zeros(n3, dtype=float)
            self.grid_g1 = wp.zeros(n3, dtype=wp.vec3); self.grid_mp = wp.zeros(n3, dtype=float)
            if self.ml:
                self.grid_A1 = wp.zeros(n3, dtype=wp.mat33)
            self.slide_report = dict(body=[L["name"] for L, b in zip(model.labels, body) if b],
                                     partners=[L["name"] for L, q in zip(model.labels, partner) if q],
                                     particles_body=int(body[model.label].sum()), friction=self.slide_mu)
            model.log(f"[sliding] body {self.slide_report['body']} slides on {self.slide_report['partners']}"
                      f" (mu {self.slide_mu}); elsewhere it sticks")

        def set_needle(self, needle):
            self.needle = needle
            self.on_shaft.zero_(); self.needle_imp.zero_()
            self.captured.zero_(); self.offset.zero_(); self.s0.zero_(); self.Wn.zero_()
            self._F_tip_axial = 0.0
            self._release = None      # (puncture force N, depth mm at puncture) while the force is released
            self._rel_lat = None      # lateral tip contact of the punctured tissue, released with the axial force
            self._tip_lat_rel = None  # its tip spring (k, target) for the beam solve, alongside _tip_lat
            self._open = set()        # labels punctured and not yet left (tissue of that label still at the tip)
            self._tip_lat = None      # (k N/m, target lateral tip position (e1, e2) m) while pressing
            self._a0 = None           # tip position relative to the pressed tissue's centroid at touch (m)
            self._cut_w = None        # cut-direction anchor (e1, e2) m, and the depth (mm) it refers to
            self._cut_z = None
            self._tip_cut = None      # (k N/m, anchor (e1, e2) m) while cutting
            self.tip_cut_force = np.zeros(3)   # cut-direction lateral force on the needle tip (N, RAS)
            self.tip_lat_force = np.zeros(3)   # lateral tissue force on the needle tip (N, RAS)
            self._slope = None        # surface slope vector (lateral, tan) of the pressed structure at touch
            self.tip_norm_force = np.zeros(3)  # normal-reaction lateral force on the needle tip (N, RAS)
            self._press_fn = np.zeros(3)       # its part from the structure being pressed
            self.slope_log = []       # (depth mm, label, slope vector) at each touch
            self.tip_mode, self.tip_label = "free", -1
            self._z_cut_mm = 0.0      # deepest tip depth reached while not pressing (end of the cut track)
            self._tip_imp_acc = 0.0
            self._no_contact = 0
            # steps the needle needs to travel one particle spacing at full speed
            self._free_after = int(np.ceil((self.model.h_mm / 1000.0) / (needle.vmax * self.dt * self.needle_every)))
            self.mode_log = []
            self.events = []          # (time, depth_mm, label name, force N): punctures

        def _fetch(self, *pairs):
            """Copy device arrays to their host mirrors with one synchronisation; numpy views."""
            for h, d in pairs:
                wp.copy(h, d)
            wp.synchronize_device(self.device)
            return [h.numpy() for h, _ in pairs]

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
            c, msum = self._fetch((self._h_counts, self.tip_counts), (self._h_msum, self.tip_msum))
            self._M_tip = float(msum[0])                           # mass in the tip region (this step)
            lab = int(np.argmax(c)) if c.max() > 0 else -1
            # a punctured structure stays open until none of it is left in the tip region: re-entering it
            # (labels alternate inside a thick or mixed layer) continues the cut instead of a new press
            self._open = {L for L in self._open if c[L] > 0}
            self._no_contact = self._no_contact + 1 if lab < 0 else 0
            if lab < 0 and self.tip_mode != "press":
                if self._no_contact > self._free_after:
                    self.tip_mode, self.tip_label = "free", -1
            elif lab >= 0 and (lab != self.tip_label or self.tip_mode == "free") and self.tip_mode != "press":
                if lab in self._open:                               # back in a structure already punctured
                    self.tip_mode, self.tip_label = "cut", lab
                else:                                               # new structure: grab the tissue ahead and press
                    self.tip_mode, self.tip_label = "press", lab
                    wp.copy(self.contact, self.tip_flag)
                    self._g0 = None
            self.mode_log.append((self.time, self.tip_mode, self.tip_label))
            self._tip_lat_rel = None
            if self.tip_mode != "press":
                self._press_fn = np.zeros(3)
            self.tip_norm_force = self._press_fn.copy()             # + the released tissue's part, added below
            if self.tip_mode != "press":
                self._z_cut_mm = max(self._z_cut_mm, nd.depth)
            F = 0.0
            if self.tip_mode == "press":
                self.c_acc.zero_(); self.c_macc.zero_()
                wp.launch(masked_centroid, dim=n, inputs=[self.x, self.m_p, self.contact, self.c_acc, self.c_macc])
                cacc, cm = self._fetch((self._h_cacc, self.c_acc), (self._h_cmacc, self.c_macc))
                M = float(cm[0])
                if M <= 0.0:
                    self.tip_mode = "free"
                else:
                    cen = cacc[0] / M
                    gap = float(np.dot(cen - tip_sim, d))           # tissue centre ahead of the tip (m)
                    if self._g0 is None:
                        self._g0 = gap
                        self._a0 = tip_sim - cen
                        self.mu_tip = self.mu_lab[self.tip_label]
                        self._gain = self.gain_lab[self.tip_label]
                        self._slope = self._surface_slope(tip_sim, d, n) if self._gain > 0.0 else None
                    pen = self._g0 - gap                            # tip advance relative to the tissue
                    F = self.k_contact * max(pen, 0.0)
                    if F > 0.0:
                        wp.launch(masked_push, dim=n, inputs=[self.v, self.contact, wp.vec3(*(d * (F * dt / M)))])
                    self._press_lateral(nd, tip_sim, cen, F, M, n, dt)
                    if self._slope is not None and F > 0.0:
                        fn = self._gain * F * self._slope                # tissue force on the needle tip (N)
                        self._press_fn = fn; self.tip_norm_force = fn.copy()
                        wp.launch(masked_push, dim=n, inputs=[self.v, self.contact,
                                                              wp.vec3(*(-fn * dt / M).astype(np.float32))])
                    if F > self.thresh_np[self.tip_label]:
                        self.events.append((self.time, nd.depth_mm(), self.model.labels[self.tip_label]["name"], F))
                        self._open.add(self.tip_label)
                        self.tip_mode = "cut"
                        if self.release_mm > 0.0 and F > self._release_left(nd):   # keep loading the punctured tissue
                            wp.copy(self.rel_mask, self.contact)
                            # the cutting force starts at once (next step), so only the excess over it is
                            # released: the total stays continuous at puncture (adding the cutting force on top
                            # kicked the tissue forward by up to 0.9 mm, then it recoiled)
                            self._release = (max(F - float(self.cut_lab[self.tip_label]), 0.0), nd.depth, M)
                            # the lateral tip contact (tip spring, sloped-surface reaction) is released with it:
                            # dropping it in one step made the needle spring back 1-2 mm at each puncture
                            self._rel_lat = (self._a0, self.mu_tip, self._gain, self._slope)
                        self.contact.zero_()
            elif self.tip_mode == "cut" and vna > 0.0 and lab >= 0:
                M = self._M_tip
                if M > 0.0:
                    F = float(self.cut_lab[lab])
                    wp.launch(masked_push, dim=n, inputs=[self.v, self.tip_flag, wp.vec3(*(d * (F * dt / M)))])
                if lab != self.tip_label:                           # crossed into another structure
                    if lab in self._open:
                        self.tip_label = lab
                    else:
                        self.tip_mode, self.tip_label = "press", lab
                        wp.copy(self.contact, self.tip_flag); self._g0 = None
            if self.tip_mode != "press":
                self._tip_lat = None; self._a0 = None; self.tip_lat_force = np.zeros(3)
                self._slope = None; self.tip_norm_force = np.zeros(3)
            if self._release is not None:
                # gradual puncture: the force on the punctured tissue falls linearly to 0 over release_mm of
                # needle travel (crack growth) instead of vanishing in one step
                Fp, z0, Mr = self._release
                frac = (nd.depth - z0) / self.release_mm
                if frac >= 1.0 or vna < 0.0:
                    self._release = None; self._rel_lat = None
                else:
                    keep = 1.0 - max(frac, 0.0)
                    Fr = Fp * keep
                    wp.launch(masked_push, dim=n, inputs=[self.v, self.rel_mask, wp.vec3(*(d * (Fr * dt / Mr)))])
                    F += Fr
                    if self._rel_lat is not None:            # also while pressing the next structure
                        self._release_lateral(nd, tip_sim, keep, Fr, Mr, n, dt)
            self._cut_constraint(nd, n, dt)
            self._tip_imp_acc += F * dt
            self._F_tip_axial = F
            # bevel: lateral force on the needle tip; the opposite force goes to the tissue there
            if F > 0.0 and nd.bevel_ratio > 0.0:
                bdir, _ = nd.bevel_dir()
                M = self._M_tip
                if M > 0.0:
                    wp.launch(masked_push, dim=n, inputs=[self.v, self.tip_flag,
                                                          wp.vec3(*(-bdir * nd.bevel_ratio * F * dt / M).astype(np.float32))])

        def _cut_constraint(self, nd, n, dt):
            """Cut-direction tip constraint (see k_tip_cut): anchor advanced along the tip tangent."""
            # also while pressing the next structure: switching it off there made the tip lose its lateral
            # support in one step (the needle straightened by up to 0.7 mm at each new press)
            # (it is not started by a press: the first contact, at the skin, is unchanged)
            if (self.k_tip_cut <= 0.0 or self.tip_mode == "free" or nd.w.shape[0] < 2
                    or (self.tip_mode == "press" and self._cut_w is None)):
                self._cut_w = None; self._tip_cut = None; self.tip_cut_force = np.zeros(3)
                return
            w_tip = nd.w[-1].astype(float)
            if self._cut_w is None:
                self._cut_w = w_tip.copy(); self._cut_z = nd.depth
            elif nd.depth > self._cut_z:
                self._cut_w = self._cut_w + (nd.depth - self._cut_z) / 1000.0 * nd.theta[-1].astype(float)
                self._cut_z = nd.depth
            self._tip_cut = (self.k_tip_cut, self._cut_w.copy())
            e1, e2 = nd.basis()
            rel = (w_tip - self._cut_w)
            f_tissue = self.k_tip_cut * (rel[0] * e1 + rel[1] * e2)     # needle pushes the tissue toward the tip
            self.tip_cut_force = -f_tissue
            M = self._M_tip
            if M > 0.0 and np.any(f_tissue != 0.0):
                wp.launch(masked_push, dim=n, inputs=[self.v, self.tip_flag,
                                                      wp.vec3(*(f_tissue * dt / M).astype(np.float32))])

        def _surface_slope(self, tip_sim, d, n):
            """Slope of the pressed structure's surface at touch, from the segmentation (grid-independent):
            the tip is mapped back to the reference configuration with the mean displacement of the grabbed
            tissue, then PelvisModel.surface_slope. Returns the lateral slope vector (RAS == sim axes) or None."""
            mask = self.contact.numpy().astype(bool)
            if not mask.any():
                return None
            mdl = self.model
            w = mdl.mass[mask].astype(float)
            ref = (mdl.ras0[mask] * w[:, None]).sum(0) / w.sum()
            cur = (mdl.sim_to_ras(self.x.numpy()[mask]) * w[:, None]).sum(0) / w.sum()
            tip_ref = mdl.sim_to_ras(tip_sim) - (cur - ref)
            g = mdl.surface_slope(self.tip_label, tip_ref, np.asarray(d, float), max_slope=self.max_slope)
            self.slope_log.append((self.needle.depth_mm(), self.tip_label, None if g is None else g.copy()))
            return g

        def _release_left(self, nd):
            """Force still applied by the current puncture release (N), 0 if none."""
            if self._release is None:
                return 0.0
            Fp, z0, _ = self._release
            return Fp * max(0.0, 1.0 - (nd.depth - z0) / self.release_mm)

        def _release_lateral(self, nd, tip_sim, keep, Fr, Mr, n, dt):
            """Lateral tip contact with the tissue just punctured, scaled by keep (1 -> 0 over
            puncture_release_mm): the tip spring (stiffness x keep, friction cap mu x released axial force) and
            the sloped-surface reaction (x released axial force)."""
            a0, mu, gain, slope = self._rel_lat
            if a0 is not None and self.k_tip_lat > 0.0:
                self.c_acc.zero_(); self.c_macc.zero_()
                wp.launch(masked_centroid, dim=n, inputs=[self.x, self.m_p, self.rel_mask, self.c_acc, self.c_macc])
                cacc, cm = self._fetch((self._h_cacc, self.c_acc), (self._h_cmacc, self.c_macc))
                if float(cm[0]) > 0.0:
                    cen = cacc[0] / float(cm[0])
                    a0 = self._press_lateral(nd, tip_sim, cen, Fr, Mr, n, dt, mask=self.rel_mask, a0=a0, mu=mu,
                                             k_scale=keep)
            if slope is not None and gain > 0.0 and Fr > 0.0:
                fn = gain * Fr * slope
                self.tip_norm_force = self.tip_norm_force + fn
                wp.launch(masked_push, dim=n, inputs=[self.v, self.rel_mask,
                                                      wp.vec3(*(-fn * dt / Mr).astype(np.float32))])
            self._rel_lat = (a0, mu, gain, slope)

        def _press_lateral(self, nd, tip_sim, cen, F, M, n, dt, mask=None, a0=None, mu=None, k_scale=1.0):
            """Lateral tip-tissue contact while pressing. The tip stays tied to the tissue point it
            touched (anchor = pressed tissue centroid + offset at touch): a lateral spring between the
            needle tip and the anchor. On the needle it enters the next beam solve implicitly (spring
            on the tip node); the opposite force, from the current deflection, pushes the tissue.
            With tip_friction_coef mu the spring force is capped at mu x axial force (the anchor
            slides along the tissue)."""
            pressing = mask is None
            if pressing:
                mask, a0, mu = self.contact, self._a0, self.mu_tip
            k = self.k_tip_lat * k_scale
            if k <= 0.0 or a0 is None:
                if pressing:
                    self._tip_lat = None
                return a0
            dax = nd.dir
            e1, e2 = nd.basis()
            ref = self.model.ras_to_sim(nd.ref_tip())
            anchor = cen + a0
            rel = tip_sim - anchor
            rel = rel - np.dot(rel, dax) * dax                      # lateral tip offset from the anchor (m)
            f = k * float(np.linalg.norm(rel))
            if mu is not None and f > mu * F:                        # slip: move the anchor toward the tip
                keep = (mu * F / f) if f > 0.0 else 0.0
                shift = rel * (1.0 - keep)
                a0 = a0 + shift
                anchor = anchor + shift; rel = rel - shift
            a_rel = anchor - ref
            spring = (k, np.array([np.dot(a_rel, e1), np.dot(a_rel, e2)]))
            f_tissue = k * rel                                       # needle pushes the tissue toward the tip
            if pressing:
                self._a0 = a0; self._tip_lat = spring; self.tip_lat_force = -f_tissue
            else:
                self._tip_lat_rel = spring
            if M > 0.0 and np.any(f_tissue != 0.0):
                wp.launch(masked_push, dim=n, inputs=[self.v, mask,
                                                      wp.vec3(*(f_tissue * dt / M).astype(np.float32))])
            return a0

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
            Kh, Bh = self._fetch((self._h_Kn, self.Kn), (self._h_Bn, self.Bn))
            K = Kh[:nn].astype(float)
            B = Bh[:nn].astype(float)
            b2 = np.column_stack([B @ e1, B @ e2])
            _, bv = nd.bevel_dir()
            f_tip = bv * nd.bevel_ratio * self._F_tip_axial
            if np.any(self.tip_norm_force != 0.0):                   # normal reaction of a sloped surface
                f_tip = f_tip + np.array([np.dot(self.tip_norm_force, e1), np.dot(self.tip_norm_force, e2)])
            for sp in (self._tip_lat, self._tip_lat_rel):           # lateral tip contact (implicit)
                if sp is not None:
                    kt, wt = sp
                    K[-1] += kt; b2[-1] += kt * wt
            if self._tip_cut is not None:                            # cut-direction tip constraint (implicit)
                kc, wc = self._tip_cut
                K[-1] += kc; b2[-1] += kc * wc
            w, th = nd.beam.solve(z, K, b2, f_tip)
            nd.z, nd.w, nd.theta = z, w, th
            Wworld = self._h_Wn.numpy()                              # previous copy done (synced above)
            Wworld[:] = 0.0
            Wworld[:nn] = w[:, :1] * e1 + w[:, 1:2] * e2
            wp.copy(self.Wn, self._h_Wn)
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

        def set_display(self, point_idx, vert_idx, vert_w):
            """Display buffers on the device. point_idx: particles whose positions are shown (in the
            order the caller slices them); vert_idx / vert_w (V, k): IDW neighbours and weights of
            surface vertices. display_data() then returns only these, computed on the device."""
            dev = self.device
            self._dp_idx = wp.array(np.asarray(point_idx, np.int32), dtype=int, device=dev)
            self._dp_out = wp.zeros(len(point_idx), dtype=wp.vec3, device=dev)
            vi = np.asarray(vert_idx, np.int32).reshape(-1, max(1, np.shape(vert_idx)[-1] if np.ndim(vert_idx) == 2 else 1))
            self._dv_k = vi.shape[1]
            self._dv_idx = wp.array(vi, dtype=int, device=dev)
            self._dv_w = wp.array(np.asarray(vert_w, np.float32).reshape(vi.shape), dtype=float, device=dev)
            self._dv_out = wp.zeros(len(vi), dtype=wp.vec3, device=dev)
            if getattr(self, "_x0_d", None) is None:
                self._x0_d = wp.array(self.model.x0, dtype=wp.vec3, device=dev)

        def display_data(self):
            """(point positions RAS mm (n, 3), surface vertex displacements mm (V, 3), float32)."""
            if self._dp_out.shape[0]:
                wp.launch(gather_vec3, dim=self._dp_out.shape[0], inputs=[self.x, self._dp_idx, self._dp_out],
                          device=self.device)
            if self._dv_out.shape[0]:
                wp.launch(idw_disp, dim=self._dv_out.shape[0],
                          inputs=[self.x, self._x0_d, self._dv_idx, self._dv_w, self._dv_k, self._dv_out],
                          device=self.device)
            pts = self._dp_out.numpy() * np.float32(1000.0) + self.model.origin_ras.astype(np.float32)
            return pts, self._dv_out.numpy()

        def anchor_forces_N(self):
            return self.a_force.numpy() if self.na else np.zeros(0)

    return PelvisMPM
