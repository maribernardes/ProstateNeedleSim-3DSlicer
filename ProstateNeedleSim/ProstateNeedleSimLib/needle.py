"""Needle models: flexible beam needle guided by a template, bevel tip, per-tissue parameters."""
from __future__ import annotations
import numpy as np

# ----------------------------------------------------------------------------
# Needle (host side): flexible needle through a template
# ----------------------------------------------------------------------------
class NeedleBeam:
    """Euler-Bernoulli beam (cubic Hermite elements) clamped at the template (z=0) and free
    at the tip (z=depth). Lateral deflection in two directions; small-deflection theory.

    solve(k, b, f_tip) solves (K_beam + diag(k)) w = b + f  with  w (n_nodes, 2) lateral
    deflections, k (n_nodes,) tissue spring stiffness per node, b (n_nodes, 2) spring
    targets times stiffness, f_tip (2,) lateral force at the tip node.
    """

    def __init__(self, EI, ds, play_m=0.0, tilt_rad=0.0):
        self.EI, self.ds = float(EI), float(ds)
        # guide play: at the guide (node 0) the needle may shift laterally by up to play_m and tilt by up to
        # tilt_rad (clearance of the needle in the guide hole); inside the clearance it is free (a negligible
        # spring keeps the system solvable), at the limit a stiff wall. Round clearance, both axes together:
        # a circle for the offset, a cone for the tilt. 0 / 0 = rigid clamp (w = theta = 0).
        self.play, self.tilt = float(play_m), float(tilt_rad)
        self.k_free_w, self.k_free_t = 1.0, 1e-5            # N/m, N m/rad: free inside the clearance

    def nodes(self, depth):
        if depth <= 1e-9:
            return np.zeros(1)
        n = int(np.ceil(depth / self.ds - 1e-9))
        z = np.minimum(np.arange(n + 1) * self.ds, depth)
        if n >= 2 and z[-1] - z[-2] < 0.5 * self.ds:
            # merge a short last element into the previous one: an element much shorter than ds makes
            # the stiffness matrix ill-conditioned (EI / l^3) and the solve jumps when a node is added
            z = np.delete(z, -2)
        return z

    def solve(self, z, k, b, f_tip):
        """z: node axial coords (m), k: (n,) N/m, b: (n,2) N, f_tip: (2,) N -> w (n,2) m, theta (n,2)."""
        n = len(z)
        if n < 2:
            return np.zeros((n, 2)), np.zeros((n, 2))
        ndof = 2 * n
        K = np.zeros((ndof, ndof))
        EI = self.EI
        for e in range(n - 1):
            l = z[e + 1] - z[e]
            if l <= 1e-12:
                continue
            ke = EI / l ** 3 * np.array([[12, 6 * l, -12, 6 * l],
                                          [6 * l, 4 * l * l, -6 * l, 2 * l * l],
                                          [-12, -6 * l, 12, -6 * l],
                                          [6 * l, 2 * l * l, -6 * l, 4 * l * l]])
            idx = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3]
            K[np.ix_(idx, idx)] += ke
        K[0::2, 0::2] += np.diag(k)                       # tissue springs on w dofs
        F = np.zeros((ndof, 2))
        F[0::2] += b
        F[2 * (n - 1)] += f_tip
        sol = np.zeros((ndof, 2))
        if self.play <= 0.0 and self.tilt <= 0.0:
            free = np.arange(2, ndof)                      # rigid clamp at node 0: w = theta = 0
            sol[free] = np.linalg.solve(K[np.ix_(free, free)], F[free])
            return sol[0::2], sol[1::2]
        return self._solve_play(K, F, n)

    def _solve_play(self, K, F, n):
        """Round clearance at the guide: offset w0 (2,) with |w0| <= play (a circle) and tilt theta0 (2,) with
        |theta0| <= tilt (a cone). Exact: the beam is condensed onto the guide dofs (Schur complement S, 2 x 2,
        the same for both lateral axes because K is), then the convex problem
            min 1/2 q^T S q - g^T q,  q = (w0, theta0) per axis,  |w0| <= play, |theta0| <= tilt
        is solved by block coordinate descent: for a fixed tilt the best offset is the free optimum projected
        on the circle (S isotropic in the two axes), and vice versa; converges to the exact minimiser."""
        nd = 2 * n
        r = np.arange(2, nd)
        Krr = K[np.ix_(r, r)]
        rhs = np.column_stack([K[r, 0], K[r, 1], F[r, 0], F[r, 1]])
        sol = np.linalg.solve(Krr, rhs)
        Y, Z = sol[:, :2], sol[:, 2:]                     # response to unit guide dofs; to the loads
        S = K[:2, :2] - K[:2, r] @ Y                      # 2 x 2: [[s_ww, s_wt], [s_wt, s_tt]]
        S = S + np.diag([self.k_free_w, self.k_free_t])
        G = F[:2, :] - K[:2, r] @ Z                       # rows (w, theta), columns (axis 0, axis 1)
        sww, swt, stt = S[0, 0], S[0, 1], S[1, 1]
        gw, gt = G[0], G[1]

        def proj(v, lim):
            if lim <= 0.0:
                return np.zeros(2)
            rr = np.linalg.norm(v)
            return v if rr <= lim else v * (lim / rr)

        qw = getattr(self, "_qw", np.zeros(2)); qt = getattr(self, "_qt", np.zeros(2))   # warm start
        qw, qt = proj(qw, self.play), proj(qt, self.tilt)
        for _ in range(2000):
            qw_new = proj((gw - swt * qt) / sww, self.play)
            qt_new = proj((gt - swt * qw_new) / stt, self.tilt)
            done = (np.linalg.norm(qw_new - qw) <= 1e-12 + 1e-9 * self.play and
                    np.linalg.norm(qt_new - qt) <= 1e-12 + 1e-9 * self.tilt)
            qw, qt = qw_new, qt_new
            if done:
                break
        self._qw, self._qt = qw, qt
        x = np.zeros((nd, 2))
        x[0], x[1] = qw, qt
        x[r] = Z - Y @ np.vstack([qw, qt])
        return x[0::2], x[1::2]


class Needle:
    """Flexible needle guided by a template.

    Reference axis: line through the template point T along unit direction d. The needle
    slides along it; `depth` = distance of the (undeflected) tip beyond the template.
    Behind the template the needle is straight; beyond it, it bends (NeedleBeam), clamped
    at the template. Steering: tip_cmd (RAS mm) sets the insertion depth along the axis,
    template_cmd / dir_cmd move or turn the template (rate-limited).
    Roll (bevel_deg) = tip orientation alpha as defined by Ma et al. (IEEE EMBC 2025, Figs 2-3):
    the direction the bevel FACE looks, about the needle axis, as seen by the operator looking
    along the needle toward the tip (from the perineum for an I->S needle, i.e. an axial view
    with R on the left and A up): 0 = 12 o'clock (face anterior), increasing clockwise, so
    90 = 3 o'clock (face toward patient left). The sharp point is opposite the face, at
    alpha + 180 (alpha 0 -> point posterior, 180 -> point anterior).
    Bevel force: lateral tip force = bevel_ratio x axial tip force, toward the sharp point
    ("toward_point", i.e. away from the bevel face) or the opposite ("toward_face"),
    set by cfg["bevel_deflection"].
    """

    def __init__(self, cfg, template_ras, direction):
        self.cfg = cfg
        self.L = float(cfg.get("length_mm", 200.0))
        od = float(cfg.get("outer_diameter_mm", 1.473)); idm = float(cfg.get("inner_diameter_mm", 1.067))
        self.radius = 0.5 * od
        E = float(cfg.get("young_modulus_Pa", 193e9))
        I = np.pi / 64.0 * ((od * 1e-3) ** 4 - (idm * 1e-3) ** 4)
        self.EI = E * I
        self.ds_mm = float(cfg.get("element_mm", 2.5))
        self.beam = NeedleBeam(self.EI, self.ds_mm / 1000.0,
                               play_m=float(cfg.get("guide_play_mm", 0.0)) / 1000.0,
                               tilt_rad=np.radians(float(cfg.get("guide_tilt_deg", 0.0))))
        self.vmax = float(cfg.get("insertion_speed_mm_s", cfg.get("max_speed_mm_s", 50.0))) / 1000.0   # m/s
        self.wmax = np.radians(float(cfg.get("max_turn_deg_s", 30.0)))
        self.bevel_ratio = float(cfg.get("bevel_lateral_ratio", 0.2))
        self.bevel_deg = float(cfg.get("bevel_angle_deg", 0.0))
        d = np.asarray(direction, float); d /= np.linalg.norm(d)
        self.T = np.asarray(template_ras, float).copy()
        self.dir = d
        self.depth = 0.0                                    # mm beyond the template
        self.tip_cmd = self.T.copy(); self.dir_cmd = d.copy(); self.template_cmd = self.T.copy()
        self.z = np.zeros(1); self.w = np.zeros((1, 2)); self.theta = np.zeros((1, 2))   # beam state (m, rad)
        self.log = []          # rows: time, depth mm, total axial N, tip N, friction N, tip deflection mm
        self.depth_rate = 0.0  # m/s

    # --- frames ---
    def basis(self):
        """Two unit vectors perpendicular to dir: e1 toward anterior (A) where possible."""
        d = self.dir
        ref = np.array([0.0, 1.0, 0.0])
        if abs(np.dot(ref, d)) > 0.9:
            ref = np.array([1.0, 0.0, 0.0])
        e1 = ref - np.dot(ref, d) * d; e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        return e1, e2

    def point_dir(self):
        """Unit vector (RAS) from the needle axis toward the bevel's sharp point."""
        e1, e2 = self.basis()
        a = np.radians(self.bevel_deg + 180.0)          # point is opposite the face (alpha)
        return np.cos(a) * e1 + np.sin(a) * e2

    def bevel_dir(self):
        """Direction of the lateral bevel force on the needle: world vector and (e1, e2) components."""
        a = np.radians(self.bevel_deg + 180.0)          # sharp point direction
        sgn = -1.0 if self.cfg.get("bevel_deflection", "toward_point") == "toward_face" else 1.0
        e1, e2 = self.basis()
        c = sgn * np.array([np.cos(a), np.sin(a)])
        return c[0] * e1 + c[1] * e2, c

    @property
    def hub(self):
        return self.T + (self.depth - self.L) * self.dir

    def ref_tip(self):
        return self.T + self.depth * self.dir

    def deflection_world(self):
        """(n,3) lateral deflection of the beam nodes in RAS mm."""
        e1, e2 = self.basis()
        return (self.w[:, :1] * e1 + self.w[:, 1:2] * e2) * 1000.0

    @property
    def tip(self):
        return self.ref_tip() + (self.deflection_world()[-1] if len(self.w) > 1 else 0.0)

    def tip_dir(self):
        if len(self.theta) < 2:
            return self.dir
        e1, e2 = self.basis()
        t = self.dir + self.theta[-1, 0] * e1 + self.theta[-1, 1] * e2
        return t / np.linalg.norm(t)

    def centerline(self):
        """Polyline hub -> template -> deflected nodes -> tip (RAS mm)."""
        pts = [self.hub, self.T]
        if len(self.z) > 1:
            dw = self.deflection_world()
            for j in range(1, len(self.z)):
                pts.append(self.T + self.z[j] * 1000.0 * self.dir + dw[j])
        return np.array(pts)

    def depth_mm(self):
        return float(self.depth)

    def tip_deflection_mm(self):
        return float(np.linalg.norm(self.w[-1]) * 1000.0) if len(self.w) > 1 else 0.0

    # --- motion ---
    def advance(self, dt):
        """One time step toward the commands. Returns the axial needle speed (m/s)."""
        # template position and direction
        dT = self.template_cmd - self.T
        n = np.linalg.norm(dT)
        if n > 1e-9:
            self.T = self.T + dT / n * min(n, self.vmax * dt * 1000.0)
        dc = self.dir_cmd / np.linalg.norm(self.dir_cmd)
        ang = np.arccos(np.clip(np.dot(self.dir, dc), -1.0, 1.0))
        if ang > 1e-9:
            t = min(1.0, self.wmax * dt / ang)
            dd = (1 - t) * self.dir + t * dc
            self.dir = dd / np.linalg.norm(dd)
        # insertion depth toward the command (projected on the axis)
        target = max(0.0, float(np.dot(self.tip_cmd - self.T, self.dir)))
        delta = target - self.depth
        step = np.clip(delta, -self.vmax * dt * 1000.0, self.vmax * dt * 1000.0)
        self.depth += step
        self.depth_rate = step / 1000.0 / dt
        return self.depth_rate


def needle_label_params(model, ncfg):
    """Per-label: puncture threshold (N), max axial friction per particle (N), lateral spring
    stiffness per particle (N/m) = factor x E_tissue x h / particles-per-slice."""
    h = model.h_mm
    rc = ncfg.get("capture_radius_mm") or h
    per_slice = max(1.0, np.pi * rc ** 2 / h ** 2)
    pf, fr = ncfg.get("puncture_force_N", {}), ncfg.get("friction_N_per_mm", {})
    kf = float(ncfg.get("lateral_stiffness_factor", 1.0))
    nl = len(model.labels)
    th = np.zeros(nl, np.float32); fm = np.zeros(nl, np.float32); kl = np.zeros(nl, np.float32)
    mats = model.cfg["materials"]
    for i, L in enumerate(model.labels):
        mat = L["material"]
        th[i] = float(pf.get(mat, pf.get("default", 0.5)))
        fm[i] = float(fr.get(mat, fr.get("default", 0.01))) * h / per_slice
        md = mats[mat]
        E = float(md.get("E", 0.0)) if md["model"] != "fluid" else 0.0
        kl[i] = kf * E * (h / 1000.0) / per_slice
    return th, fm, kl, float(rc)


# Needle model registry: key -> (label, config overrides applied on top of cfg["needle"])
NEEDLE_MODELS = {
    "flexible": dict(label="Flexible beam (from config)", overrides={}),
    "rigid": dict(label="Rigid (no bending)", overrides={"young_modulus_Pa": 1e18}),
}


def needle_config(base_cfg, model_key="flexible", **overrides):
    """Needle config = base config + needle-model overrides + explicit overrides (None ignored)."""
    cfg = dict(base_cfg)
    cfg.update(NEEDLE_MODELS[model_key]["overrides"])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def plan_guide(model, ncfg, target_ras, entry_point_ras=None, guide_gap_mm=None, log=None):
    """Needle guide (template: where the beam is clamped) and direction for a target.

    Direction: from the skin entry point to the target if entry_point_ras is given, else
    ncfg["entry"]["direction"] (default I->S). Guide: guide_gap_mm before the outer skin surface
    on the line through the target (0 = touching the perineum; None = the config's
    entry.guide_gap_mm, or the older entry.gap_mm). If the line misses the skin, the guide is just
    below the first modelled tissue. Returns (guide_ras, unit direction, gap_mm used)."""
    ecfg = ncfg.get("entry", {})
    t = np.asarray(target_ras, float)
    d = np.asarray(ecfg.get("direction", [0, 0, 1]), float); d /= np.linalg.norm(d)
    if entry_point_ras is not None:
        v = t - np.asarray(entry_point_ras, float)
        if np.linalg.norm(v) >= 1.0:
            d = v / np.linalg.norm(v)
        elif log:
            log("Entry point coincides with the target: using the default direction")
    g = guide_gap_mm if guide_gap_mm is not None else ecfg.get("guide_gap_mm", ecfg.get("gap_mm", 5.0))
    g = max(0.0, float(g))
    e = model.find_skin_entry(t, d, skin=ecfg.get("skin_segment", "skin"), gap_mm=g)
    if e is None:
        if log:
            log("No skin on the needle line: starting just below the first modelled tissue")
        e = model.find_needle_entry(t, d)
    return e, d, g
