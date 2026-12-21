"""Headless checks of the ProstateNeedleSim core (no Slicer needed).

    python test_headless.py --seg "<segmentation.seg.nrrd>" --slicertissue "<SlicerTissue folder>"
                            [--config <config.json>] [--dx 5] [--solver mpm_explicit] [--device cuda:0] [--quick]

Defaults: device auto (CUDA GPU if available, else CPU); dx = the config default for that device
(8 mm CPU, 3 mm GPU). Use --dx 8 for a quick check on a GPU machine.

Checks
  1. needle beam vs. cantilever formula F L^3 / (3 E I)
  2. model build + rest stability (nothing moves without load)
  3. needle insertion into the prostate from just below the first modelled tissue:
     prostate puncture, no NaN, forces and deflection reported
"""
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, MODULE_DIR)
import ProstateNeedleSimLib as P

DEFAULT_CONFIG = os.path.join(MODULE_DIR, "Resources", "Configs", "default_config.json")


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--slicertissue", required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--dx", type=float, default=None, help="grid spacing mm (default: per device, from the config)")
    ap.add_argument("--solver", default="mpm_explicit")
    ap.add_argument("--device", default="auto", help="auto (default), cpu or cuda:0")
    ap.add_argument("--quick", action="store_true", help="skip the insertion test")
    a = ap.parse_args()
    results = []

    # 1. beam
    nd = P.Needle({}, [0, 0, 0], [0, 0, 1])
    z = nd.beam.nodes(0.100)
    w, th = nd.beam.solve(z, np.zeros(len(z)), np.zeros((len(z), 2)), np.array([0.3, 0.0]))
    ref = 0.3 * 0.1 ** 3 / (3 * nd.EI)
    results.append(check("beam cantilever", abs(w[-1, 0] - ref) < 1e-3 * ref,
                         f"tip {w[-1, 0] * 1e3:.3f} mm vs analytic {ref * 1e3:.3f} mm (EI = {nd.EI:.4f} N m^2)"))

    # 2. build + rest
    import warp as wp
    wp.config.quiet = True
    wp.init()
    t = time.time()
    cfg, device, dx, warn = P.load_config(a.config, dx_mm=a.dx, device=a.device)
    if warn:
        print(f"       WARNING: {warn}")
    model = P.PelvisModel(a.seg, cfg, dx_mm=dx, log=lambda *x: None)
    sim = P.create_solver(a.solver, model, a.slicertissue, device=device)
    print(f"       built in {time.time() - t:.1f} s: {model.n} particles, grid {model.n_grid}^3, dt {sim.dt * 1e6:.0f} us, dx {dx:g} mm, device {device}")
    sim.step(300)
    u = np.linalg.norm(sim.displacement_mm(), axis=1)
    results.append(check("rest stability", u.max() < 0.01 and not np.isnan(u).any(),
                         f"max displacement after 300 steps {u.max():.5f} mm"))

    # 3. insertion
    if not a.quick:
        sim.reset_state()
        Pp = model.ras0[model._label_particles("prostate")]
        target = Pp.mean(0) + [-10.0, 0.0, 0.0]
        d = np.array([0.0, 0.0, 1.0])
        entry = model.find_needle_entry(target, d)
        needle = P.Needle(model.cfg["needle"], entry, d)
        sim.set_needle(needle)
        needle.tip_cmd = target.copy()
        depth = float(np.dot(target - entry, d))
        t = time.time()
        while needle.depth < depth - 0.05:
            sim.step(20)
        x = sim.positions_ras()
        names = [e[2] for e in sim.punctured()]
        results.append(check("needle insertion", "prostate" in names and not np.isnan(x).any(),
                             f"{depth:.1f} mm in {time.time() - t:.0f} s; punctures {names}; "
                             f"tip deflection {needle.tip_deflection_mm():.2f} mm"))

    print("ALL PASS" if all(results) else "SOME CHECKS FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
