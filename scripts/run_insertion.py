"""Run a needle insertion headless (no Slicer) and save the force log as CSV.

    python scripts/run_insertion.py --seg "<segmentation.seg.nrrd>" --slicertissue "<SlicerTissue folder>"
        [--config <json>] [--dx 5] [--device auto|cpu|cuda:0] [--solver mpm_explicit] [--needle-model flexible]
        [--target R A S] [--entry R A S] [--guide-gap 2] [--roll 0] [--speed 50] [--depth <mm>] [--out insertion.csv]

Defaults come from the configuration: target = prostate centroid, roll 0 (bevel face
anterior, sharp point posterior; see README),
50 mm/s, needle guide entry.guide_gap_mm before the skin on the I-S line through the target
(--entry: on the line from that skin point to the target). Device auto = CUDA GPU if
available, else CPU; dx = the config default for that device (8 mm CPU, 3 mm GPU).
"""
import argparse, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ProstateNeedleSim"))
import ProstateNeedleSimLib as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", required=True)
    ap.add_argument("--slicertissue", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "ProstateNeedleSim", "Resources", "Configs", "default_config.json"))
    ap.add_argument("--dx", type=float, default=None, help="grid spacing mm (default: per device, from the config)")
    ap.add_argument("--solver", default="mpm_explicit", choices=list(P.SOLVERS))
    ap.add_argument("--needle-model", default="flexible", choices=list(P.NEEDLE_MODELS))
    ap.add_argument("--target", type=float, nargs=3)
    ap.add_argument("--roll", type=float)
    ap.add_argument("--guide-gap", type=float, help="guide to skin distance along the needle, mm (0 = touching; default: config)")
    ap.add_argument("--entry", type=float, nargs=3, help="skin entry point R A S: the needle goes from it to the target")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--depth", type=float, help="insertion depth beyond the entry (default: to the target)")
    ap.add_argument("--device", default="auto", help="auto (default), cpu or cuda:0")
    ap.add_argument("--out", default="insertion.csv")
    a = ap.parse_args()

    import warp as wp
    wp.config.quiet = True
    wp.init()
    cfg, device, dx, _ = P.load_config(a.config, dx_mm=a.dx, device=a.device)
    model = P.PelvisModel(a.seg, cfg, dx_mm=dx)
    sim = P.create_solver(a.solver, model, a.slicertissue, device=device)
    ncfg = P.needle_config(model.cfg["needle"], a.needle_model, bevel_angle_deg=a.roll, insertion_speed_mm_s=a.speed)
    if a.target:
        target = np.array(a.target)
    else:
        dt = ncfg.get("default_target", {"segment": "prostate", "offset_mm": [0, 0, 0]})
        target = model.ras0[model._label_particles(dt["segment"])].mean(0) + np.asarray(dt.get("offset_mm", [0, 0, 0]))
    entry, d, gap = P.plan_guide(model, ncfg, target, a.entry, a.guide_gap, log=print)
    depth = a.depth if a.depth is not None else float(np.dot(target - entry, d))
    needle = P.Needle(ncfg, entry, d)
    sim.set_needle(needle)
    needle.tip_cmd = entry + depth * d
    tracker = P.TissuePoint(model); tracker.attach(target, model.ras0)
    print(f"target {target.round(1)}, guide {entry.round(1)} ({gap:.1f} mm before the skin), direction {d.round(3)}, depth {depth:.1f} mm, roll {needle.bevel_deg:.0f}, "
          f"speed {needle.vmax * 1000:.0f} mm/s")
    t = time.time()
    while needle.depth < depth - 0.05:
        sim.step(20)
    x = sim.positions_ras()
    tgt = tracker.position(x)
    err = needle.tip - tgt
    log = np.array(needle.log)
    cols = "time_s,depth_mm,total_N,tip_N,friction_N,tip_deflection_mm"
    np.savetxt(a.out, log, delimiter=",", header=cols, comments="")
    print(f"done in {time.time() - t:.0f} s; tip deflection {needle.tip_deflection_mm():.2f} mm; "
          f"tip-to-target {np.linalg.norm(err):.2f} mm; target moved {np.linalg.norm(tgt - target):.2f} mm")
    for tt, dd, n, f in sim.punctured():
        print(f"  puncture {n:35s} at {dd:6.1f} mm, {f:.2f} N")
    print(f"force log -> {a.out}")


if __name__ == "__main__":
    main()
