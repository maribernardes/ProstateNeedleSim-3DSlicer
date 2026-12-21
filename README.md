# ProstateNeedleSim (3D Slicer extension)

Physics-based simulation of transperineal prostate needle insertion in 3D Slicer:

- **Deformable pelvic anatomy**, built from a patient segmentation, simulated with the material point method (MPM).
- **A flexible bevel-tip needle** (default 17G, 200 mm) coupled two ways to the tissue.

The tissue mechanics uses kernels from **SlicerTissue** by Steve Pieper (<https://github.com/pieper/SlicerTissue>) as a library, unmodified. Its location is set in the module.

> Status: research prototype. Needle insertion forces are calibrated to one in-vivo dataset (see "Calibration"); most other parameters are literature-based or placeholders. See "Known limitations".

## Requirements

- 3D Slicer with Python ≥ 3.11 (check in the Python console: `import sys; sys.version`).
- A local clone of SlicerTissue: `git clone https://github.com/pieper/SlicerTissue.git`
- Python packages `warp-lang` and `scipy`. The module offers to install them on first build.
- A GPU is optional. NVIDIA Warp runs on CUDA GPUs; otherwise (e.g. macOS) it uses the CPU. See "CPU and GPU".

## Install (development)

1. In Slicer: *Edit → Application Settings → Modules → Additional module paths*. Add `.../ProstateNeedleSim-3DSlicer/ProstateNeedleSim` and restart Slicer.
2. Open the module: *Modules → Simulation → Prostate Needle Sim*.

## Use

The module has two tabs. **1. Setup** holds the configuration: Inputs, Target, Model, then *Build simulation*. **2. Run** holds the running: a summary of what was built, Needle, Simulation, Display and Status. Building switches to the Run tab. The target can still be changed in Setup while running.

1. **Inputs** (Setup)
   - Segmentation: pick your pelvic segmentation.
   - SlicerTissue folder: point to your SlicerTissue clone. It is remembered between sessions.
   - Configuration: the default is `Resources/Configs/default_config.json`.
2. **Target** (Setup). The target is a point in the tissue (a material point): it moves with the tissue.
   - Target type (radio): **RAS coordinates** or **Markup point**. Only the selected input is enabled.
   - *RAS coordinates*: R, A, S (mm) in the undeformed (planning) anatomy. When you select a segmentation, they are pre-filled with the configuration's default target (prostate centroid); *Prostate centroid* refills them.
   - *Markup point*: select or create a point list and place a point (its first point is used).
   - The active target is taken when you press **Build simulation**. There is no separate apply step.
   - While running: drag the green *MPM target* in the views to re-pick the tissue, only while the needle is withdrawn (it snaps back while inserted). The needle entry (yellow *MPM needle entry*) is then re-planned.
   - The readout shows the structure, the planned (undeformed) and current positions, how far the target has moved, the entry and the planned depth.
3. **Model** (Setup)
   - Tissue model: choose from the solver registry.
   - Needle model: flexible or rigid.
   - Grid spacing: auto = the configuration's default for the device (8 mm on CPU, 3 mm on GPU). With fascia and skin, the full model has ~157k particles at 8 mm and ~641k at 5 mm. On a 2-core CPU that is ~50 ms vs ~250 ms per step, i.e. ~9 min vs ~75 min per 95 mm insertion at 50 mm/s. Use an NVIDIA GPU for fine grids.
   - Press **Build simulation**. The current state of the segmentation node is used; it does not need to be saved.
4. **Needle** (Run)
   - Roll (tip orientation α, as defined by Ma et al., IEEE EMBC 2025): the direction the bevel **face** looks. 0° = face at 12 o'clock (anterior), clockwise as seen by the operator (90° = 3 o'clock = patient left). The sharp point is opposite, at α + 180°. Default 180° (face posterior, point anterior).
   - Insertion speed.
   - **Insert to planned depth**, **Go to depth**, **Withdraw**. The planned depth is fixed when you press Insert (depth to the target at that moment); the needle does not follow the target as the tissue moves, so the tip-to-target error measures the targeting error.
5. **Display** (Run)
   - 3D view: particles in segment colours.
   - Slice views: the segment outlines deforming with the tissue.
   - Options: show the surfaces in 3D, colour by displacement, plot the needle forces, list the punctures.
6. **Status** (Run) shows depth, the tip state (press / cut and in which structure), forces, tip deflection, tip-to-target error and target motion.

Console access while built: `slicer.prostateNeedleSim` (e.g. `.insert()`, `.set_roll(90)`, `.set_speed(10)`, `.withdraw()`, `.reset()`).

## Repository layout

```
ProstateNeedleSim-3DSlicer/
  CMakeLists.txt                      extension
  ProstateNeedleSim/                  scripted module
    ProstateNeedleSim.py              module GUI, logic, Slicer test
    ProstateNeedleSimLib/             simulation core (no Slicer dependency except scene.py)
      config.py                       device (auto CPU/CUDA), grid spacing, per-grid parameter profiles
      seg_io.py                       .seg.nrrd reader (numpy)
      anatomy.py                      PelvisModel: particles, materials, bone surface, anchors
      needle.py                       Needle (flexible beam through a template, bevel), NEEDLE_MODELS
      tracking.py                     SurfaceWarper (deforming surfaces), TissuePoint (tissue-fixed target)
      slicertissue.py                 bridge to SlicerTissue (path setting)
      solvers/__init__.py             solver registry (SOLVERS, create_solver)
      solvers/mpm_explicit.py         current solver: explicit MLS-MPM + needle coupling
      scene.py                        Slicer scene controller (display, run loop, needle commands)
    Resources/Configs/default_config.json   anatomy, materials, attachments, needle, entry, default target
    Testing/Python/test_headless.py   headless checks (beam, rest stability, insertion)
  scripts/run_insertion.py            headless insertion run -> force log CSV
```

## CPU and GPU

The same code and configuration run on both kinds of machine; nothing needs editing.

| | CPU (e.g. macOS) | NVIDIA GPU |
|---|---|---|
| Device (auto) | `cpu` | `cuda:0` |
| Default grid | 8 mm: prototyping | 3 mm: refined model |
| 8 mm insertion, 111 mm | ~11 min (2-core CPU) | ~11 s (RTX 4090) |

- The device is chosen automatically: a CUDA GPU if Warp finds one, otherwise the CPU. Override it with `--device cpu|cuda:0` in the scripts or the `PNS_DEVICE` environment variable (also read inside Slicer).
- The grid spacing defaults to `resolution.default_dx_mm` in the configuration, per device. Override it with the *Grid spacing* box, `--dx`, or `PNS_DX_MM`.
- Needle puncture and contact forces act over about one particle spacing, so they depend on the grid. The configuration keeps a parameter **profile per grid spacing** (`resolution.profiles`). Its `overrides` are merged over the base values when the model is built. The base values are the 8 mm calibration. The 3 mm profile is not marked calibrated yet: on an off-centre path the skin punctures later than on the 8 mm grid (see "Calibration"). A grid with no profile, or an uncalibrated one, gives a warning at build.

## Adding a model

- **Tissue solver:** add a module in `solvers/` exposing the interface documented in `solvers/__init__.py`, and register it in `SOLVERS`. It then appears in the *Tissue model* list.
- **Needle variant:** add an entry to `NEEDLE_MODELS` in `needle.py` (config overrides); it appears in the *Needle model* list.
- **Anatomy and materials:** edit or copy the configuration JSON. Segments are matched by name substrings; attachments come from anatomy, not proximity.

## Headless use

```
python ProstateNeedleSim/Testing/Python/test_headless.py --seg <seg.nrrd> --slicertissue <SlicerTissue> [--device cpu] [--dx 8]
python scripts/run_insertion.py --seg <seg.nrrd> --slicertissue <SlicerTissue> --roll 90 --speed 20 --out run.csv
```

## Model summary

- **Tissue:** explicit MLS-MPM with a neo-Hookean material per structure, including fascia (a filler for everything inside the body) and skin. The bladder is a wall around a weakly compressible urine core. Bone is a rigid, frictionless, impenetrable surface (signed distance field). Anchors (springs) are placed only where the configuration lists an anatomical attachment. Tissue cut by the image field of view is pinned.
- **Needle:** Euler–Bernoulli beam (cubic Hermite elements) clamped at the template, solved quasi-statically each step. Lateral tissue springs capture the tissue along the shaft and keep the track cut by the tip. Axial stick-slip friction: each captured particle is tied to the needle by an axial spring, capped at the Coulomb limit `friction_N_per_mm`; beyond it the tissue slides along the shaft. The tip cycles press → puncture → cut per structure (penalty contact; puncture threshold and cutting force per material), with a bevel lateral force along the roll direction.

## Calibration

The default configuration (`Resources/Configs/default_config.json`) was calibrated on the 8 mm grid (its base values; see "CPU and GPU" for per-grid profiles), with the default target (prostate centroid), roll 0° and 50 mm/s.

| Quantity | Model | Reference |
|---|---|---|
| Max axial force before the prostate | 14.1 N | 13.75 ± 3.40 N (Podder et al. 2006, 17G, in vivo) |
| Max axial force inside the prostate | 10.4 N | 9.20 ± 3.70 N (Podder et al. 2006) |
| Shaft friction | uniform per mm of inserted shaft, 0.10 N/mm | linear in insertion depth (Kataoka et al. 2002, canine prostate) |
| Prostate E | 60 kPa | normal prostate 55–70 kPa (Krouskop et al. 1998) |
| Fascia (filler) E | 20 kPa | fat 18–24 kPa (breast fat; Krouskop et al. 1998), used as a proxy |
| Bevel deflection | toward the sharp point | net transverse load on the bevel face (Misra et al. 2010, Fig. 1) |

The skin puncture threshold (14 N) sets the first peak. Shaft friction sets the rise inside the perineum and prostate. Other per-structure puncture thresholds (muscle 3 N, membrane 4 N, prostate capsule 3 N) and cutting forces are **not individually calibrated**: Podder et al. report only the two maxima. The tip contact region (`tip_region_scale_mm`) and the shaft capture radius (`capture_radius_mm`) are fixed at 4 mm, the particle spacing of the 8 mm calibration. When they followed the particle spacing, the tissue's resistance to the tip scaled with it: on a 3 mm grid the skin indented 82 mm before puncture and the forces overshot (24 N before, 16 N in the prostate). With fixed sizes the 3 mm grid gives 14.0 N and 13.0 N (skin punctured at 32 mm). Re-check the forces when changing dx.

The shaft couples only to tissue along the track the tip has cut: new tissue is captured only up to the deepest point the tip reached while not pressing. Before this, tissue tented ahead of the tip was captured on fine grids and dragged forward by friction, so the tip could not puncture and the bevel bent the needle up to 10 mm. With the change the 8 mm results are 13.9 N before and 11.7 N in the prostate (previously 14.1 and 10.4 N).

References:
- Podder TK, Sherman J, Fuller D, Messing EM, Rubens DJ, Strang JG, Brasacchio RA, Yu Y. "In-vivo measurement of surgical needle intervention parameters: a pilot study." Proc. 28th IEEE EMBS Annual International Conference, 2006, pp. 3652–3655.
- Kataoka H, Washio T, Chinzei K, Mizuhara K, Simone C, Okamura AM. "Measurement of the tip and friction force acting on a needle during penetration." MICCAI 2002, LNCS 2488, pp. 216–223.
- Krouskop TA, Wheeler TM, Kallel F, Garra BS, Hall T. "Elastic moduli of breast and prostate tissues under compression." Ultrasonic Imaging 20:260–274, 1998.
- Misra S, Reed KB, Schafer BW, Ramesh KT, Okamura AM. "Mechanics of flexible needles robotically steered through soft tissue." International Journal of Robotics Research 29(13):1640–1660, 2010.
- Taschereau R, Pouliot J, Roy J, Tremblay D. "Seed misplacement and stabilizing needles in transperineal permanent prostate implants." Radiotherapy and Oncology 55:59–63, 2000.
- Lagerburg V, Moerland MA, Lagendijk JJW, Battermann JJ. "Measurement of prostate rotation during insertion of needles for brachytherapy." Radiotherapy and Oncology 77:318–323, 2005.

## Known limitations

- **Prostate displacement is not calibrated.** For a central insertion the prostate centroid moves about 1.5 mm, mostly superiorly; local tissue moves about 3 mm. Only indirect data are available: mean axial seed misplacement of about 4.5–4.7 mm, which the authors attribute to friction (Taschereau et al. 2000), and up to 13.8° coronal rotation, which depends on how far the insertion point is from the prostate centre (Lagerburg et al. 2005). Touching structures share one MPM grid velocity, so the prostate cannot slide against the rectum, bladder or levator. This probably restrains its motion and is the next model change.
- Skin indents about 25 mm before puncture with these values, and the fascia stiffness controls this. No reference value has been found.
- Tissues are elastic: no viscoelastic relaxation (Kataoka et al. 2002 show force decay when the needle stops) and no velocity dependence.
- Fascia and skin properties are proxies: fascia uses breast fat, and skin uses a thickness-scaled placeholder.
- At coarse grids, structures thinner than about half the grid spacing (membranes, ligaments) are not resolved mechanically, and the needle tip contact acts over about one grid cell.

## Open issues

- **[CALIBRATION-TODO] Prostate displacement.** Needle forces are calibrated (see "Calibration"), but prostate displacement is not: the model gives about 1.5 mm centroid motion for a central insertion. To fix:
  1. Add sliding contact between the prostate and the rectum, bladder and levator.
  2. Find direct in-vivo displacement data (TRUS/MRI prostate translation during insertion).
  3. Check off-centre insertions against the rotation regression of Lagerburg et al. 2005.

## Acknowledgements and licence

- Tissue kernels: SlicerTissue, Steve Pieper (<https://github.com/pieper/SlicerTissue>). Its README states that use of the code requires his permission, while its NewtonTissue package declares Apache-2.0. Please check with the author before distributing.
- Licence of this repository: *to be decided*.
