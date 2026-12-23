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
   - While running: drag the green *MPM target* in the views to re-pick the tissue, only while the needle is withdrawn (it snaps back while inserted). The needle guide (yellow *MPM needle entry*) is then re-planned.
   - The readout shows the structure, the planned (undeformed) and current positions, how far the target has moved, the entry and the planned depth.
3. **Needle path** (Setup). The needle guide (template) holds the needle; the needle bends freely beyond it.
   - Path: **Straight** (the configuration's direction, I–S, through the target) or **Through skin entry point** (place a point on the perineum; the needle goes from it to the target, so the entry angle follows).
   - Guide to skin: distance from the guide to the skin along the needle; 0 = guide touching the perineum. The lowest setting shows and uses the configuration's value with its source, e.g. "5 mm (default_config.json: needle.entry.guide_gap_mm)" (5 mm is an estimate, not measured).
   - Console, while the needle is withdrawn: `slicer.prostateNeedleSim.set_guide_gap(mm)`, `.set_entry_point([R, A, S])` or `.set_entry_point(None)`.
4. **Model** (Setup)
   - Tissue model: choose from the solver registry.
   - Needle model: flexible or rigid.
   - Grid spacing: auto = the configuration's default for the device (8 mm on CPU, 3 mm on GPU). With fascia and skin, the full model has ~157k particles at 8 mm and ~641k at 5 mm. On a 2-core CPU that is ~50 ms vs ~250 ms per step, i.e. ~9 min vs ~75 min per 95 mm insertion at 50 mm/s. Use an NVIDIA GPU for fine grids.
   - Press **Build simulation**. The current state of the segmentation node is used; it does not need to be saved.
5. **Needle** (Run)
   - Roll (tip orientation α, as defined by Ma et al., IEEE EMBC 2025): the direction the bevel **face** looks. 0° = face at 12 o'clock (anterior), clockwise as seen by the operator (90° = 3 o'clock = patient left). The sharp point is opposite, at α + 180°. Default 0° (face anterior, point posterior).
   - Insertion speed.
   - **Insert to planned depth**, **Go to depth**, **Withdraw**. The planned depth is fixed when you press Insert (depth to the target at that moment); the needle does not follow the target as the tissue moves, so the tip-to-target error measures the targeting error.
6. **Display** (Run)
   - 3D view: particles in segment colours, the deforming segment surfaces, or both (default from `display.view_3d`; the menu shows the mode in use and where it came from). Surfaces only is the lightest.
   - Slice views: the segment outlines deforming with the tissue.
   - Options: hide the tissue behind the needle tip in 3D (a plane through the tip, perpendicular to the needle), colour by displacement, plot the needle forces, list the punctures.
   - The skin is a closed shell around the field of view, so it is drawn transparent in 3D (`display.opacity_3d`).
   - Speed: the solver runs about `display.tick_budget_ms` between updates, the screen refreshes at most every `display.refresh_ms`, with `display.idle_ms` of pause after each update so Slicer stays responsive. Particle positions and surface displacements for display are computed on the GPU and only what is drawn is copied; at most `display.max_particles_3d` particles are drawn.
7. **Status** (Run) shows depth, the tip state (press / cut and in which structure), forces, tip deflection, tip-to-target error and target motion.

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
  docs/                               schematic figures used in this README
```

## CPU and GPU

The same code and configuration run on both kinds of machine; nothing needs editing.

| | CPU (e.g. macOS) | NVIDIA GPU |
|---|---|---|
| Device (auto) | `cpu` | `cuda:0` |
| Default grid | 8 mm: prototyping | 3 mm: refined model |
| 8 mm insertion, ~95 mm | ~20 min (2-core CPU, estimate) | ~20 s (RTX 4090) |
| 3 mm insertion, ~95 mm | not practical | ~4.6 min (RTX 4090) |

- The device is chosen automatically: a CUDA GPU if Warp finds one, otherwise the CPU. Override it with `--device cpu|cuda:0` in the scripts or the `PNS_DEVICE` environment variable (also read inside Slicer).
- The grid spacing defaults to `resolution.default_dx_mm` in the configuration, per device. Override it with the *Grid spacing* box, `--dx`, or `PNS_DX_MM`.
- Needle puncture and contact forces act over about one particle spacing, so they depend on the grid. The configuration keeps a parameter **profile per grid spacing** (`resolution.profiles`). Its `overrides` are merged over the base values when the model is built. The base values are the 8 mm calibration; the 3 mm profile overrides the sliding friction (see "Calibration"). A grid with no profile, or an uncalibrated one, gives a warning at build.

## Adding a model

- **Tissue solver:** add a module in `solvers/` exposing the interface documented in `solvers/__init__.py`, and register it in `SOLVERS`. It then appears in the *Tissue model* list.
- **Needle variant:** add an entry to `NEEDLE_MODELS` in `needle.py` (config overrides); it appears in the *Needle model* list.
- **Anatomy and materials:** edit or copy the configuration JSON. Segments are matched by name substrings; attachments come from anatomy, not proximity.

## Headless use

```
python ProstateNeedleSim/Testing/Python/test_headless.py --seg <seg.nrrd> --slicertissue <SlicerTissue> [--device cpu] [--dx 8]
python scripts/run_insertion.py --seg <seg.nrrd> --slicertissue <SlicerTissue> --roll 90 --speed 20 --out run.csv
```

## How it works

The simulator couples two models that exchange forces at every time step: a deformable tissue and a flexible needle. Each mechanism below is a simple physical model chosen to reproduce one observed behaviour of a real needle in tissue. The config keys that control it are given in brackets.

### Tissue

- **Material point method (MPM).** The segmented anatomy is filled with particles. Each particle carries the elastic material of its structure (neo-Hookean: it stiffens under large strain and recovers its shape when unloaded). Every step, the particles' momentum is transferred to a background grid, the grid is advanced explicitly in time, and the grid velocity is interpolated back to the particles. Large deformations need no remeshing.
- **Every voxel is tissue.** Unsegmented tissue inside the body is a soft filler (fascia/fat), and the perineum has a skin layer. The bladder is an elastic wall around a nearly incompressible fluid core (urine), so it changes shape but keeps its volume.
- **Bone** is rigid and frictionless. Tissue cannot enter it but can slide along it.
- **Attachments** (ligaments, the bladder neck, the urethra, ...) are springs placed only where the configuration lists an anatomical attachment, never just because two structures touch (`attachments`). Tissue cut by the image's field of view is pinned.
- **Organ sliding.** The prostate moves in its own velocity field, separate from its surroundings (two-field contact). At the interface the two sides share the normal velocity (no gap, no overlap), and the tangential slip is resisted by Coulomb friction. This lets the gland rotate and shift inside its fascia rather than drag all its neighbours along (`sliding_contact`).

### Needle shaft

<p align="center"><img src="docs/needle_beam.svg" width="720" alt="Needle as a beam clamped at the guide, held by springs to the track it has cut"></p>

- **Elastic beam.** The needle is a thin steel tube modelled as an Euler–Bernoulli beam (cubic Hermite elements), clamped at the guide (template). It is solved quasi-statically each step: it bends as much as the loads on it require. The guide sits a short distance before the skin (`entry.guide_gap_mm`). An optional clearance lets the needle shift and tilt inside a round guide hole (`guide_play_mm`, `guide_tilt_deg`; off by default).
- **Tissue support: a beam on an elastic foundation.** Tissue within a few millimetres of the shaft is captured by lateral springs, but only along the track the tip has actually cut. Each spring remembers where the tissue was when it was cut, so the tissue keeps the needle in its path and the needle pushes back on the tissue when it bends.
- **Friction: stick-slip.** Each captured tissue point is also tied to the shaft by an axial spring. Up to a Coulomb limit it sticks and is dragged along (tissue is pulled inward by the needle); beyond the limit it slips. The total friction therefore grows with the length of needle in tissue.

### Needle tip

<p align="center"><img src="docs/tip_cycle.svg" width="720" alt="Press, puncture and cut phases with a sketch of the axial force"></p>

- **Press → puncture → cut, once per structure.** When the tip reaches a new structure, it grabs the tissue ahead and pushes it (a penalty contact: force proportional to how far the tip has advanced into it). The surface tents, and the force rises until it reaches the structure's puncture threshold. The structure then opens and the force drops over a few millimetres of travel, as a crack grows rather than vanishing at once. Inside it, the tip cuts at a constant force. Each layer crossed adds a new peak, which gives the familiar saw-tooth force profile. A structure stays open until the tip has fully left it, so a thick or mixed layer is punctured once.
- **Bevel.** The bevelled tip is asymmetric: the tissue pushes harder on the bevel face, so the tip is driven sideways toward the sharp point. This is a lateral tip force proportional to the axial tip force (`bevel_lateral_ratio`). The roll angle sets its direction.

<p align="center"><img src="docs/tip_slide.svg" width="720" alt="The pressing tip slides along a sloped surface toward where it recedes"></p>

- **Sliding on sloped surfaces before puncture.** A tissue surface is rarely perpendicular to the needle. While pressing, the contact force has a lateral component along the surface normal, proportional to the axial force and to the surface slope (`tip_normal_reaction`). The slope is taken from the segmentation where the tip touches. The tip is held to the touch point by a lateral spring, like a static friction contact. Once the lateral force exceeds the friction limit (`tip_friction_coef` × axial force) the tip slides, toward where the surface recedes. On convex structures crossed off the midline, such as the prostate or the pelvic floor, that is outward, toward the target's side.

<p align="center"><img src="docs/cut_direction.svg" width="720" alt="Without the constraint the needle straightens after puncture; with it the tip keeps its new direction"></p>

- **The tip cuts along its own direction.** A sharp tip can move forward easily but resists being pushed sideways through tissue it has not cut. This is the idea behind nonholonomic needle-steering models. While cutting, the tip is tied by a lateral spring to an anchor that advances along the tip's own tangent (`tip_cut_tangent_factor`). Without it, the bent needle would spring back to straight after each puncture, wiping out any slide gained while pressing. With it, a slide becomes a lasting change of direction, as does the bending from the bevel. This is how anatomy, and not only the bevel, steers the needle in the model.

### Target and outputs

- **The target is a material point.** It is placed in the planning anatomy and moves with the tissue. The needle goes to the depth planned when Insert is pressed, so the remaining tip-to-target distance is the targeting error: needle deflection plus target motion. The simulator reports both separately.

## Calibration

The default configuration (`Resources/Configs/default_config.json`) was calibrated with the default target (prostate centroid), roll 180° (sharp point anterior; the default is now 0°, which gives the same forces), the guide 2 mm before the skin and 50 mm/s. The 3 mm grid profile overrides the sliding friction; everything else is shared with the 8 mm grid.

| Quantity | Model | Reference |
|---|---|---|
| Max axial force before the prostate | 14.7 N (8 mm grid), 14.4 N (3 mm) | 13.75 ± 3.40 N (Podder et al. 2006, 17G, in vivo) |
| Max axial force inside the prostate | 11.5 N, 11.6 N | 9.20 ± 3.70 N (Podder et al. 2006) |
| Needle depth at skin puncture (incl. 2 mm guide gap) | 14.9 mm, 16.2 mm | force peak at ~13 mm (17G) and ~25 mm (18G): single in-vivo insertions, Podder et al. 2006 Figs. 3a, 4a |
| Force drop after puncture | linear over 3 mm of travel | 17G: 17.8 N peak to ~11 N over ~3 mm (Podder et al. 2006 Fig. 4a) |
| Skin layer E (equivalent) | 240 kPa | fitted to the indentation above (the segmented perineal layer is 7.5–12 mm thick: skin + subcutis) |
| Shaft friction | uniform per mm of inserted shaft, 0.10 N/mm | linear in insertion depth (Kataoka et al. 2002, canine prostate) |
| Prostate E | 60 kPa | normal prostate 55–70 kPa (Krouskop et al. 1998) |
| Fascia (filler) E | 20 kPa | fat 18–24 kPa (breast fat; Krouskop et al. 1998), used as a proxy |
| Prostate coronal rotation per mm of lateral needle offset | 0.25 °/mm (8 mm grid, sliding friction 0.5), 0.26 °/mm (3 mm, friction 0.2) | 0.26 °/mm, R² 0.41 (Lagerburg et al. 2005, without locking needles; magnitude compared, sign conventions not matched) |
| Bevel deflection | toward the sharp point | net transverse load on the bevel face (Misra et al. 2010, Fig. 1) |
| In-tissue path radius of curvature (bevel ratio 0.2, not calibrated; measured before the cut-direction tip and tip sliding were turned on, not re-measured) | ~3300 mm, ~2600 mm | 1447 ± 1356 mm, 18G transperineal biopsy needles (Moreira et al. 2018). Reaching it with the bevel alone (ratio 0.5 / 0.4) makes the deviation follow the roll for every target, contrary to Ma et al. 2025, so the bevel is left uncalibrated. |

The skin puncture threshold (12.5 N) and the skin layer stiffness set the first peak and how far the skin is indented before it. Shaft friction sets the rise inside the perineum and prostate. Other per-structure puncture thresholds (muscle 3 N, membrane 4 N, prostate capsule 3 N) and cutting forces are **not individually calibrated**: Podder et al. report only the two maxima. The force after the skin puncture is lower in the model (about 3–4 N median between 20 and 60 mm) than in Podder's single 17G curve (8–11 N); not calibrated.

How the tip is modelled matters for grid independence:
- The tip contact region (`tip_region_scale_mm`) and the shaft capture radius (`capture_radius_mm`) are fixed at 4 mm. When they followed the particle spacing, the tissue's resistance to the tip scaled with it (82 mm of skin indentation on the 3 mm grid).
- The shaft couples only to tissue along the track the tip has cut, so tissue tented ahead of the tip is not dragged forward by friction.
- A punctured structure stays open until the tip has fully left it. Inside a thick layer the labels at the tip alternate (skin, fascia, skin); each change used to start a new press, so the skin was punctured twice and the second puncture released its indentation in one step (a visible bounce).
- After a puncture the force on the punctured tissue falls over 3 mm of travel (`puncture_release_mm`), as in Podder's curves, instead of vanishing in one step.
- The needle beam never has an element much shorter than the element length (a short last element made the solve ill-conditioned when a node was added: sudden deflection and force spikes).

References:
- Podder TK, Sherman J, Fuller D, Messing EM, Rubens DJ, Strang JG, Brasacchio RA, Yu Y. "In-vivo measurement of surgical needle intervention parameters: a pilot study." Proc. 28th IEEE EMBS Annual International Conference, 2006, pp. 3652–3655.
- Kataoka H, Washio T, Chinzei K, Mizuhara K, Simone C, Okamura AM. "Measurement of the tip and friction force acting on a needle during penetration." MICCAI 2002, LNCS 2488, pp. 216–223.
- Krouskop TA, Wheeler TM, Kallel F, Garra BS, Hall T. "Elastic moduli of breast and prostate tissues under compression." Ultrasonic Imaging 20:260–274, 1998.
- Misra S, Reed KB, Schafer BW, Ramesh KT, Okamura AM. "Mechanics of flexible needles robotically steered through soft tissue." International Journal of Robotics Research 29(13):1640–1660, 2010.
- Taschereau R, Pouliot J, Roy J, Tremblay D. "Seed misplacement and stabilizing needles in transperineal permanent prostate implants." Radiotherapy and Oncology 55:59–63, 2000.
- Lagerburg V, Moerland MA, Lagendijk JJW, Battermann JJ. "Measurement of prostate rotation during insertion of needles for brachytherapy." Radiotherapy and Oncology 77:318–323, 2005.
- Moreira P, Patel N, Wartenberg M, Li G, Tuncali K, Heffter T, Burdette EC, Iordachita I, Fischer GS, Hata N, Tempany CM, Tokuda J. "Evaluation of robot-assisted MRI-guided prostate biopsy: needle path analysis during clinical trials." Physics in Medicine and Biology 63(20):20NT02, 2018.
- Ma M, Tokuda J, Bernardes MC, Hata N, Moreira P. "Analysis of Needle Placement Error During Prostate Biopsies in Real Clinical Cases: Effects of Needle Tip Orientation and Target Location." Proc. IEEE EMBC 2025, doi:10.1109/EMBC58623.2025.11253107.

## Known limitations

- **Prostate displacement is only partly calibrated.** The sliding friction is fitted to the mean rotation slope of Lagerburg et al. 2005 (a brachytherapy setting with a transrectal probe, which the model does not include). Translation is not calibrated: the target moves 2.5–3.3 mm superiorly (Taschereau et al. 2000 report about 4.7 mm mean axial seed misplacement, a different quantity). Only the prostate slides; the other `sliding_pairs` (bladder–rectum, levator–rectum, ...) are not enforced.
- **Lateral deviation toward the target side** (Ma et al. 2025) is reproduced qualitatively but not calibrated. Tip sliding on sloped surfaces plus the cut-direction tip give a lateral deviation that follows the target side and does not depend on the roll: about 1.5 mm for targets 10 mm off the prostate centre, against about ±2.8 mm from the bevel at rolls 90°/270°. The sliding gain, tip friction and cut-direction stiffness are not measured values. The deviation also depends on which structures this patient's paths cross (larger to the right than to the left here).
- **Guide.** The needle is rigidly clamped at the guide by default, so it deviates very little at the skin entry (well under 1 mm); clinical entry deviations of a few millimetres would need guide compliance or clearance (`guide_play_mm`, `guide_tilt_deg`; off, values unknown).
- The skin layer stiffness is an equivalent value fitted to the indentation depth of single in-vivo force curves; no direct measurement of skin indentation at puncture was found.
- Tissues are elastic: no viscoelastic relaxation (Kataoka et al. 2002 show force decay when the needle stops) and no velocity dependence.
- Fascia and skin properties are proxies: fascia uses breast fat, and skin uses a thickness-scaled placeholder.
- At coarse grids, structures thinner than about half the grid spacing (membranes, ligaments) are not resolved mechanically, and the needle tip contact acts over about one grid cell.

## Open issues

- **[CALIBRATION-TODO] Prostate translation.** Find direct in-vivo displacement data (TRUS/MRI prostate translation during transperineal insertion) to check the 2.5–3.3 mm superior motion.
- **Lateral deviation.** Calibrate the tip sliding and cut-direction parameters, then the bevel ratio, against clinical deviation magnitudes and path curvature; add the other sliding interfaces and pelvic floor tension.

## Acknowledgements and licence

- Tissue kernels: SlicerTissue, Steve Pieper (<https://github.com/pieper/SlicerTissue>). Its README states that use of the code requires his permission, while its NewtonTissue package declares Apache-2.0. Please check with the author before distributing.
- Licence of this repository: *to be decided*.
