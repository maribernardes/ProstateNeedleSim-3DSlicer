"""Tissue solver registry.

Each entry: key -> dict(label, description, factory). factory(model, slicertissue_path,
device) returns a solver object with this interface (see mpm_explicit.PelvisMPM):

    model, device, dt, time                      attributes
    step(n_steps)                                advance n steps
    set_needle(needle)                           attach a needle.Needle (or None)
    reset_state()                                back to the rest state
    positions_ras() / displacement_mm()          (n, 3) arrays, RAS mm
    needle_force, tip_mode, tip_label            needle readouts after step()
    punctured()                                  list of (time, depth_mm, structure, force_N)

To add a model, write a module in this folder and register it in SOLVERS.
"""


def _mpm_explicit(model, slicertissue_path, device=None):
    from ..slicertissue import import_slicertissue_mpm
    from .mpm_explicit import make_simulator_class
    mpm = import_slicertissue_mpm(slicertissue_path)
    return make_simulator_class(mpm)(model, device=device)


SOLVERS = {
    "mpm_explicit": dict(
        label="MPM, explicit (SlicerTissue kernels)",
        description="MLS-MPM, per-structure neo-Hookean materials, fluid bladder contents, "
                    "rigid sliding bone, anatomical anchors, flexible needle coupling.",
        factory=_mpm_explicit),
}


def create_solver(key, model, slicertissue_path, device=None):
    if key not in SOLVERS:
        raise KeyError(f"unknown solver '{key}'; available: {', '.join(SOLVERS)}")
    return SOLVERS[key]["factory"](model, slicertissue_path, device)
