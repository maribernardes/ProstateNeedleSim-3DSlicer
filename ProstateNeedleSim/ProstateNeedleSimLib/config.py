"""Configuration loading and the compute profile (device and grid spacing).

The same code runs on a CPU-only machine (e.g. a Mac: Warp has no Metal backend) with a coarse
grid for prototyping, and on an NVIDIA GPU with a fine grid. Every entry point (Slicer module,
headless test, scripts) resolves the device and grid here:

    device   "auto" (default) -> "cuda:0" if Warp sees a CUDA GPU, else "cpu".
             Override with the argument or the PNS_DEVICE environment variable.
    dx_mm    None (default) -> config resolution.default_dx_mm[cpu|cuda].
             Override with the argument or the PNS_DX_MM environment variable.

Grid-dependent parameters (needle puncture/contact forces act over about one particle spacing)
are kept per grid spacing in the config's resolution.profiles: {"<dx>": {"calibrated": bool,
"note": str, "overrides": {...}}}. The overrides are deep-merged over the base config when the
model is built. A grid with no profile, or an uncalibrated one, is reported with a warning.
"""
import copy, json, os

ENV_DEVICE, ENV_DX = "PNS_DEVICE", "PNS_DX_MM"
FALLBACK_DX_MM = {"cpu": 8.0, "cuda": 3.0}


def deep_merge(base, over):
    """Merge dict `over` into dict `base` in place (nested dicts merged, other values replaced)."""
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def resolve_device(device=None):
    """'auto'/None -> 'cuda:0' when a CUDA GPU is available, else 'cpu'."""
    if device in (None, "", "auto"):
        device = os.environ.get(ENV_DEVICE) or "auto"
    if device == "auto":
        import warp as wp
        return "cuda:0" if wp.is_cuda_available() else "cpu"
    return device


def device_kind(device):
    return "cpu" if str(device).startswith("cpu") else "cuda"


def default_dx_mm(cfg, device):
    """Grid spacing for this device when none is given: env PNS_DX_MM, then the config."""
    env = os.environ.get(ENV_DX)
    if env:
        return float(env)
    table = dict(FALLBACK_DX_MM, **(cfg.get("resolution", {}).get("default_dx_mm", {}) if cfg else {}))
    return float(table[device_kind(device)])


def _read(config):
    return copy.deepcopy(config) if isinstance(config, dict) else json.load(open(config))


def find_profile(cfg, dx_mm):
    """(key, profile) of the profile for this grid spacing, or (None, None)."""
    for key, prof in cfg.get("resolution", {}).get("profiles", {}).items():
        try:
            if abs(float(key) - float(dx_mm)) < 1e-6:
                return key, prof
        except ValueError:
            continue
    return None, None


def apply_profile(cfg, dx_mm):
    """Merge the grid profile for dx_mm into cfg (in place, once). Returns a warning or None."""
    res = cfg.setdefault("resolution", {})
    done = res.get("applied")
    if done is not None:
        if abs(float(done["dx_mm"]) - float(dx_mm)) > 1e-6:
            return (f"config already resolved for dx {done['dx_mm']} mm but the model uses {dx_mm} mm: "
                    f"grid-dependent parameters may be wrong")
        return done.get("warning")
    key, prof = find_profile(cfg, dx_mm)
    warning = None
    if prof is None:
        known = ", ".join(k for k in res.get("profiles", {})) or "none"
        warning = (f"no parameter profile for a {dx_mm:g} mm grid (profiles: {known} mm); using the base "
                   f"values. Needle forces depend on the grid: check them against the calibration.")
    else:
        deep_merge(cfg, prof.get("overrides", {}))
        if not prof.get("calibrated", False):
            warning = f"the {dx_mm:g} mm parameter profile is NOT calibrated. {prof.get('note', '')}".strip()
    res["applied"] = dict(dx_mm=float(dx_mm), profile=key, warning=warning)
    return warning


def load_config(config, dx_mm=None, device=None, overrides=None):
    """Read a config (path or dict) and resolve it for a run.

    Returns (cfg, device, dx_mm, warning): cfg = base <- grid profile <- overrides."""
    cfg = _read(config)
    device = resolve_device(device)
    dx_mm = float(dx_mm) if dx_mm else default_dx_mm(cfg, device)
    warning = apply_profile(cfg, dx_mm)
    if overrides:
        deep_merge(cfg, overrides)
    return cfg, device, dx_mm, warning
