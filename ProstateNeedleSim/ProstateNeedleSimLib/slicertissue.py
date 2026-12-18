"""Bridge to Steve Pieper's SlicerTissue repository (https://github.com/pieper/SlicerTissue).

The code is used as a library, unmodified, from a folder you choose (module setting
"SlicerTissue path"). Only newton_tissue/mpm.py is imported, without the package
__init__.py, so the Newton physics engine is not required.
"""
import importlib, os, sys, types

MPM_REL = os.path.join("NewtonTissue", "src", "newton_tissue", "mpm.py")


def check_slicertissue_path(path):
    """Return None if `path` is a usable SlicerTissue checkout, else an error message."""
    if not path:
        return "SlicerTissue path is not set"
    if not os.path.isfile(os.path.join(path, MPM_REL)):
        return f"{path} does not contain {MPM_REL}"
    return None


def import_slicertissue_mpm(slicertissue_repo):
    """Import newton_tissue.mpm from the given SlicerTissue checkout (re-imports if the path changed)."""
    err = check_slicertissue_path(slicertissue_repo)
    if err:
        raise FileNotFoundError(err)
    src = os.path.realpath(os.path.join(slicertissue_repo, "NewtonTissue", "src", "newton_tissue"))
    pkg = sys.modules.get("newton_tissue")
    if pkg is not None and [os.path.realpath(p) for p in getattr(pkg, "__path__", [])] != [src]:
        for k in [k for k in sys.modules if k == "newton_tissue" or k.startswith("newton_tissue.")]:
            del sys.modules[k]
        pkg = None
    if pkg is None:
        pkg = types.ModuleType("newton_tissue")
        pkg.__path__ = [src]
        sys.modules["newton_tissue"] = pkg
    return importlib.import_module("newton_tissue.mpm")
