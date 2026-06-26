"""
scopetcr/artifacts.py
---------------------
Artifact download/loading logic.

Handles:
  - Downloading pre-trained artifacts from Zenodo (or another URL)
  - Safe UMAP loading across different Python/numba/llvmlite environments
  - cloudpickle shims for old pickles created with numba.cloudpickle
"""

import json
import sys
import types
from pathlib import Path

import joblib
import numpy as np

try:
    import cloudpickle
except ImportError:
    cloudpickle = None

# ---------------------------------------------------------------------------
# Where artifacts live by default (change URL once you upload to Zenodo)
# ---------------------------------------------------------------------------
ARTIFACTS_URL = "https://zenodo.org/records/19069410/files/scopetcr_artifacts.zip"
DEFAULT_ARTIFACTS_DIR = Path.home() / ".scopetcr" / "artifacts"


# ============================================================
# Public: resolve / auto-download artifacts
# ============================================================

def get_artifacts(artifacts_dir=None, force_download: bool = False) -> Path:
    """
    Return path to a ready-to-use artifacts directory.

    If ``artifacts_dir`` is given and exists (and ``force_download`` is False),
    return it as-is.  Otherwise download from ``ARTIFACTS_URL`` into
    ``~/.scopetcr/artifacts`` (or the given path).

    Parameters
    ----------
    artifacts_dir : str | Path | None
        Explicit path.  ``None`` → use ``~/.scopetcr/artifacts``.
    force_download : bool
        Re-download even if the directory already exists.

    Returns
    -------
    Path
        Resolved artifacts directory.
    """
    import os
    import urllib.request
    import zipfile

    if artifacts_dir is None:
        bundled = os.environ.get("SCOPETCR_ARTIFACTS_DIR")
        if bundled:
            artifacts_dir = bundled

    adir = Path(artifacts_dir) if artifacts_dir else DEFAULT_ARTIFACTS_DIR

    # Sanity-check: does the dir already contain the expected files?
    _required = ["medoids_phi.npy", "medoids_psi.npy", "cluster_labels.npy"]
    already_ok = adir.exists() and all((adir / f).exists() for f in _required)

    if already_ok and not force_download:
        print(f"[ScopeTCR] Using artifacts at {adir}")
        return adir

    if ARTIFACTS_URL.startswith("https://zenodo.org/record/XXXXXXX"):
        raise RuntimeError(
            "Artifacts URL has not been set yet.\n"
            "Either:\n"
            "  • supply --artifacts /path/to/your/artifacts\n"
            "  • or edit scopetcr/artifacts.py and set ARTIFACTS_URL."
        )

    print(f"[ScopeTCR] Downloading artifacts → {adir} …")
    adir.mkdir(parents=True, exist_ok=True)
    zip_path = adir / "_artifacts.zip"

    urllib.request.urlretrieve(ARTIFACTS_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(adir)
    zip_path.unlink()

    print(f"[ScopeTCR] Artifacts ready at {adir}")
    return adir


# ============================================================
# cloudpickle / numba shims (needed for cross-env UMAP loading)
# ============================================================

def _install_numba_cloudpickle_shim() -> bool:
    try:
        import numba  # noqa: F401 – must exist in this env
    except ImportError:
        return False
    try:
        import cloudpickle.cloudpickle as cpcp
    except ImportError:
        return False

    pkg = types.ModuleType("numba.cloudpickle")
    sub = types.ModuleType("numba.cloudpickle.cloudpickle")
    for name in dir(cpcp):
        try:
            setattr(sub, name, getattr(cpcp, name))
        except Exception:
            pass
    import builtins
    if not hasattr(sub, "_builtin_type"):
        setattr(sub, "_builtin_type", builtins.type)
    pkg.cloudpickle = sub
    sys.modules["numba.cloudpickle"] = pkg
    sys.modules["numba.cloudpickle.cloudpickle"] = sub
    return True


def _patch_cloudpickle_legacy() -> None:
    try:
        import cloudpickle as cp_top
        import cloudpickle.cloudpickle as cpcp
    except ImportError:
        return

    mods = [cp_top, cpcp]
    try:
        import cloudpickle.cloudpickle_fast as cpf
        mods.append(cpf)
    except ImportError:
        pass

    import builtins

    def _ensure(mod, name, obj):
        if not hasattr(mod, name):
            setattr(mod, name, obj)

    for mod in mods:
        _ensure(mod, "_builtin_type", builtins.type)
        _ensure(mod, "_whichmodule",
                lambda obj, name: getattr(obj, "__module__", None) or "builtins")
        _ensure(mod, "_is_dynamic",
                lambda mn: mn is None or mn not in sys.modules)

    def _function_setstate(func, state):
        try:
            func.__setstate__(state)
            return
        except Exception:
            pass
        if isinstance(state, dict):
            d = state.get("dict") or state.get("__dict__")
            if isinstance(d, dict):
                try:
                    func.__dict__.update(d)
                except Exception:
                    pass
            for ks, kd in (("module", "__module__"), ("name", "__name__"),
                           ("qualname", "__qualname__"), ("doc", "__doc__")):
                try:
                    if ks in state and isinstance(state[ks], (str, type(None))):
                        setattr(func, kd, state[ks])
                except Exception:
                    pass

    _function_setstate.__module__ = "cloudpickle.cloudpickle"
    for mod in mods:
        _ensure(mod, "_function_setstate", _function_setstate)


def _safe_joblib_load(path: Path):
    if cloudpickle is not None:
        _install_numba_cloudpickle_shim()
        _patch_cloudpickle_legacy()
    return joblib.load(str(path))


# ============================================================
# UMAP loading with automatic fallback + caching
# ============================================================

def load_umap(artifacts: Path, verbose: bool = True, cache_refit: bool = True):
    """
    Load the UMAP model from *artifacts*, with three fallback strategies:

    1. Load ``umap.pkl`` directly (works when environments match).
    2. Load ``umap_refitted.pkl`` cached from a previous inference run.
    3. Refit from ``umap_params.json`` + ``train_features_36d.npy`` and
       cache the result as ``umap_refitted.pkl``.

    Parameters
    ----------
    artifacts : Path
    verbose   : bool
    cache_refit : bool  Cache the refitted model for future runs.

    Returns
    -------
    umap.UMAP instance or raises FileNotFoundError.
    """
    from joblib import dump, load as jload

    # 1. original pickle
    pkl = artifacts / "umap.pkl"
    if pkl.exists():
        try:
            m = _safe_joblib_load(pkl)
            if hasattr(m, "transform"):
                if verbose:
                    print("  ✓ Loaded UMAP from umap.pkl")
                return m
        except Exception as e:
            if verbose:
                print(f"  ⚠ umap.pkl failed: {e}")

    # 2. cached refit
    refit_pkl = artifacts / "umap_refitted.pkl"
    if cache_refit and refit_pkl.exists():
        try:
            m = jload(refit_pkl)
            if hasattr(m, "transform"):
                if verbose:
                    print("  ✓ Loaded UMAP from cached refit")
                return m
        except Exception as e:
            if verbose:
                print(f"  ⚠ Cached refit failed: {e}")

    # 3. refit from saved training data
    params_file    = artifacts / "umap_params.json"
    features_file  = artifacts / "train_features_36d.npy"

    if not params_file.exists():
        raise FileNotFoundError(f"Missing {params_file}")
    if not features_file.exists():
        raise FileNotFoundError(f"Missing {features_file}")

    if verbose:
        print("  → Refitting UMAP from training features …")

    with open(params_file) as f:
        params = {k: v for k, v in json.load(f).items() if v is not None}

    train_feats = np.load(features_file)
    if verbose:
        print(f"  → Fitting on {train_feats.shape[0]} samples …")

    from umap import UMAP
    m = UMAP(**params)
    m.fit(train_feats)
    if verbose:
        print("  ✓ Refitted UMAP successfully")

    if cache_refit:
        try:
            dump(m, refit_pkl, compress=3)
            if verbose:
                print(f"  ✓ Cached → {refit_pkl.name}")
        except Exception as e:
            if verbose:
                print(f"  ⚠ Could not cache refit: {e}")

    return m


# ============================================================
# Diagnostic
# ============================================================

def version_banner() -> None:
    """Print key package versions for debugging."""
    try:
        import sklearn
        import umap as umap_pkg
        cpver = getattr(cloudpickle, "__version__", "MISSING") if cloudpickle else "MISSING"
        print(
            "[env] py", sys.version.split()[0],
            "| umap", getattr(umap_pkg, "__version__", "?"),
            "| sklearn", getattr(sklearn, "__version__", "?"),
            "| joblib", getattr(joblib, "__version__", "?"),
            "| cloudpickle", cpver,
        )
    except Exception as e:
        print(f"[env] version banner failed: {e}")