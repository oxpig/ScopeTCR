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
import os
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
    """Load a legacy pickle, installing the cloudpickle shims first.

    The shims monkey-patch cloudpickle's module-level internals and stay
    installed for the life of the interpreter.  That makes them safe for a
    read, but it breaks any *later* ``joblib.dump`` in the same process:
    pickling then recurses without bound and raises, after joblib has
    already written a partial file.  Only call this when no dump will
    follow -- otherwise use ``_plain_joblib_load``.
    """
    if cloudpickle is not None:
        _install_numba_cloudpickle_shim()
        _patch_cloudpickle_legacy()
    return joblib.load(str(path))


def _plain_joblib_load(path: Path):
    """Load without touching cloudpickle's internals.  Safe before a dump."""
    return joblib.load(str(path))


def _cache_umap(model, dest: Path, verbose: bool = True) -> bool:
    """Write *model* to *dest* atomically, and only once it reads back.

    joblib can leave a truncated file behind when a dump raises, and a
    truncated file sitting at the real path is indistinguishable from a good
    cache on the next run -- it just fails to load, gets skipped, and the
    expensive refit happens again forever.  So the real path is only ever
    created by ``os.replace`` of a file that has been verified by reloading
    it.
    """
    from joblib import dump

    tmp = dest.parent / (dest.name + ".tmp")
    try:
        dump(model, tmp, compress=3)
        check = _plain_joblib_load(tmp)
        if not hasattr(check, "transform"):
            raise ValueError("re-read object has no .transform")
        del check
        os.replace(tmp, dest)
        if verbose:
            print(f"  ✓ Cached → {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)")
        return True
    except Exception as e:
        if verbose:
            print(f"  ⚠ Could not cache refit: {e}")
        try:
            tmp.unlink()
        except OSError:
            pass
        return False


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

    The legacy cloudpickle shims are deliberately NOT installed up front.
    They rescue very old pickles, but they permanently break pickle *writing*
    in the same process, so installing them before strategy 3 meant its cache
    write failed every single time -- leaving a truncated file that strategy 2
    then rejected on the next run, so every start paid a full refit (~80 s on
    180k samples) instead of a ~1 s load.  They are now only installed as a
    last resort, when no refit can follow.

    Parameters
    ----------
    artifacts : Path
    verbose   : bool
    cache_refit : bool  Cache the refitted model for future runs.

    Returns
    -------
    umap.UMAP instance or raises FileNotFoundError.
    """
    pkl            = artifacts / "umap.pkl"
    refit_pkl      = artifacts / "umap_refitted.pkl"
    params_file    = artifacts / "umap_params.json"
    features_file  = artifacts / "train_features_36d.npy"

    # Whether strategy 3 is available decides whether the legacy shims are
    # safe to install at all: installing them poisons the cache write that
    # strategy 3 ends with.  See _safe_joblib_load.
    can_refit = params_file.exists() and features_file.exists()

    # 1. original pickle, WITHOUT the shims
    if pkl.exists():
        try:
            m = _plain_joblib_load(pkl)
            if hasattr(m, "transform"):
                if verbose:
                    print("  ✓ Loaded UMAP from umap.pkl")
                return m
        except Exception as e:
            if verbose:
                print(f"  ⚠ umap.pkl failed: {e}")

    # 2. cached refit
    if cache_refit and refit_pkl.exists():
        try:
            m = _plain_joblib_load(refit_pkl)
            if hasattr(m, "transform"):
                if verbose:
                    print("  ✓ Loaded UMAP from cached refit")
                return m
            raise ValueError("cached object has no .transform")
        except Exception as e:
            if verbose:
                print(f"  ⚠ Cached refit failed: {e}")
            # An unreadable cache is worse than none: it is retried on every
            # start and silently costs a full refit each time.  Drop it, but
            # only when we can actually regenerate it.
            if can_refit:
                try:
                    refit_pkl.unlink()
                    if verbose:
                        print(f"  → Removed unreadable {refit_pkl.name}")
                except OSError:
                    pass

    # 1b. last resort: retry the original pickle WITH the legacy shims.
    # Only reachable when no refit (and so no dump) can follow in this
    # process, which is the one situation where poisoning the pickler costs
    # nothing.
    if not can_refit and pkl.exists() and cloudpickle is not None:
        try:
            m = _safe_joblib_load(pkl)
            if hasattr(m, "transform"):
                if verbose:
                    print("  ✓ Loaded UMAP from umap.pkl (legacy shim)")
                return m
        except Exception as e:
            if verbose:
                print(f"  ⚠ umap.pkl with legacy shim failed: {e}")

    # 3. refit from saved training data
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
        _cache_umap(m, refit_pkl, verbose=verbose)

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