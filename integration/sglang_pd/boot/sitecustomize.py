# Put this directory on PYTHONPATH (with dfkv_pd importable) and set
# SGLANG_MOONCAKE_TRANSFER_ENGINE=dfkv: every SGLang process, including the
# scheduler subprocesses, then uses dfkv's transfer engine. Inert otherwise.
# The sitecustomize this file shadows (e.g. the distribution's) still runs.
import os as _os
import sys as _sys

if _os.environ.get("SGLANG_MOONCAKE_TRANSFER_ENGINE", "").strip().lower() == "dfkv":
    try:
        from dfkv_pd.sglang_hook import install_import_hook as _install

        _install()
    except Exception as _e:  # never break interpreter start-up
        print(f"dfkv_pd: cannot install the SGLang transfer engine hook: {_e!r}",
              file=_sys.stderr)


def _chain():
    import importlib.machinery
    import importlib.util

    # Once per interpreter, and never this file again (symlinked or repeated
    # PYTHONPATH entries resolve to the same real directory).
    if getattr(_sys, "_dfkv_pd_sitecustomize_chained", False):
        return
    _sys._dfkv_pd_sitecustomize_chained = True
    here = _os.path.realpath(_os.path.dirname(_os.path.abspath(__file__)))
    path = [p for p in _sys.path if _os.path.realpath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", path)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


try:
    _chain()
except Exception as _e:
    print(f"dfkv_pd: shadowed sitecustomize failed: {_e!r}", file=_sys.stderr)
