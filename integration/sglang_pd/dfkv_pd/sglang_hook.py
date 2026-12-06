"""Route SGLang's shared transfer engine to dfkv.

SGLang picks its process-wide transfer engine in
`sglang.srt.distributed.device_communicators.mooncake_transfer_engine.
init_mooncake_transfer_engine`, by `SGLANG_MOONCAKE_TRANSFER_ENGINE`
("te" or "tent"). `install()` wraps that function so that the value "dfkv"
builds a `DfkvTransferEngine` instead; every other value goes to SGLang's own
code. PD disaggregation keeps using `--disaggregation-transfer-backend
mooncake`: its protocol (bootstrap, page planning, staging, completion
signalling) is untouched and only the bytes move through dfkv.

SGLang starts its schedulers in fresh interpreters, so the patch has to be
applied in each of them: `install_import_hook()` (called from
`boot/sitecustomize.py`) patches the module the moment it is imported.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import logging
import os
import sys

logger = logging.getLogger(__name__)

TARGET = "sglang.srt.distributed.device_communicators.mooncake_transfer_engine"
SELECTOR = "SGLANG_MOONCAKE_TRANSFER_ENGINE"
VALUE = "dfkv"


def selected() -> bool:
    return os.environ.get(SELECTOR, "").strip().lower() == VALUE


def patch_module(module) -> None:
    """Wrap `init_mooncake_transfer_engine` in an imported engine module."""
    original = module.init_mooncake_transfer_engine
    if getattr(original, "_dfkv_patched", False):
        return

    def init_mooncake_transfer_engine(hostname, gpu_id=None, ib_device=None):
        if not selected():
            return original(hostname, gpu_id=gpu_id, ib_device=ib_device)
        if module._mooncake_transfer_engine is None:
            from dfkv_pd.engine import DfkvTransferEngine

            rails = module.get_ib_devices_for_gpu(
                ib_device, gpu_id if gpu_id is not None else 0
            )
            module._mooncake_transfer_engine = DfkvTransferEngine(
                hostname=hostname, gpu_id=gpu_id, ib_device=rails or ""
            )
        return module._mooncake_transfer_engine

    init_mooncake_transfer_engine._dfkv_patched = True
    init_mooncake_transfer_engine.__wrapped__ = original
    module.init_mooncake_transfer_engine = init_mooncake_transfer_engine
    logger.debug("dfkv_pd: patched %s.init_mooncake_transfer_engine", TARGET)


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        patch_module(module)

    def __getattr__(self, name):
        # get_source, get_code, is_package, ...: tracebacks keep source lines.
        return getattr(self._inner, name)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchingLoader(spec.loader)
        return spec


def install_import_hook() -> None:
    """Patch the engine module now if it is loaded, else when it is imported."""
    module = sys.modules.get(TARGET)
    if module is not None:
        patch_module(module)
        return
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


def install() -> None:
    """Import SGLang's engine module and patch it (for in-process use)."""
    install_import_hook()
    importlib.import_module(TARGET)
