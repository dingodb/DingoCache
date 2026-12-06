"""dfkv_pd.sglang_hook against a stand-in SGLang engine module (no SGLang)."""

import importlib
import os
import sys
import tempfile
import textwrap
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dfkv_pd import sglang_hook  # noqa: E402

STUB = textwrap.dedent(
    """
    _mooncake_transfer_engine = None
    calls = []

    def get_ib_devices_for_gpu(ib_device, gpu_id):
        return f"{ib_device or 'auto'}@{gpu_id}"

    def init_mooncake_transfer_engine(hostname, gpu_id=None, ib_device=None):
        global _mooncake_transfer_engine
        calls.append((hostname, gpu_id, ib_device))
        _mooncake_transfer_engine = ("sglang-engine", hostname)
        return _mooncake_transfer_engine
    """
)


class FakeEngine:
    def __init__(self, hostname, gpu_id=None, ib_device=None):
        self.args = (hostname, gpu_id, ib_device)


class HookTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        pkg = os.path.join(self.tmp.name, *sglang_hook.TARGET.split(".")[:-1])
        os.makedirs(pkg)
        parts = sglang_hook.TARGET.split(".")
        for i in range(1, len(parts)):
            open(os.path.join(self.tmp.name, *parts[:i], "__init__.py"), "w").close()
        with open(os.path.join(pkg, parts[-1] + ".py"), "w") as f:
            f.write(STUB)
        sys.path.insert(0, self.tmp.name)
        self._purge()
        sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, sglang_hook._Finder)]
        # Stand-in engine module: the hook must not need numpy or libdfkv.
        fake = types.ModuleType("dfkv_pd.engine")
        fake.DfkvTransferEngine = FakeEngine
        self.engine_patch = mock.patch.dict(sys.modules, {"dfkv_pd.engine": fake})
        self.engine_patch.start()

    def tearDown(self):
        self.engine_patch.stop()
        sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, sglang_hook._Finder)]
        self._purge()
        sys.path.remove(self.tmp.name)
        self.tmp.cleanup()

    def _purge(self):
        for name in list(sys.modules):
            if name == "sglang" or name.startswith("sglang."):
                del sys.modules[name]

    def test_import_hook_patches_on_import_and_routes_dfkv(self):
        sglang_hook.install_import_hook()
        m = importlib.import_module(sglang_hook.TARGET)
        self.assertTrue(getattr(m.init_mooncake_transfer_engine, "_dfkv_patched", False))
        with mock.patch.dict(os.environ, {"SGLANG_MOONCAKE_TRANSFER_ENGINE": "dfkv"}):
            e = m.init_mooncake_transfer_engine("10.0.0.1", gpu_id=3, ib_device="mlx5_3")
        self.assertIsInstance(e, FakeEngine)
        self.assertEqual(e.args, ("10.0.0.1", 3, "mlx5_3@3"))
        self.assertIs(m._mooncake_transfer_engine, e)
        # Shared: a second call returns the same engine.
        with mock.patch.dict(os.environ, {"SGLANG_MOONCAKE_TRANSFER_ENGINE": "dfkv"}):
            self.assertIs(m.init_mooncake_transfer_engine("10.0.0.1"), e)
        self.assertEqual(m.calls, [])

    def test_other_values_reach_sglang(self):
        sglang_hook.install_import_hook()
        m = importlib.import_module(sglang_hook.TARGET)
        with mock.patch.dict(os.environ, {"SGLANG_MOONCAKE_TRANSFER_ENGINE": "te"}):
            e = m.init_mooncake_transfer_engine("h", gpu_id=0)
        self.assertEqual(e, ("sglang-engine", "h"))
        self.assertEqual(m.calls, [("h", 0, None)])

    def test_already_imported_module_is_patched_once(self):
        m = importlib.import_module(sglang_hook.TARGET)
        sglang_hook.install_import_hook()
        first = m.init_mooncake_transfer_engine
        sglang_hook.install_import_hook()
        self.assertIs(m.init_mooncake_transfer_engine, first)
        self.assertTrue(first._dfkv_patched)


if __name__ == "__main__":
    unittest.main()
