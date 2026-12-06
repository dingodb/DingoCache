"""DfkvTransferEngine over libdfkv.so: contract checks and a host-memory loopback.

Needs DFKV_LIB pointing at a libdfkv.so. The loopback runs only on an RDMA
build with a device (DFKV_RDMA_DEV, else skipped)."""

import ctypes
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dfkv_pd.engine import DfkvTransferEngine, load_library  # noqa: E402


def _rails():
    return os.environ.get("DFKV_RDMA_DEV", "")


class EngineContractTest(unittest.TestCase):
    def test_bad_option_and_bad_device_raise(self):
        load_library()
        with self.assertRaises(RuntimeError) as cm:
            DfkvTransferEngine("127.0.0.1", ib_device="", options="no_such_option=1")
        self.assertIn("no_such_option", str(cm.exception))
        with self.assertRaises(RuntimeError):
            DfkvTransferEngine("127.0.0.1", ib_device="no-such-rdma-device")


@unittest.skipUnless(_rails(), "DFKV_RDMA_DEV not set")
class EngineLoopbackTest(unittest.TestCase):
    def test_batch_transfer_and_probe(self):
        rail = _rails().split(",")[0]
        target = DfkvTransferEngine("127.0.0.1", ib_device=rail)
        init = DfkvTransferEngine("127.0.0.1", ib_device=rail)
        n = 1 << 20
        src = (ctypes.c_uint8 * n)()
        dst = (ctypes.c_uint8 * n)()
        for i in range(0, n, 997):
            src[i] = (i * 7 + 1) & 0xFF
        sa, da = ctypes.addressof(src), ctypes.addressof(dst)
        init.batch_register([sa], [n])
        target.batch_register([da, da], [n, n])  # re-registration is a no-op
        self.assertEqual(init.send_probe(target.get_session_id()), 0)
        half = n // 2
        rc = init.batch_transfer_sync(
            target.get_session_id(), [sa + half, sa], [da + half, da], [half, half]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(bytes(src), bytes(dst))
        stats = init.stats()
        self.assertEqual(stats["rdma_bytes"], n)
        self.assertEqual(stats["failures"], 0)
        # Unregistered destination: negative, no exception.
        other = (ctypes.c_uint8 * 4096)()
        self.assertLess(
            init.transfer_sync(target.get_session_id(), sa, ctypes.addressof(other), 64), 0
        )
        self.assertEqual(init.batch_deregister([sa]), 0)
        init.close()
        target.close()


if __name__ == "__main__":
    unittest.main()
