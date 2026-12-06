"""ctypes binding of libdfkv's peer transfer engine (src/xfer/dfkv_xfer_c_api.h)."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
from typing import Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_lib_lock = threading.Lock()
_lib: Optional[ctypes.CDLL] = None

_STAT_NAMES = (
    "batches",
    "rdma_bytes",
    "rdma_writes",
    "ipc_bytes",
    "ipc_copies",
    "failures",
    "sessions",
    "lanes",
)


def load_library(path: Optional[str] = None) -> ctypes.CDLL:
    """Load libdfkv.so once (DFKV_LIB, then the loader's search path)."""
    global _lib
    with _lib_lock:
        if _lib is not None:
            return _lib
        lib = ctypes.CDLL(path or os.environ.get("DFKV_LIB") or "libdfkv.so")
        u64p = ctypes.POINTER(ctypes.c_uint64)
        lib.dfkv_xfer_create.restype = ctypes.c_void_p
        lib.dfkv_xfer_create.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.dfkv_xfer_destroy.restype = None
        lib.dfkv_xfer_destroy.argtypes = [ctypes.c_void_p]
        lib.dfkv_xfer_session_id.restype = ctypes.c_int
        lib.dfkv_xfer_session_id.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.dfkv_xfer_register.restype = ctypes.c_int
        lib.dfkv_xfer_register.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        lib.dfkv_xfer_deregister.restype = ctypes.c_int
        lib.dfkv_xfer_deregister.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.dfkv_xfer_batch_write.restype = ctypes.c_int
        lib.dfkv_xfer_batch_write.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            u64p,
            u64p,
            u64p,
            ctypes.c_uint64,
        ]
        lib.dfkv_xfer_probe.restype = ctypes.c_int
        lib.dfkv_xfer_probe.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.dfkv_xfer_stats.restype = ctypes.c_int
        lib.dfkv_xfer_stats.argtypes = [ctypes.c_void_p, u64p, ctypes.c_size_t]
        _lib = lib
        return lib


def _u64(values: Sequence[int]) -> np.ndarray:
    # uint64: device pointers can set bit 63 on some platforms.
    return np.ascontiguousarray(np.asarray(values, dtype=np.uint64))


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


class DfkvTransferEngine:
    """SGLang `KVTransferEngine` backed by dfkv (RDMA WRITE + same-host CUDA IPC).

    One engine per process; peers address each other by `session_id`
    ("host:port" of the engine's control listener). Transfer methods return
    0 on success and a negative value on failure; a failure leaves nothing
    in flight but the destination pages unsettled, as the contract requires.
    """

    def __init__(
        self,
        hostname: str,
        gpu_id: Optional[int] = None,
        ib_device: Optional[str] = None,
        options: Optional[str] = None,
        lib_path: Optional[str] = None,
    ):
        self._lib = load_library(lib_path)
        self.hostname = hostname
        self.gpu_id = gpu_id if gpu_id is not None else 0
        self.ib_device = ib_device or ""
        opts = options if options is not None else os.environ.get("DFKV_PD_OPTIONS", "")
        err = ctypes.create_string_buffer(1024)
        handle = self._lib.dfkv_xfer_create(
            hostname.encode(), self.ib_device.encode(), opts.encode(), err, len(err)
        )
        if not handle:
            raise RuntimeError(
                f"dfkv transfer engine init failed (host={hostname!r}, "
                f"rails={self.ib_device!r}): {err.value.decode(errors='replace')}"
            )
        self._handle = ctypes.c_void_p(handle)
        buf = ctypes.create_string_buffer(256)
        if self._lib.dfkv_xfer_session_id(self._handle, buf, len(buf)) < 0:
            raise RuntimeError("dfkv transfer engine has no session id")
        self.session_id = buf.value.decode()
        logger.info(
            "dfkv transfer engine ready: session %s, rails %r, gpu %s",
            self.session_id,
            self.ib_device,
            self.gpu_id,
        )

    # -- registration --
    def register(self, ptr: int, length: int) -> None:
        if length == 0:
            return
        if self._lib.dfkv_xfer_register(self._handle, int(ptr), int(length)) != 0:
            raise RuntimeError(
                f"dfkv transfer engine failed to register {length} bytes at {ptr:#x}"
            )

    def deregister(self, ptr: int) -> None:
        self._lib.dfkv_xfer_deregister(self._handle, int(ptr))

    def batch_register(self, ptrs: List[int], lengths: List[int]) -> None:
        for ptr, length in zip(ptrs, lengths):
            self.register(ptr, length)

    def batch_deregister(self, ptrs: List[int]) -> int:
        rc = 0
        for ptr in ptrs:
            if self._lib.dfkv_xfer_deregister(self._handle, int(ptr)) != 0:
                rc = -1
        return rc

    # -- transfers --
    def batch_transfer_sync(
        self,
        session_id: str,
        buffers: List[int],
        peer_buffer_addresses: List[int],
        lengths: List[int],
        intent=None,
    ) -> int:
        n = len(buffers)
        if n == 0:
            return 0
        if len(peer_buffer_addresses) != n or len(lengths) != n:
            return -1
        src, dst, ln = _u64(buffers), _u64(peer_buffer_addresses), _u64(lengths)
        return self._lib.dfkv_xfer_batch_write(
            self._handle, session_id.encode(), _ptr(src), _ptr(dst), _ptr(ln), n
        )

    def transfer_sync(
        self,
        session_id: str,
        buffer: int,
        peer_buffer_address: int,
        length: int,
        intent=None,
    ) -> int:
        return self.batch_transfer_sync(
            session_id, [buffer], [peer_buffer_address], [length], intent
        )

    def send_probe(self, peer_session_id: str) -> int:
        return self._lib.dfkv_xfer_probe(self._handle, peer_session_id.encode())

    # -- identity / introspection --
    def get_session_id(self) -> str:
        return self.session_id

    def get_ib_device(self) -> Optional[str]:
        return self.ib_device

    def get_engine(self):
        # Callers of get_engine() (Mooncake store TE reuse, elastic EP) need
        # Mooncake's own engine object; dfkv only serves PD KV transfer.
        raise NotImplementedError(
            "DfkvTransferEngine serves PD KV transfer only; HiCache Mooncake-store "
            "engine reuse and elastic EP need SGLANG_MOONCAKE_TRANSFER_ENGINE=te"
        )

    def stats(self) -> Dict[str, int]:
        out = (ctypes.c_uint64 * len(_STAT_NAMES))()
        n = self._lib.dfkv_xfer_stats(self._handle, out, len(_STAT_NAMES))
        return {name: int(out[i]) for i, name in enumerate(_STAT_NAMES[: max(n, 0)])}

    def close(self) -> None:
        handle, self._handle = getattr(self, "_handle", None), None
        if handle:
            self._lib.dfkv_xfer_destroy(handle)
