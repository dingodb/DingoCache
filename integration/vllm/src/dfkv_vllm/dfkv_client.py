"""Device-pointer dfkv client for the vLLM connector.

Every value buffer is a raw integer GPU pointer pre-registered through
``register_memory``. The native ABI stores opaque bytes and returns authoritative
stored lengths separately; it never dereferences device memory on the CPU.
"""
import ctypes
import logging
import os
import sys
import threading
import weakref
from typing import Callable, Optional, Sequence, cast

from dfkv_common import make_client_options_v2, make_key_array
from dfkv_common import cabi as dfkv_cabi
from dfkv_common.background import SKIP_SNAPSHOT, ClientWorker
from dfkv_common.block_size import get_max_block_bytes, validate_object_sizes

from ._cabi import bind_anchored, load_lib, native_version
from .client_stats import ClientStatsPoller, read_snapshot
from . import access_log as _alog
from .access_log import access_log
from . import _hot_config
from ._telemetry import config as _tcfg
from ._telemetry import metrics as _push_metrics
from ._telemetry import tracing as _push_tracing

c_void_p = ctypes.c_void_p
c_uint64 = ctypes.c_uint64
c_int = ctypes.c_int

_log = logging.getLogger(__name__)
_hot_config_lock = threading.Lock()
_hot_config_users = 0


def _acquire_hot_config(rank: int) -> None:
    global _hot_config_users
    with _hot_config_lock:
        if _hot_config_users == 0:
            _hot_config.register("access_log", _alog.apply_hot)
            _hot_config.start({}, tp_rank=rank)
        _hot_config_users += 1


def _release_hot_config() -> None:
    global _hot_config_users
    with _hot_config_lock:
        _hot_config_users -= 1
        if _hot_config_users == 0:
            _hot_config.stop()


def _release_auxiliary(name: str, release: Callable[[], None]) -> None:
    """Keep cleanup failures from skipping other releases or masking dfkv_close."""
    try:
        release()
    except Exception:
        _log.exception("dfkv: failed to release %s during vLLM client shutdown", name)


class _FlatSgVectorView(Sequence[int]):
    """Read-only view of one key's slice in a flat ctypes descriptor array."""

    __slots__ = ("_values", "_start", "_length")

    def __init__(self, values: ctypes.Array, start: int, length: int):
        self._values = values
        self._start = start
        self._length = length

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(self._length)
            return [
                0 if self._values[self._start + i] is None
                else int(self._values[self._start + i])
                for i in range(start, stop, step)
            ]
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError(index)
        value = self._values[self._start + index]
        return 0 if value is None else int(value)


class _FlatSgVectors(Sequence[Sequence[int]]):
    """Public-API-compatible nested view backed by one flat allocation."""

    __slots__ = ("_batch", "_kind")

    def __init__(self, batch: "SgDescriptorBatch", kind: str):
        self._batch = batch
        self._kind = kind

    def __len__(self) -> int:
        return len(self._batch.counts)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            return [self[i] for i in range(start, stop, step)]
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        values = (
            self._batch._pointers
            if self._kind == "pointers"
            else self._batch._sizes
        )
        return _FlatSgVectorView(
            values, self._batch.offsets[index], self._batch.counts[index]
        )


class SgDescriptorBatch:
    """Request-owned, flat ctypes SG descriptors for one native batch call."""

    __slots__ = (
        "counts",
        "offsets",
        "logical_lengths",
        "num_segments",
        "total_bytes",
        "_pointers",
        "_sizes",
        "_pointer_vectors",
        "_size_vectors",
        "_count_array",
        "ptrs",
        "sizes",
        "caps",
    )

    def __init__(
        self,
        counts: Sequence[int],
        logical_lengths: Sequence[int],
    ):
        if len(counts) != len(logical_lengths):
            raise ValueError("descriptor counts and logical lengths differ")
        if any(count <= 0 for count in counts):
            raise ValueError("every SG key must have at least one descriptor")
        self.counts = tuple(int(count) for count in counts)
        self.logical_lengths = tuple(int(length) for length in logical_lengths)
        offsets: list[int] = []
        cursor = 0
        for count in self.counts:
            offsets.append(cursor)
            cursor += count
        self.offsets = tuple(offsets)
        self.num_segments = cursor
        self.total_bytes = sum(self.logical_lengths)
        self._pointers = (c_void_p * self.num_segments)()
        self._sizes = (c_uint64 * self.num_segments)()
        nkeys = len(self.counts)
        self._pointer_vectors = (ctypes.POINTER(c_void_p) * nkeys)()
        self._size_vectors = (ctypes.POINTER(c_uint64) * nkeys)()
        for i, offset in enumerate(self.offsets):
            self._pointer_vectors[i] = ctypes.cast(
                ctypes.byref(
                    self._pointers, offset * ctypes.sizeof(c_void_p)
                ),
                ctypes.POINTER(c_void_p),
            )
            self._size_vectors[i] = ctypes.cast(
                ctypes.byref(
                    self._sizes, offset * ctypes.sizeof(c_uint64)
                ),
                ctypes.POINTER(c_uint64),
            )
        self._count_array = (c_int * nkeys)(*self.counts)
        self.ptrs = _FlatSgVectors(self, "pointers")
        self.sizes = _FlatSgVectors(self, "sizes")
        self.caps = self.sizes

    @classmethod
    def from_chunks(cls, chunks: Sequence[tuple[object, int, int, Sequence[int]]]):
        """Build one flat batch from ``(database, start, end, block_ids)``."""
        shapes = [
            db.descriptor_shape(start, end, block_ids)  # type: ignore[attr-defined]
            for db, start, end, block_ids in chunks
        ]
        batch = cls(
            [shape[0] for shape in shapes],
            [shape[1] for shape in shapes],
        )
        cursor = 0
        for db, start, end, block_ids in chunks:
            cursor = db.fill_descriptors(  # type: ignore[attr-defined]
                start,
                end,
                block_ids,
                batch._pointers,
                batch._sizes,
                cursor,
            )
        if cursor != batch.num_segments:
            raise RuntimeError(
                f"descriptor fill mismatch: expected={batch.num_segments} "
                f"actual={cursor}"
            )
        return batch

    def window(self, start: int, stop: int) -> "_SgDescriptorWindow":
        """Keys ``[start, stop)`` of this batch, without copying: the native
        call reads this batch's arrays from the window's first key on."""
        return _SgDescriptorWindow(self, start, stop)


class _SgDescriptorWindow:
    """A key range of an SgDescriptorBatch, usable wherever the batch is.

    The per-key vector arrays and the count array are views into the
    batch's own (same memory, from ``start`` on); the flat descriptor
    arrays are the batch's. It keeps the batch alive.
    """

    __slots__ = (
        "_parent",
        "counts",
        "offsets",
        "logical_lengths",
        "num_segments",
        "total_bytes",
        "_pointers",
        "_sizes",
        "_pointer_vectors",
        "_size_vectors",
        "_count_array",
        "ptrs",
        "sizes",
        "caps",
    )

    def __init__(self, parent: SgDescriptorBatch, start: int, stop: int):
        nkeys = len(parent.counts)
        if not 0 <= start <= stop <= nkeys:
            raise IndexError(f"window [{start}, {stop}) of {nkeys} keys")
        self._parent = parent
        self.counts = parent.counts[start:stop]
        self.offsets = parent.offsets[start:stop]
        self.logical_lengths = parent.logical_lengths[start:stop]
        self.num_segments = sum(self.counts)
        self.total_bytes = sum(self.logical_lengths)
        self._pointers = parent._pointers
        self._sizes = parent._sizes
        n = stop - start

        def view(array, element):
            return (element * n).from_address(
                ctypes.addressof(array) + start * ctypes.sizeof(element)
            )

        self._pointer_vectors = view(
            parent._pointer_vectors, ctypes.POINTER(c_void_p))
        self._size_vectors = view(parent._size_vectors, ctypes.POINTER(c_uint64))
        self._count_array = view(parent._count_array, c_int)
        self.ptrs = _FlatSgVectors(self, "pointers")
        self.sizes = _FlatSgVectors(self, "sizes")
        self.caps = self.sizes


def _prebuilt_sg_batch(
    seg_ptrs: Sequence[Sequence[int]],
    seg_lengths: Sequence[Sequence[int]],
) -> "SgDescriptorBatch | _SgDescriptorWindow | None":
    if not isinstance(seg_ptrs, _FlatSgVectors):
        return None
    if not isinstance(seg_lengths, _FlatSgVectors):
        return None
    if seg_ptrs._kind != "pointers" or seg_lengths._kind != "sizes":
        return None
    if seg_ptrs._batch is not seg_lengths._batch:
        return None
    return seg_ptrs._batch




def _env_rank() -> int:
    """Best-effort TP/worker rank for the connector_id label (each rank is its own
    process, so host:pid is already unique; this just adds readable detail)."""
    for k in ("DFKV_TP_RANK", "LOCAL_RANK", "RANK"):
        v = os.environ.get(k)
        if v is not None:
            try:
                return int(v)
            except ValueError:
                pass
    return 0


def _validate_sg_vectors(
    keys: Sequence[bytes],
    seg_ptrs: Sequence[Sequence[int]],
    seg_lengths: Sequence[Sequence[int]],
    operation: str,
) -> None:
    """Reject malformed parallel SG vectors before entering the native ABI."""
    if len(seg_ptrs) != len(keys) or len(seg_lengths) != len(keys):
        raise ValueError(
            f"{operation} requires one descriptor vector per key: "
            f"keys={len(keys)} ptr_vectors={len(seg_ptrs)} "
            f"length_vectors={len(seg_lengths)}"
        )
    prebuilt = _prebuilt_sg_batch(seg_ptrs, seg_lengths)
    if prebuilt is not None:
        if len(prebuilt.counts) != len(keys):
            raise ValueError(
                f"{operation} prebuilt descriptor count differs from keys"
            )
        return
    for i, (ptrs, lengths) in enumerate(
        zip(seg_ptrs, seg_lengths, strict=True)
    ):
        if not ptrs:
            raise ValueError(f"{operation} key {i} has no descriptors")
        if len(ptrs) != len(lengths):
            raise ValueError(
                f"{operation} key {i} descriptor arrays differ: "
                f"ptrs={len(ptrs)} lengths={len(lengths)}"
            )


class DfkvDeviceClient:
    """Thin device-pointer wrapper over libdfkv.so for the vLLM connector."""

    _closed = False

    def __init__(
        self,
        members: str = "",
        key_namespace: bytes = b"",
        lib_path: Optional[str] = None,
        batch_concurrency: int = 0,
        mds_endpoints: str = "",
        mds_group: str = "default",
        mds_poll_ms: int = 3000,
        client_register: bool = True,
        client_id: str = "",
        client_info: str = "",
        client_heartbeat_ms: int = 10000,
        model: str = "",
        cache_role: str = "",
        require_rdma: bool = True,
        tp_rank: Optional[int] = None,
        segment_affinity: bool = False,
    ):
        if not key_namespace:
            raise ValueError("DfkvDeviceClient requires a non-empty key namespace")
        if not members and not mds_endpoints:
            raise ValueError(
                "DfkvDeviceClient needs 'mds_endpoints' (MDS discovery) or "
                "'members' (static list)"
            )
        self._close_lock = threading.Lock()
        # The TP rank labels metrics and names this process's access log:
        # given by the worker; the environment is only a fallback (vLLM sets
        # none of those variables, and every rank used to be rank 0).
        rank = _env_rank() if tp_rank is None else int(tp_rank)
        self._telemetry_acquired = False
        self._hot_config_acquired = False
        self._lib = load_lib(lib_path)
        self._segment_affinity = bool(segment_affinity)
        missing_anchored = bind_anchored(self._lib)
        missing_anchored += dfkv_cabi.bind_anchored_retain(self._lib)
        if self._segment_affinity and missing_anchored:
            raise RuntimeError(
                "segment_affinity_pages requires the complete anchored dfkv "
                "C ABI; missing symbols: " + ", ".join(missing_anchored)
            )
        self._has_retain = dfkv_cabi.bind_retain(self._lib)
        # ABI v2 constructs one fully configured handle: static membership or
        # MDS discovery, batch fan-out, and optional client registration become
        # visible together instead of mutating a partially initialized client.
        self._key_namespace = bytes(key_namespace)
        options = make_client_options_v2(
            self._key_namespace,
            members=members,
            batch_concurrency=batch_concurrency,
            mds_endpoints=mds_endpoints,
            mds_group=mds_group,
            mds_poll_ms=mds_poll_ms,
            register_client=bool(
                client_register and client_id and mds_endpoints),
            client_id=client_id,
            client_info=client_info,
            client_heartbeat_ms=client_heartbeat_ms,
        )
        self._h = self._lib.dfkv_open_v2(ctypes.byref(options))
        if not self._h:
            raise RuntimeError(
                "dfkv_open_v2 failed "
                f"(members={members!r}, mds={mds_endpoints!r})"
            )
        try:
            mode = self._lib.dfkv_transport_mode(self._h)
        except Exception as exc:
            rejected_handle = self._h
            self._h = None
            self._lib.dfkv_close(rejected_handle)
            raise RuntimeError(
                "DfkvDeviceClient requires GPUDirect RDMA transport, but "
                "dfkv_transport_mode failed; set DFKV_RDMA=1 and configure "
                "a usable RDMA device"
            ) from exc
        if require_rdma and mode != b"rdma":
            rejected_handle = self._h
            self._h = None
            self._lib.dfkv_close(rejected_handle)
            raise RuntimeError(
                "DfkvDeviceClient requires GPUDirect RDMA transport "
                f"(dfkv_transport_mode returned {mode!r}); "
                "set DFKV_RDMA=1 and configure a usable RDMA device"
            )
        # Unified fleet metrics pushed over OTLP to the central Collector (off by
        # default; zero cost when DFKV_METRICS_ENABLED is unset). Env-driven so it
        # needs no connector plumbing: set DFKV_METRICS_ENABLED + OTEL_*. Report
        # both the connector package version and the linked libdfkv.so version so
        # the dashboard can spot version skew across the fleet.
        metrics_acquired = tracing_acquired = False
        try:
            metrics_acquired = True
            _push_metrics.configure(
                {}, connector_type=_tcfg.TYPE_VLLM, tp_rank=rank,
                model=model, cache_role=cache_role,
                version=_tcfg.dist_version("dfkv-vllm"),
                native_version=native_version(self._lib))
            # Spans for slow / sampled / failed ops pushed over OTLP /v1/traces.
            tracing_acquired = True
            _push_tracing.configure(
                {}, connector_type=_tcfg.TYPE_VLLM, tp_rank=rank,
                model=model, cache_role=cache_role,
                version=_tcfg.dist_version("dfkv-vllm"),
                native_version=native_version(self._lib))
        except Exception:
            # close() is safe on this partially constructed object and releases
            # both lifecycle references plus the already-open native handle.
            self._telemetry_acquired = metrics_acquired or tracing_acquired
            self.close()
            raise
        self._telemetry_acquired = True
        # Access log: parse the launch baseline (env-driven), then let a control
        # file toggle it at runtime without restarting vLLM (opt-in via
        # DFKV_HOT_CONFIG). See docs/access_log.md -> 运行时热开关.
        _alog.configure({}, tp_rank=rank)
        _acquire_hot_config(rank)
        self._hot_config_acquired = True
        # A sleeping poller must not own the client. Pin it for the entire
        # native snapshot, including any retries to resize the buffer.
        owner = weakref.ref(self)

        def snapshot():
            client = owner()
            if client is None or client._closed:
                return SKIP_SNAPSHOT
            return read_snapshot(client._lib, client._h)

        # DFKV_CLIENT_STATS_POLL_S=0 disables the Prometheus mirror.
        self._stats_poller = None
        try:
            poll_s = float(os.environ.get("DFKV_CLIENT_STATS_POLL_S", 15))
        except (TypeError, ValueError):
            poll_s = 15.0
        if poll_s > 0:
            self._stats_poller = ClientStatsPoller(snapshot, rank, interval_s=poll_s)
            self._stats_poller.start()
        self._peer_lat_poller = None
        try:
            peer_poll_s = float(_tcfg.resolve(
                {}, "peer_latency_poll_s", _tcfg.ENV_PEER_POLL_S, 10.0))
        except (TypeError, ValueError):
            peer_poll_s = 10.0
        self._peer_lat_poller = _push_metrics.start_peer_latency_poller(snapshot, peer_poll_s)

    @property
    def transport_mode(self) -> str:
        return self._lib.dfkv_transport_mode(self._h).decode()

    def max_sg_segs(self) -> int:
        """Return the negotiated payload-SGE width of one native WR window.

        Logical SG object operations may contain more segments; libdfkv splits
        them into ordered windows of at most this width."""
        return int(self._lib.dfkv_max_sg_segs(self._h))

    def validate_block_sizes(self, sizes, *, context: str) -> None:
        """Reject an impossible layout before submitting GPU transfers."""
        if self.transport_mode == "rdma":
            validate_object_sizes(
                get_max_block_bytes(self._lib, self._h), sizes, context=context)

    def register_memory(self, base: int, size: int) -> None:
        """Register a (host or GPU device) region as an RDMA MR. One call per
        contiguous KV-cache storage region; later put/get reference offsets."""
        with access_log("register_memory", lambda: f"base={base:#x}, {size} bytes"):
            rc = self._lib.dfkv_register_memory(self._h, c_void_p(base), c_uint64(size))
            if rc != 0:
                raise RuntimeError(
                    f"dfkv_register_memory(base={base:#x}, size={size}) rc={rc}"
                )

    def _route_key_array(self, keys, route_keys):
        """Marshall optional anchors without allocating on the legacy path."""
        if route_keys is None:
            if getattr(self, "_segment_affinity", False):
                raise RuntimeError(
                    "segment affinity requires an absolute-segment route key "
                    "for every object key"
                )
            return None
        if len(route_keys) != len(keys):
            raise ValueError("route_keys must have one entry per key")
        return dfkv_cabi.make_route_key_array(route_keys)

    def batch_put(
        self, keys: Sequence[bytes], ptrs: Sequence[int], sizes: Sequence[int],
        *, route_keys: Sequence[bytes] | None = None,
    ) -> list:
        """Store ``keys[i]`` from buffer ``ptrs[i]`` (device or host) of
        ``sizes[i]`` bytes. Returns per-key status (``0`` = ok, ``1`` = failed).

        NOTE: the dfkv C ABI's ``dfkv_batch_put`` sets ``out[i]=1`` for SUCCESS
        and ``0`` for failure (matching batch_get/batch_exist, but the OPPOSITE
        of the single ``dfkv_put`` which returns 0=ok). We normalize here to the
        connector's "0 = ok" convention so callers don't have to know this."""
        n = len(keys)
        with _push_metrics.op("put", num_keys=n) as _m, \
                _push_tracing.span("batch_put", n) as _sp, \
                access_log("batch_put", lambda: f"{n} keys, {sum(sizes)} bytes") as r:
            if _m or _sp:
                _nb = sum(sizes)
                _m.bytes = _nb
                _sp.bytes = _nb
            karr, klens, key_owners = make_key_array(keys)
            parr = (c_void_p * n)(*[c_void_p(p) for p in ptrs])
            sarr = (c_uint64 * n)(*sizes)
            out = (c_int * n)()
            routed = self._route_key_array(keys, route_keys)
            if routed is None:
                rc = self._lib.dfkv_batch_put(
                    self._h, karr, klens, parr, sarr, n, out)
            else:
                rarr, rlens, rowners = routed
                rc = self._lib.dfkv_batch_put_anchored(
                    self._h, karr, klens, rarr, rlens, parr, sarr, n, out)
                del rowners
            if rc != 0:
                raise RuntimeError(f"dfkv_batch_put rc={rc}")
            res = [0 if ok == 1 else 1 for ok in out]
            ok_n = res.count(0)
            r.result = f"ok={ok_n}/{n}"
            if _sp:
                _sp.hits = ok_n
            del key_owners
            return res

    def batch_get(
        self, keys: Sequence[bytes], ptrs: Sequence[int], caps: Sequence[int],
        *, route_keys: Sequence[bytes] | None = None,
    ):
        """Load ``keys[i]`` into buffer ``ptrs[i]`` (device or host, capacity
        ``caps[i]``). Returns ``(hits, lengths)``: ``hits[i]`` is 1 on hit, 0 on
        miss; ``lengths[i]`` is the true stored byte length on hit."""
        n = len(keys)
        with _push_metrics.op("get", num_keys=n) as _m, \
                _push_tracing.span("batch_get", n) as _sp, \
                access_log("batch_get_auto", lambda: f"{n} keys") as r:
            karr, klens, key_owners = make_key_array(keys)
            parr = (c_void_p * n)(*[c_void_p(p) for p in ptrs])
            carr = (c_uint64 * n)(*caps)
            out_hit = (c_int * n)()
            out_len = (c_uint64 * n)()
            routed = self._route_key_array(keys, route_keys)
            if routed is None:
                rc = self._lib.dfkv_batch_get_auto(
                    self._h, karr, klens, parr, carr, n, out_hit, out_len
                )
            else:
                rarr, rlens, rowners = routed
                rc = self._lib.dfkv_batch_get_auto_anchored(
                    self._h, karr, klens, rarr, rlens, parr, carr, n,
                    out_hit, out_len,
                )
                del rowners
            if rc != 0:
                raise RuntimeError(f"dfkv_batch_get_auto rc={rc}")
            hits, lens = list(out_hit), list(out_len)
            nhit, nbytes = sum(hits), sum(lens)
            if _m:
                _m.bytes = nbytes
            if _sp:
                _sp.hits = nhit; _sp.bytes = nbytes
            r.result = f"hits={nhit}/{n}, {nbytes} bytes"
            del key_owners
            return hits, lens

    def batch_put_sg(
        self,
        keys: Sequence[bytes],
        seg_ptrs: Sequence[Sequence[int]],
        seg_sizes: Sequence[Sequence[int]],
        *,
        route_keys: Sequence[bytes] | None = None,
    ) -> list:
        """Store each key as the in-order concatenation of its GPU segments.

        Segment vectors may exceed one HCA WR's negotiated SGE limit: libdfkv
        executes ordered bounded WR windows as one logical object operation and
        reports one status per key (``0`` = ok, ``1`` = failed)."""
        _validate_sg_vectors(keys, seg_ptrs, seg_sizes, "batch_put_sg")
        n = len(keys)
        prebuilt = _prebuilt_sg_batch(seg_ptrs, seg_sizes)
        if prebuilt is None:
            num_segments = sum(len(p) for p in seg_ptrs)
            num_bytes = sum(sum(s) for s in seg_sizes)
        else:
            num_segments = prebuilt.num_segments
            num_bytes = prebuilt.total_bytes
        with _push_metrics.op("put", num_keys=n) as _m, \
                _push_tracing.span("batch_put_sg", n) as _sp, \
                access_log(
                    "batch_put_sg",
                    lambda: f"{n} keys, {num_segments} segments, {num_bytes} bytes",
                ) as r:
            if _m:
                _m.bytes = num_bytes
            if _sp:
                _sp.bytes = num_bytes
                _sp.attrs = {"dfkv.sg_segments": num_segments}
            karr, klens, key_owners = make_key_array(keys)
            if prebuilt is None:
                # Legacy callers keep their existing nested-Sequence API.
                inner_p = [
                    (c_void_p * len(p))(*[c_void_p(x) for x in p])
                    for p in seg_ptrs
                ]
                inner_s = [(c_uint64 * len(s))(*s) for s in seg_sizes]
                parr = (ctypes.POINTER(c_void_p) * n)(
                    *[
                        ctypes.cast(a, ctypes.POINTER(c_void_p))
                        for a in inner_p
                    ]
                )
                sarr = (ctypes.POINTER(c_uint64) * n)(
                    *[
                        ctypes.cast(a, ctypes.POINTER(c_uint64))
                        for a in inner_s
                    ]
                )
                narr = (c_int * n)(*[len(p) for p in seg_ptrs])
            else:
                parr = prebuilt._pointer_vectors
                sarr = prebuilt._size_vectors
                narr = prebuilt._count_array
            out = (c_int * n)()
            routed = self._route_key_array(keys, route_keys)
            if routed is None:
                rc = self._lib.dfkv_batch_put_sg(
                    self._h, karr, klens, parr, sarr, narr, n, out)
            else:
                rarr, rlens, rowners = routed
                rc = self._lib.dfkv_batch_put_sg_anchored(
                    self._h, karr, klens, rarr, rlens, parr, sarr, narr,
                    n, out,
                )
                del rowners
            if rc != 0:
                raise RuntimeError(f"dfkv_batch_put_sg rc={rc}")
            res = [0 if ok == 1 else 1 for ok in out]
            ok_n = res.count(0)
            r.result = f"ok={ok_n}/{n}"
            if _sp:
                _sp.hits = ok_n
            del key_owners
            return res

    def batch_get_auto_sg(
        self,
        keys: Sequence[bytes],
        seg_ptrs: Sequence[Sequence[int]],
        seg_caps: Sequence[Sequence[int]],
        *,
        route_keys: Sequence[bytes] | None = None,
    ):
        """Scatter each stored object in order across its destination segments.

        Segment vectors may exceed one HCA WR's negotiated SGE limit; libdfkv
        completes all bounded WR windows before returning the per-object
        ``(hits, lengths)`` result."""
        _validate_sg_vectors(keys, seg_ptrs, seg_caps, "batch_get_auto_sg")
        n = len(keys)
        prebuilt = _prebuilt_sg_batch(seg_ptrs, seg_caps)
        num_segments = (
            prebuilt.num_segments
            if prebuilt is not None
            else sum(len(p) for p in seg_ptrs)
        )
        with _push_metrics.op("get", num_keys=n) as _m, \
                _push_tracing.span("batch_get_auto_sg", n) as _sp, \
                access_log(
                    "batch_get_auto_sg",
                    lambda: f"{n} keys, {num_segments} segments",
                ) as r:
            if _sp:
                _sp.attrs = {"dfkv.sg_segments": num_segments}
            karr, klens, key_owners = make_key_array(keys)
            if prebuilt is None:
                inner_p = [
                    (c_void_p * len(p))(*[c_void_p(x) for x in p])
                    for p in seg_ptrs
                ]
                inner_c = [(c_uint64 * len(c))(*c) for c in seg_caps]
                parr = (ctypes.POINTER(c_void_p) * n)(
                    *[
                        ctypes.cast(a, ctypes.POINTER(c_void_p))
                        for a in inner_p
                    ]
                )
                carr = (ctypes.POINTER(c_uint64) * n)(
                    *[
                        ctypes.cast(a, ctypes.POINTER(c_uint64))
                        for a in inner_c
                    ]
                )
                narr = (c_int * n)(*[len(p) for p in seg_ptrs])
            else:
                parr = prebuilt._pointer_vectors
                carr = prebuilt._size_vectors
                narr = prebuilt._count_array
            out_hit = (c_int * n)()
            out_len = (c_uint64 * n)()
            routed = self._route_key_array(keys, route_keys)
            if routed is None:
                rc = self._lib.dfkv_batch_get_auto_sg(
                    self._h, karr, klens, parr, carr, narr, n,
                    out_hit, out_len,
                )
            else:
                rarr, rlens, rowners = routed
                rc = self._lib.dfkv_batch_get_auto_sg_anchored(
                    self._h, karr, klens, rarr, rlens, parr, carr, narr,
                    n, out_hit, out_len,
                )
                del rowners
            if rc != 0:
                raise RuntimeError(f"dfkv_batch_get_auto_sg rc={rc}")
            hits, lens = list(out_hit), list(out_len)
            nhit, nbytes = sum(hits), sum(lens)
            if _m:
                _m.bytes = nbytes
            if _sp:
                _sp.hits = nhit; _sp.bytes = nbytes
            r.result = f"hits={nhit}/{n}, {nbytes} bytes"
            del key_owners
            return hits, lens

    def batch_exist(self, keys: Sequence[bytes], *,
                    route_keys: Sequence[bytes] | None = None) -> list:
        """Return ``[1|0]`` per key (1 = present in the cache)."""
        n = len(keys)
        with _push_metrics.op("exist", num_keys=n), \
                _push_tracing.span("batch_exist", n) as _sp, \
                access_log("batch_exist", lambda: f"{n} keys") as r:
            karr, klens, key_owners = make_key_array(keys)
            out = (c_int * n)()
            routed = self._route_key_array(keys, route_keys)
            if routed is None:
                rc = self._lib.dfkv_batch_exist(
                    self._h, karr, klens, n, out)
            else:
                rarr, rlens, rowners = routed
                rc = self._lib.dfkv_batch_exist_anchored(
                    self._h, karr, klens, rarr, rlens, n, out)
                del rowners
            if rc != 0:
                raise RuntimeError(f"dfkv_batch_exist rc={rc}")
            res = list(out)
            present = res.count(1)
            r.result = f"present={present}/{n}"
            if _sp:
                _sp.hits = present
            del key_owners
            return res

    def supports_remove(self) -> bool:
        """True iff the loaded libdfkv.so has the remove RPC."""
        return hasattr(self._lib, "dfkv_batch_remove")

    def batch_remove(self, keys: Sequence[bytes], *,
                     route_keys: Sequence[bytes] | None = None) -> list:
        """Remove ``keys``; ``[1|0]`` per key (1 = removed)."""
        n = len(keys)
        with access_log("batch_remove", lambda: f"{n} keys") as r:
            karr, klens, key_owners = make_key_array(keys)
            out = (c_int * n)()
            routed = self._route_key_array(keys, route_keys)
            if routed is None:
                rc = self._lib.dfkv_batch_remove(
                    self._h, karr, klens, n, out)
            else:
                rarr, rlens, rowners = routed
                rc = self._lib.dfkv_batch_remove_anchored(
                    self._h, karr, klens, rarr, rlens, n, out)
                del rowners
            if rc != 0:
                raise RuntimeError(f"dfkv_batch_remove rc={rc}")
            res = list(out)
            r.result = f"removed={res.count(1)}/{n}"
            del key_owners
            return res

    # ---- Retention (kRetain) ----
    @property
    def supports_retain(self) -> bool:
        return self._has_retain

    def batch_retain(self, keys: Sequence[bytes], ttl_s: int, mode: int,
                     *, flags: int = 0, min_refresh_ms: int = 0,
                     route_keys: Sequence[bytes] | None = None) -> list:
        """Return one DFKV_RET_* code per key.

        REFRESH doubles as an existence check (hit iff the code is in
        ``RETAIN_HIT_CODES``). With an older libdfkv, REFRESH degrades to
        ``batch_exist`` and SET reports unsupported. Affinity retains the same
        route keys across that existence fallback.
        """
        n = len(keys)
        if n == 0:
            return []
        if route_keys is not None and len(route_keys) != n:
            raise ValueError("route_keys must have one entry per key")
        if getattr(self, "_segment_affinity", False) and route_keys is None:
            raise RuntimeError("segment affinity requires route_keys")
        if not self._has_retain:
            if mode == dfkv_cabi.DFKV_RETAIN_REFRESH:
                if route_keys is None:
                    exists = self.batch_exist(keys)
                else:
                    exists = self.batch_exist(keys, route_keys=route_keys)
                return [dfkv_cabi.DFKV_RET_HIT_UNPROTECTED if e else
                        dfkv_cabi.DFKV_RET_MISS for e in exists]
            return [dfkv_cabi.DFKV_RET_UNSUPPORTED] * n
        op = "retain_refresh" if mode == dfkv_cabi.DFKV_RETAIN_REFRESH \
            else "retain_set"
        with _push_metrics.op("exist" if op == "retain_refresh" else op,
                              num_keys=n), \
                _push_tracing.span(op, n) as _sp, \
                access_log(op, lambda: f"{n} keys ttl={ttl_s}") as r:
            res = dfkv_cabi.call_batch_retain(
                self._lib, self._h, keys, ttl_s, mode, flags=flags,
                min_refresh_ms=min_refresh_ms, route_keys=route_keys)
            hits = sum(1 for c in res if c in dfkv_cabi.RETAIN_HIT_CODES)
            r.result = f"hits={hits}/{n}"
            if _sp:
                _sp.hits = hits
            return res

    def retain_limits(self) -> tuple:
        """``(supported, max_ttl_s)`` for the whole ring."""
        if not self._has_retain:
            return 0, 0
        return dfkv_cabi.call_retain_limits(self._lib, self._h)

    def retain_precheck(self, keys: Sequence[bytes],
                        min_headroom_pct: int = 0, *,
                        route_keys: Sequence[bytes] | None = None) -> bool:
        if getattr(self, "_segment_affinity", False) and route_keys is None:
            raise RuntimeError("segment affinity requires route_keys")
        if not self._has_retain:
            return False
        return dfkv_cabi.call_retain_precheck(
            self._lib, self._h, keys, min_headroom_pct,
            route_keys=route_keys)

    def close(self) -> None:
        """After foreground I/O drains, stop both readers before freeing the handle."""
        if sys.is_finalizing():
            # Daemon threads suspended in native code may never return.
            return
        with self._close_lock:
            if self._closed:
                return
            self._closed = True

        pollers = [p for p in (getattr(self, "_stats_poller", None),
                               getattr(self, "_peer_lat_poller", None)) if p is not None]
        for poller in pollers:
            poller.request_stop()
        defer = False
        for poller in pollers:
            if poller.is_current_thread():
                defer = True
            elif not poller.stop():
                # The two-second timeout only warns. Never free a busy handle.
                if not poller.stop(timeout=None):
                    raise RuntimeError("vLLM snapshot worker did not exit")
        if defer:
            # The last reference can disappear inside a snapshot callback.
            worker = cast(ClientWorker, threading.current_thread())
            worker.on_exit = self._finish_close
        else:
            self._finish_close()

    def _finish_close(self) -> None:
        self._stats_poller = self._peer_lat_poller = None
        handle, self._h = getattr(self, "_h", None), None
        try:
            if handle:
                with access_log("close", lambda: ""):
                    self._lib.dfkv_close(handle)
        finally:
            if getattr(self, "_telemetry_acquired", False):
                self._telemetry_acquired = False
                _release_auxiliary("metrics", _push_metrics.release)
                _release_auxiliary("tracing", _push_tracing.release)
            if getattr(self, "_hot_config_acquired", False):
                self._hot_config_acquired = False
                _release_auxiliary("hot config", _release_hot_config)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
