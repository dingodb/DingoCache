"""HiCache connector I/O contracts that must hold without SGLang or a GPU.

Pure Python: no libdfkv, server, torch or numpy. A fake native client stands
in for libdfkv and small stubs for the SGLang pools the connector is handed.
"""

import contextlib
import ctypes
import gc
import os
import subprocess
import sys
import threading
import time
import types
import unittest
import unittest.mock
import weakref

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "integration", "hicache"))

import dfkv_hicache  # noqa: E402
from dfkv_common import shard_key  # noqa: E402
from sglang.srt.mem_cache.hicache_storage import (  # noqa: E402
    HiCacheStorageConfig, PoolTransfer)


class _HostPool:
    """A host pool with a physical layout: one buffer per page object."""

    def __init__(self, components=1, nbytes=64):
        self.components = components
        self.nbytes = nbytes

    def get_page_buffer_meta(self, indices):
        n = len(indices) * self.components  # one index per page here
        return ([0x1000] * n, [self.nbytes] * n)


class _FakeLib:
    """What these tests need of libdfkv: the SG width and a host batch GET."""

    def __init__(self, hit=True):
        self.hit = hit
        self.gets = 0

    def dfkv_max_sg_segs(self, _handle):
        return 4

    def dfkv_close(self, _handle):
        pass

    def dfkv_batch_get(self, _handle, _keys, _lens, _ptrs, _sizes, n, out):
        self.gets += 1
        for i in range(n):
            out[i] = 1 if self.hit else 0
        return 0


def _plugin(**attrs):
    """A DfkvHiCache with only what a unit needs (no client opened)."""
    st = object.__new__(dfkv_hicache.DfkvHiCache)
    st._renew_lock = threading.Lock()
    st.model = "m"
    st.tp_rank = 0
    st.tp_size = 1
    st.is_mla = True
    st.pp_rank = 0
    st.pp_size = 1
    st.enable_pp = False
    st.pcp_size = 1
    st.pcp_rank = 0
    st.dcp_size = 1
    st.dcp_rank = 0
    st._mla_replica_writer = True
    st._device_direct_requested = False
    st._device_registration_failed = False
    st._pool_component_names = {}
    st._pool_replicated = {}
    st._has_retain = False
    st._alog_tag = "r0"
    st._metrics = dfkv_hicache._Metrics(0)
    st._lib = _FakeLib()
    st._h = 1
    st.mem_pool_host = _HostPool()
    st._log_exist_probe = lambda *a, **k: None
    for name, value in attrs.items():
        setattr(st, name, value)
    return st


class _Tensor:
    def __init__(self, ptr):
        self.ptr = ptr

    def data_ptr(self):
        return self.ptr

    def element_size(self):
        return 1

    def numel(self):
        return 4096


class _MlaDevicePool:
    """A layer-first MLA device pool, as the test device_page_meta reads it."""

    def __init__(self, layers, page_size=2, kv_cache_dim=8,
                 dtype="torch.float8_e4m3fn"):
        self.page_size = page_size
        self.kv_cache_dim = kv_cache_dim
        self.dtype = dtype
        self.kv_buffer = [_Tensor(0x100000 * (i + 1)) for i in range(layers)]


class _FakeTorch:
    """torch as the GPU fence uses it: a per-thread current CUDA device
    (0 in a thread that never set one, as in CUDA), torch.cuda.device()
    and a synchronize that records which device it ordered."""

    def __init__(self, available=True):
        fake = self
        self.local = threading.local()
        self.synchronized = []

        class _Device:
            def __init__(self, index):
                if not available:
                    raise RuntimeError("Torch not compiled with CUDA enabled")
                self.index = index

            def __enter__(self):
                self.saved = fake.current()
                fake.local.device = self.index

            def __exit__(self, *exc):
                fake.local.device = self.saved

        self.cuda = types.SimpleNamespace(
            is_available=lambda: available,
            current_device=self.current,
            device=_Device,
            synchronize=lambda device=None: self.synchronized.append(
                self.current() if device is None else device))

    def current(self):
        return getattr(self.local, "device", 0)


class _GpuTensor(_Tensor):
    def __init__(self, ptr, index, device_type="cuda"):
        super().__init__(ptr)
        self.device = types.SimpleNamespace(type=device_type, index=index)


class _Store:
    """The keys that exist in the cache, as the existence probe sees them."""

    def __init__(self, plugin):
        self.present = set()
        self.probes = []
        plugin._batch_exist_flat = self.exist

    def exist(self, subkeys, renew=True):
        self.probes.append(list(subkeys))
        return [sk in self.present for sk in subkeys]


class DeviceDirectHostGet(unittest.TestCase):
    """batch_get_v1 while primary KV is stored device-direct.

    It cannot load device-direct objects into a host buffer, so every page
    is a miss and the buffer is left as it was. It used to answer
    "retrieved" for every page, then "present" for stored pages; either way
    a caller reading the host buffer next would take whatever it held as KV.
    """

    def _device_direct(self, **attrs):
        st = _plugin(mem_pool_device=object(), _device_direct_requested=True,
                     **attrs)
        return st, _Store(st)

    def test_stored_pages_are_a_miss_and_nothing_is_loaded(self):
        st, store = self._device_direct()
        store.present.update(st._stored_keys("kv", "present"))
        with self.assertLogs(dfkv_hicache._log, "WARNING"):
            self.assertEqual(
                st.batch_get_v1(["present", "missing"], [0, 1]),
                [False, False])
        self.assertEqual(st._lib.gets, 0, "nothing is read into the host pool")
        self.assertEqual(store.probes, [], "no presence probe either")

    def test_warned_once(self):
        st, _store = self._device_direct()
        with self.assertLogs(dfkv_hicache._log, "WARNING") as logs:
            st.batch_get_v1(["a"], [0])
            st.batch_get_v1(["b"], [0])
        self.assertEqual(len(logs.output), 1)

    def test_every_stored_group_of_a_page_must_exist(self):
        # The device form's presence is what batch_exists reports.
        st, store = self._device_direct(_sg_chunks={"kv": 2})
        groups = st._stored_keys("kv", "page")
        self.assertEqual(len(groups), 2)
        store.present.add(groups[0])
        self.assertEqual(st.batch_exists(["page"]), 0)
        store.present.add(groups[1])
        self.assertEqual(st.batch_exists(["page"]), 1)

    def test_empty_request(self):
        st, _store = self._device_direct()
        self.assertEqual(st.batch_get_v1([], []), [])


class DeviceDirectGroupsBeforeTheFirstTransfer(unittest.TestCase):
    """A process that has not moved a page yet (it reads what other
    instances wrote) must still address every SG group of a page."""

    def _registered(self, pool):
        st = _plugin(_device_direct_requested=True, _registered_regions=set())
        st.register_memory = lambda base, size: True
        st.register_mem_pool_device(pool)
        return st, _Store(st)

    def test_registration_records_the_group_count(self):
        st, store = self._registered(_MlaDevicePool(layers=6))
        groups = st._stored_keys("kv", "page")
        self.assertEqual(len(groups), 2, "6 layers in groups of 4")
        store.present.add(groups[0])
        self.assertEqual(st.batch_exists(["page"]), 0)
        store.present.add(groups[1])
        self.assertEqual(st.batch_exists(["page"]), 1)
        self.assertEqual(store.probes[-1], groups)

    def test_unknown_count_keeps_group_zero(self):
        pool = _MlaDevicePool(layers=6)
        pool.page_size = "not a size"   # the metadata call cannot be made
        with self.assertLogs(dfkv_hicache._log, "WARNING"):
            st, _store = self._registered(pool)
        self.assertEqual(st._stored_keys("kv", "page"),
                         [st._sg_group_key(sk, 0) for sk in st._keys("page")])


class GpuLoadFenceDevice(unittest.TestCase):
    """The fence after a device-direct read orders the GPU the bytes landed
    on, not the calling thread's current device. SGLang's storage threads
    never set a device, so on a rank whose GPU is not 0 the fence used to
    synchronize GPU 0."""

    def _read_from_storage_thread(self, pool, register_on=0, fence="1",
                                  available=True):
        torch = _FakeTorch(available)
        seen = {}
        st = _plugin(_registered_regions=set())
        st.register_memory = lambda base, size: True

        def native_get(_h, _k, _l, _p, _c, _n, n, out_hit, out_len):
            seen["native"] = torch.current()   # the native dedup fence's device
            for i in range(n):
                out_hit[i] = 1
                out_len[i] = 96
            return 0

        st._lib.dfkv_batch_get_auto_sg = native_get
        with unittest.mock.patch.dict(sys.modules, {"torch": torch}), \
                unittest.mock.patch.dict(os.environ,
                                         {"DFKV_GPU_LOAD_FENCE": fence}):
            torch.local.device = register_on   # the rank's own thread
            st.register_mem_pool_device(pool)
            result = {}
            reader = threading.Thread(target=lambda: result.update(
                got=st.batch_get_v1_device(["p"], [0, 1])))
            reader.start()
            reader.join(5)
        self.assertIn("got", result, "the read raised")
        return result["got"], torch.synchronized, seen["native"]

    def test_fence_orders_the_destination_gpu(self):
        pool = _MlaDevicePool(layers=6)
        pool.kv_buffer = [_GpuTensor(0x100000 * (i + 1), 3) for i in range(6)]
        got, synchronized, native = self._read_from_storage_thread(pool)
        self.assertEqual(got, [True])
        self.assertEqual(synchronized, [3])
        self.assertEqual(native, 3, "the native read runs on that GPU too")

    def test_device_scope_does_not_depend_on_the_fence(self):
        # DFKV_GPU_LOAD_FENCE=0 turns the synchronizes off, not the device
        # the read runs on (the native dedup fence has its own switch).
        pool = _MlaDevicePool(layers=6)
        pool.kv_buffer = [_GpuTensor(0x100000 * (i + 1), 3) for i in range(6)]
        got, synchronized, native = self._read_from_storage_thread(
            pool, fence="0")
        self.assertEqual((got, synchronized, native), ([True], [], 3))

    def test_non_cuda_buffers_do_not_enter_a_cuda_device(self):
        # A device-direct pool on another accelerator: its device index is
        # not a CUDA device, and without CUDA no CUDA scope is entered.
        pool = _MlaDevicePool(layers=6)
        pool.kv_buffer = [_GpuTensor(0x100000 * (i + 1), 0, "npu")
                          for i in range(6)]
        got, synchronized, native = self._read_from_storage_thread(
            pool, available=False)
        self.assertEqual((got, synchronized, native), ([True], [], 0))

    def test_without_device_on_the_buffers_the_registering_thread_says(self):
        got, synchronized, native = self._read_from_storage_thread(
            _MlaDevicePool(layers=6), register_on=5)
        self.assertEqual((got, synchronized, native), ([True], [5], 5))


class _SingleObjectPool:
    """A host side pool with one object per page (one buffer)."""

    page_size = 4

    def get_page_buffer_meta(self, indices):
        n = max(1, len(list(indices)) // self.page_size)
        return [0x1000] * n, [256] * n


class SingleObjectSidePool(unittest.TestCase):
    """One object per page means TP-replicated only for an MLA model. An MHA
    model's single-buffer side pool (the sparse index-K pool splits its heads
    over TP) holds each rank's own heads; under one replicated key every rank
    overwrote the others and read another rank's heads back."""

    def _keys(self, is_mla, tp_rank):
        st = _plugin(is_mla=is_mla, tp_size=2, tp_rank=tp_rank,
                     _mla_replica_writer=tp_rank == 0)
        st._validate_pool_object_sizes = lambda sizes, context: None
        st._register_pool_buffers = lambda pool: 0
        st.register_mem_host_pool_v2(_SingleObjectPool(), "indexer")
        return st, st._pool_keys("indexer", "page")

    def test_mha_single_object_pool_is_per_rank(self):
        r0, k0 = self._keys(is_mla=False, tp_rank=0)
        r1, k1 = self._keys(is_mla=False, tp_rank=1)
        self.assertFalse(r0._pool_is_replicated("indexer"))
        self.assertNotEqual(k0, k1)
        self.assertTrue(r0._rank_writes_pool("indexer"))
        self.assertTrue(r1._rank_writes_pool("indexer"))

    def test_mla_single_object_pool_stays_replicated(self):
        r0, k0 = self._keys(is_mla=True, tp_rank=0)
        r1, k1 = self._keys(is_mla=True, tp_rank=1)
        self.assertTrue(r0._pool_is_replicated("indexer"))
        self.assertEqual(k0, k1)
        self.assertTrue(r0._rank_writes_pool("indexer"))
        self.assertFalse(r1._rank_writes_pool("indexer"), "one writer")


class DcpWriterElection(unittest.TestCase):
    """MLA under DCP elects the attention-TP rank d as the writer of DCP
    shard d. Correct only under SGLang's rank mapping; under another one
    some shards had no writer, and were silently never stored."""

    writer = staticmethod(dfkv_hicache._is_mla_replica_writer)

    @staticmethod
    def _sglang_ranks(tp_size, dcp_size, attn_tp_size):
        # runtime_context: dcp_rank = tp_rank % dcp_size (contiguous DCP
        # slices of the TP group); attn_tp_rank = tp_rank % attn_tp_size.
        for tp_rank in range(tp_size):
            yield (tp_rank, tp_rank // attn_tp_size, tp_rank % attn_tp_size,
                   tp_rank % dcp_size)

    def test_one_writer_per_shard_and_attention_group(self):
        for tp_size, dcp_size, attn_tp_size in (
                (8, 2, 8), (8, 4, 8), (8, 8, 8), (8, 2, 4), (16, 4, 8)):
            writers = {}
            for tp_rank, group, attn_rank, dcp_rank in self._sglang_ranks(
                    tp_size, dcp_size, attn_tp_size):
                if self.writer(True, tp_rank, attn_rank, dcp_size, dcp_rank):
                    writers.setdefault((group, dcp_rank), []).append(tp_rank)
            groups = tp_size // attn_tp_size
            self.assertEqual(
                sorted(writers), [(g, d) for g in range(groups)
                                  for d in range(dcp_size)],
                (tp_size, dcp_size, attn_tp_size))
            self.assertTrue(all(len(w) == 1 for w in writers.values()))

    def test_another_rank_mapping_is_refused(self):
        # Blocked mapping (dcp_rank = attn_tp_rank // 4 for tp 8, dcp 2):
        # shard 1 would be elected nowhere.
        with self.assertRaisesRegex(RuntimeError, "dcp_rank"):
            self.writer(True, 4, 4, 2, 1)
        with self.assertRaisesRegex(RuntimeError, "dcp_rank"):
            self.writer(True, 1, 1, 2, 0)

    def test_non_mla_and_no_dcp_are_unchanged(self):
        self.assertTrue(self.writer(False, 4, 4, 2, 1))
        self.assertTrue(self.writer(True, 0, 0, 1, 0))
        self.assertFalse(self.writer(True, 3, 3, 1, 0))


class _SidecarDevicePool:
    page_size = 4

    def __init__(self):
        self.index_k_with_scale_buffer = [_Tensor(0x200000), _Tensor(0x300000)]


class DeviceSidecarComponents(unittest.TestCase):
    """A device sidecar is TP-replicated only for an MLA model, and does not
    overwrite what its host pool of the same name registered."""

    def _plugin(self, is_mla, tp_rank=0):
        st = _plugin(is_mla=is_mla, tp_size=2, tp_rank=tp_rank,
                     _mla_replica_writer=tp_rank == 0,
                     _registered_regions=set())
        st.register_memory = lambda base, size: True
        st._validate_pool_object_sizes = lambda sizes, context: None
        st._register_pool_buffers = lambda pool: 0
        return st

    def test_non_mla_device_sidecar_is_per_rank(self):
        keys = []
        for rank in (0, 1):
            st = self._plugin(is_mla=False, tp_rank=rank)
            st.register_mem_pool_device_sidecar("indexer", _SidecarDevicePool())
            self.assertFalse(st._pool_is_replicated("indexer"))
            keys.append(st._pool_keys("indexer", "page", True))
        self.assertNotEqual(keys[0], keys[1])

    def test_mla_device_sidecar_stays_replicated(self):
        st = self._plugin(is_mla=True)
        st.register_mem_pool_device_sidecar("indexer", _SidecarDevicePool())
        self.assertTrue(st._pool_is_replicated("indexer"))

    def test_host_registration_is_not_overwritten(self):
        st = self._plugin(is_mla=False)
        st.register_mem_host_pool_v2(_SingleObjectPool(), "indexer")
        st.register_mem_pool_device_sidecar("indexer", _SidecarDevicePool())
        self.assertFalse(st._pool_is_replicated("indexer"))
        self.assertEqual(st._pool_components("indexer"), ("all",))

    def test_disagreeing_registrations_are_refused(self):
        st = self._plugin(is_mla=True)
        st._pool_component_names = {"indexer": ("l000", "l001")}
        st._pool_replicated = {"indexer": False}
        with self.assertRaisesRegex(RuntimeError, "host pool registered"):
            st.register_mem_pool_device_sidecar("indexer", _SidecarDevicePool())


class DeviceDirectState(unittest.TestCase):
    """Which key form is in use is explicit, not "a device pool exists"."""

    def test_registered_pool_without_bypass_keeps_the_host_form(self):
        # SGLang may register the device pool without using the bypass. The
        # host path then writes bare keys; probes and reads must use them.
        st = _plugin(mem_pool_device=object())
        store = _Store(st)
        self.assertFalse(st._device_direct_active())
        bare = st._keys("page")
        self.assertEqual(st._stored_keys("kv", "page"), bare)
        store.present.update(bare)
        self.assertEqual(st.batch_exists(["page"]), 1)
        self.assertEqual(store.probes[-1], bare)
        self.assertEqual(st.batch_get_v1(["page"], [0]), [True])
        self.assertEqual(st._lib.gets, 1, "served by the host read")

    def test_host_read_failure_is_a_miss(self):
        st = _plugin(mem_pool_device=object(), _lib=_FakeLib(hit=False))
        self.assertEqual(st.batch_get_v1(["page"], [0]), [False])

    def test_requested_bypass_selects_the_device_form(self):
        st = _plugin(mem_pool_device=object(), _device_direct_requested=True)
        store = _Store(st)
        self.assertTrue(st._device_direct_active())
        group0 = [st._sg_group_key(sk, 0) for sk in st._keys("page")]
        self.assertEqual(st._stored_keys("kv", "page"), group0)
        st.batch_exists(["page"])
        self.assertEqual(store.probes[-1], group0)

    def test_a_device_transfer_selects_the_device_form(self):
        # Bypass not requested, but SGLang moves primary KV device-direct:
        # from then on the stored form is the SG one, with every group.
        st = _plugin(mem_pool_device=_MlaDevicePool(layers=6))
        store = _Store(st)
        st._batch_get_sg = lambda sks, sp, sc: (
            [1] * len(sks), [sum(c) for c in sc])
        self.assertFalse(st._device_direct_active())
        self.assertEqual(st.batch_get_v1_device(["page"], [0, 1]), [True])
        self.assertTrue(st._device_direct_active())
        groups = st._stored_keys("kv", "page")
        self.assertEqual(len(groups), 2, "6 layers in groups of 4")
        store.present.add(groups[0])
        self.assertEqual(st.batch_exists(["page"]), 0)
        store.present.add(groups[1])
        self.assertEqual(st.batch_exists(["page"]), 1)

    def test_no_device_form_without_a_pool_or_after_failed_registration(self):
        self.assertFalse(
            _plugin(_device_direct_requested=True)._device_direct_active())
        st = _plugin(mem_pool_device=object(), _device_direct_requested=True,
                     _device_registration_failed=True)
        self.assertFalse(st._device_direct_active())


class ExistsV2Window(unittest.TestCase):
    """batch_exists_v2 reports a prefix every pool can serve. Each side
    pool's boundary used to be taken on its own and the minimum returned,
    which can be a length where a TRAILING_PAGES window is incomplete."""

    PAGES = [f"p{i}" for i in range(10)]

    def _plugin(self, present):
        st = _plugin(_pool_component_names={"swa": ("all",), "dsa": ("all",)},
                     _pool_replicated={"swa": False, "dsa": False},
                     _metrics=types.SimpleNamespace(
                         on_exists_v2=lambda **k: None,
                         on_exists=lambda **k: None))
        st._batch_exist_flat = (
            lambda sks, renew=True: [present(sk) for sk in sks])
        return st

    def _present(self, dsa_missing, swa_pages):
        def present(sk):
            for i, page in enumerate(self.PAGES):
                if page.encode() not in sk:
                    continue
                if b"dsa" in sk:
                    return i not in dsa_missing
                if b"swa" in sk:
                    return i in swa_pages
                return True     # primary KV
            raise AssertionError(sk)
        return present

    def _transfers(self):
        from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy
        return [PoolTransfer("dsa", keys=self.PAGES),
                PoolTransfer("swa", keys=self.PAGES[-1:],
                             hit_policy=PoolHitPolicy.TRAILING_PAGES)]

    def test_prefix_satisfies_the_trailing_window(self):
        # dsa page 7 evicted: prefixes 1..6 complete. The swa state exists
        # only at pages 4 and 10. 6 has no window; 4 is the longest usable.
        st = self._plugin(self._present(dsa_missing={6}, swa_pages={3, 9}))
        res = st.batch_exists_v2(self.PAGES, self._transfers())
        self.assertEqual(res.kv_hit_pages, 4)

    def test_no_common_prefix_is_a_miss(self):
        st = self._plugin(self._present(dsa_missing={6}, swa_pages={9}))
        self.assertEqual(
            st.batch_exists_v2(self.PAGES, self._transfers()).kv_hit_pages, 0)

    def test_kv_and_side_pools_are_probed_in_one_round_trip(self):
        # One native existence call for the KV keys and every side pool's
        # keys of every page; without retention nothing else.
        st = self._plugin(self._present(dsa_missing=set(), swa_pages={9}))
        calls = []
        probe = st._batch_exist_flat
        st._batch_exist_flat = (
            lambda sks, renew=True: calls.append((len(sks), renew))
            or probe(sks))
        res = st.batch_exists_v2(self.PAGES, self._transfers())
        self.assertEqual(res.kv_hit_pages, 10)
        self.assertEqual(calls, [(30, False)])

    def test_pools_after_an_empty_prefix_get_no_verdict_and_no_renewal(self):
        # dsa leaves no usable prefix (page 1 missing): the reference stops
        # there and swa gets no verdict. The probe does not renew; the
        # REFRESH after it covers the KV and the judged dsa, not swa.
        present = self._present(dsa_missing={0}, swa_pages=set(range(10)))
        st = self._plugin(present)
        st._has_retain = True
        probes = []
        st._batch_exist_flat = lambda sks, renew=True: (
            probes.append((renew, list(sks))) or [present(sk) for sk in sks])
        res = st.batch_exists_v2(self.PAGES, self._transfers())
        st._renew_q.join()  # the renewal runs in the background
        self.assertEqual(res.kv_hit_pages, 0)
        self.assertNotIn("swa", res.extra_pool_hit_pages)
        self.assertNotIn("dsa", res.extra_pool_hit_pages)
        self.assertEqual([renew for renew, _ in probes], [False, True])
        probed, renewed = probes[0][1], probes[1][1]
        self.assertTrue(any(b"swa" in sk for sk in probed), "swa probed")
        self.assertEqual(len(renewed), 19)  # 10 KV + dsa pages 2..10
        self.assertFalse(any(b"swa" in sk for sk in renewed), "swa not renewed")

    def test_renewal_covers_the_kv_prefix_of_judged_pools_only(self):
        # KV present on pages 1..6 and 8..10: the KV found on every queried
        # page is renewed, as batch_exists does; dsa (judged) over the KV
        # prefix 1..6 only, swa over its present pages within it.
        missing = {6}

        def present(sk):
            for i, page in enumerate(self.PAGES):
                if page.encode() in sk:
                    if b"swa" in sk:
                        return i in {3, 9}
                    return b"dsa" in sk or i not in missing
            raise AssertionError(sk)
        st = self._plugin(present)
        st._has_retain = True
        probes = []
        st._batch_exist_flat = lambda sks, renew=True: (
            probes.append((renew, list(sks))) or [present(sk) for sk in sks])
        res = st.batch_exists_v2(self.PAGES, self._transfers())
        st._renew_q.join()  # the renewal runs in the background
        self.assertEqual(res.kv_hit_pages, 4)
        self.assertEqual([renew for renew, _ in probes], [False, True])
        renewed = probes[1][1]
        kv = [sk for sk in renewed if b"dsa" not in sk and b"swa" not in sk]
        self.assertEqual(len(kv), 9)
        self.assertEqual(len([sk for sk in renewed if b"dsa" in sk]), 6)
        self.assertEqual(len([sk for sk in renewed if b"swa" in sk]), 1)

    def test_a_full_miss_renews_nothing(self):
        st = self._plugin(lambda sk: False)
        st._has_retain = True
        renews = []
        st._batch_exist_flat = lambda sks, renew=True: (
            renews.append(renew) or [False] * len(sks))
        self.assertEqual(
            st.batch_exists_v2(self.PAGES, self._transfers()).kv_hit_pages, 0)
        self.assertEqual(renews, [False])

    def test_restorable_lengths_are_reported_when_sglang_has_the_field(self):
        import dataclasses

        @dataclasses.dataclass
        class WithRestorable:
            kv_hit_pages: int
            extra_pool_hit_pages: dict
            restorable_prefix_pages: list = None

        import sglang.srt.mem_cache.hicache_storage as hs
        st = self._plugin(self._present(dsa_missing=set(), swa_pages={3, 9}))
        with unittest.mock.patch.object(hs, "PoolTransferResult", WithRestorable):
            res = st.batch_exists_v2(self.PAGES, self._transfers())
        self.assertEqual(res.kv_hit_pages, 10)
        self.assertEqual(res.restorable_prefix_pages, [4, 10])


class RenewalShutdown(unittest.TestCase):
    def test_instances_do_not_share_the_submission_lock(self):
        # Allocation under this lock can trigger another client's __del__.
        cfg = HiCacheStorageConfig(
            tp_rank=0, tp_size=1, is_mla_model=True, model_name="renew-lock",
            extra_config={"members": "n0=127.0.0.1:1", "interface_v1": 1,
                          "model_revision": "rev", "client_stats_poll_s": 0,
                          "peer_latency_poll_s": 0})
        with unittest.mock.patch.dict(os.environ, DFKV_CLIENT_NODE_DEDUP="0"), \
                unittest.mock.patch.object(dfkv_hicache, "_load_lib", return_value=_OpenOnlyLib()):
            first = dfkv_hicache.DfkvHiCache(cfg)
            self.addCleanup(first.close)
            second = dfkv_hicache.DfkvHiCache(cfg)
            self.addCleanup(second.close)
        self.assertIsNot(first._renew_lock, second._renew_lock)

    def test_failed_worker_start_still_allows_close(self):
        st = _plugin()
        closed = []
        st._lib.dfkv_close = closed.append
        with unittest.mock.patch.object(threading.Thread, "start",
                                        side_effect=RuntimeError("no threads")):
            with self.assertRaisesRegex(RuntimeError, "no threads"):
                st._renew_async(["a"])
        st.close()
        self.assertEqual(closed, [1])

    def test_last_reference_during_renewal(self):
        started, release, closed = (threading.Event() for _ in range(3))

        def renew(keys):
            started.set()
            release.wait(5)

        st = _plugin(_batch_exist_flat=renew)
        st._lib.dfkv_close = lambda h: closed.set()
        st._renew_async(["a"])
        worker = st._renew_thread
        self.assertTrue(started.wait(5))
        ref = weakref.ref(st)
        del st
        self.assertFalse(closed.is_set())
        release.set()
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertTrue(closed.wait(5))
        self.assertIsNone(ref())

    def test_submit_overlapping_close(self):
        renewed = []
        st = _plugin(_batch_exist_flat=renewed.append)
        st._renew_async(["first"])
        q, worker = st._renew_q, st._renew_thread
        q.join()
        closing = threading.Event()
        put = q.put_nowait

        def shutdown():
            closing.set()
            st.close()

        stop = threading.Thread(target=shutdown)

        def paused_put(keys):
            # If the producer released the lock early, force shutdown to
            # finish before enqueue. Otherwise shutdown must wait for it.
            locked = st._renew_lock.locked()
            stop.start()
            self.assertTrue(closing.wait(5))
            if not locked:
                stop.join(5)
            put(keys)

        keys = ["a", "b"]
        with unittest.mock.patch.object(q, "put_nowait", paused_put):
            st._renew_async(keys)
        stop.join(5)
        self.assertFalse(stop.is_alive() or worker.is_alive())
        self.assertEqual((q.qsize(), q.unfinished_tasks), (0, 0))
        dropped = st._metrics.snapshot()["renew_dropped_keys"]
        self.assertIn((renewed, dropped),
                      [([["first"], keys], 0), ([["first"]], 2)])

    def test_metrics_failure_does_not_interrupt_shutdown(self):
        started, release = threading.Event(), threading.Event()

        def renew(keys):
            started.set()
            release.wait(5)

        def fail_report(n):
            release.set()
            raise OSError("metrics unavailable")

        st = _plugin(_batch_exist_flat=renew)
        st._metrics.on_renew_dropped = fail_report
        st._renew_async(["in flight"])
        self.assertTrue(started.wait(5))
        st._renew_async(["pending"])
        with self.assertLogs("dfkv_hicache", level="ERROR"):
            st.close()
        self.assertFalse(st._renew_thread.is_alive())
        self.assertIsNone(st._h)

    def test_queue_full_and_shutdown_count_each_dropped_key_once(self):
        running, release = threading.Event(), threading.Event()
        renewed = []

        def renew(keys):
            renewed.append(keys)
            running.set()
            release.wait(5)

        st = _plugin(_batch_exist_flat=renew, _RENEW_QUEUE_MAX=1)
        st._renew_async(["in flight"])
        q = st._renew_q
        drained = threading.Event()
        stop = threading.Thread(target=st.close)
        try:
            self.assertTrue(running.wait(5))
            st._renew_async(["queued"])
            st._renew_async(["full1", "full2"])
            self.assertEqual(st._metrics.snapshot()["renew_dropped_keys"], 2)
            count = st._metrics.on_renew_dropped

            def record_drop(n):
                count(n)
                drained.set()

            st._metrics.on_renew_dropped = record_drop
            stop.start()
            self.assertTrue(drained.wait(5))
            self.assertTrue(stop.is_alive())
        finally:
            release.set()
        stop.join(5)
        self.assertFalse(stop.is_alive())
        self.assertEqual(st._metrics.snapshot()["renew_dropped_keys"], 3)
        st._renew_async(["late1", "late2"])
        self.assertEqual(st._metrics.snapshot()["renew_dropped_keys"], 5)
        self.assertIsNone(st._renew_q)
        self.assertEqual((q.qsize(), q.unfinished_tasks), (0, 0))
        self.assertEqual(renewed, [["in flight"]])

    def test_only_first_close_drains_inflight_renewal(self):
        started, release, stopping = (threading.Event() for _ in range(3))
        closed = []

        def renew(keys):
            started.set()
            release.wait(5)

        st = _plugin(_batch_exist_flat=renew)
        st._lib.dfkv_close = closed.append
        st._renew_async(["in flight"])
        self.assertTrue(started.wait(2))
        st._renew_async(["queued"])
        st._metrics.on_renew_dropped = lambda keys: stopping.set()
        first = threading.Thread(target=st.close, daemon=True)
        again = threading.Thread(target=st.close, daemon=True)
        try:
            first.start()
            self.assertTrue(stopping.wait(2))
            again.start()
            again.join(1)
            self.assertFalse(again.is_alive())
            self.assertTrue(first.is_alive())
            self.assertEqual(closed, [])
        finally:
            release.set()
            first.join(2)
            if again.ident is not None:
                again.join(2)
        st.close()
        self.assertFalse(first.is_alive() or st._renew_thread.is_alive())
        self.assertEqual(closed, [1])

    def test_close_owner_can_reenter_during_cleanup(self):
        st = _plugin()
        events = []

        def close_trace():
            st.close()
            events.append("trace closed")

        st._replay_trace = types.SimpleNamespace(close=close_trace)
        st._lib.dfkv_close = lambda h: events.append("client closed")
        closer = threading.Thread(target=st.close, daemon=True)
        closer.start()
        closer.join(2)
        self.assertFalse(closer.is_alive(), "close waited for itself")
        self.assertEqual(events, ["trace closed", "client closed"])

    def test_interrupted_close_does_not_repeat_native_release(self):
        st = _plugin()
        closed = []

        def close_handle(handle):
            closed.append(handle)
            raise KeyboardInterrupt

        st._lib.dfkv_close = close_handle
        with self.assertRaises(KeyboardInterrupt):
            st.close()
        st.close()
        self.assertEqual(closed, [1])
        self.assertIsNone(st._h)


class ExtraConfigValidation(unittest.TestCase):
    """extra_config checks that fail startup instead of serving under a
    wrong identity or crashing with an unrelated message."""

    validate = staticmethod(dfkv_hicache._validate_extra_config)

    def test_misspelt_identity_key_is_refused(self):
        for key in ("modle_revision", "model_revison", "tenantid",
                    "kv_cache_dtpye", "bind_runtime_layouts"):
            with self.assertRaisesRegex(ValueError, "did you mean"):
                self.validate({"interface_v1": 1, key: "x"})

    def test_known_and_unrelated_keys_pass(self):
        self.validate({"interface_v1": 1, "model_revision": "r1",
                       "tenant_id": "t", "kv_cache_dtype": "fp8_e4m3",
                       "backend_name": "dfkv", "module_path": "dfkv_hicache",
                       "class_name": "DfkvHiCache", "members": "a=b:1",
                       "access_log": 1, "tp_lcm_size": 8})

    def test_integer_keys_must_be_integers(self):
        self.validate({"page_size": "64", "dtype_tag": 0x46384534,
                       "layer_num": 61})
        with self.assertRaisesRegex(ValueError, "kv_cache_dtype"):
            self.validate({"dtype_tag": "fp8"})
        for bad in ({"page_size": 6.5}, {"layer_num": "many"},
                    {"rdma_depth": True}):
            with self.assertRaisesRegex(ValueError, "must be an integer"):
                self.validate(bad)

    def test_declared_page_size_must_match_the_pool(self):
        class Pool:
            page_size = 32
            dcp_size = 1

        st = _plugin(cfg={"page_size": 64})
        with self.assertRaisesRegex(RuntimeError, "pages 32 tokens"):
            st._check_pool_page_size(Pool())
        _plugin(cfg={})._check_pool_page_size(Pool())   # not declared

    def test_dcp_pool_accepts_physical_or_logical_page(self):
        # Under decode CP SGLang's host pool divides its widened page back
        # to --page-size: page_size 64 with DCP 4 has a logical page of 256.
        class Pool:
            page_size = 64
            dcp_size = 4

        for declared in (64, 256):
            _plugin(cfg={"page_size": declared})._check_pool_page_size(Pool())
        with self.assertRaisesRegex(RuntimeError, "pages 64 tokens.*256"):
            _plugin(cfg={"page_size": 32})._check_pool_page_size(Pool())

    def test_overflowing_integers_are_refused(self):
        for bad in (float("inf"), 10 ** 400):
            with self.assertRaisesRegex(ValueError, "must be an integer"):
                self.validate({"page_size": bad})


class _OpenOnlyLib:
    """What constructing the backend needs of libdfkv."""

    def dfkv_open_v2(self, *_a):
        return ctypes.c_void_p(0xBEEF)

    def dfkv_transport_mode(self, *_a):
        return b"tcp"

    def dfkv_close(self, *_a):
        return None

    def dfkv_version(self, *_a):
        return b"0.0.0"


class BackgroundLifetime(unittest.TestCase):
    def test_unconfirmed_worker_exit_never_frees_the_handle(self):
        st = _plugin(_batch_exist_flat=lambda keys: None)
        closed = []
        st._lib.dfkv_close = closed.append
        st._renew_async(["a"])
        with unittest.mock.patch.object(st._renew_thread, "wait_for_exit",
                                        return_value=False):
            with self.assertRaisesRegex(RuntimeError, "worker did not exit"):
                st.close()
        st._renew_thread.join(2)
        st.close()
        self.assertFalse(st._renew_thread.is_alive())
        self.assertEqual(closed, [])
        self.assertIsNotNone(st._h)

    def test_shutdown_skips_polls_without_reporting_snapshot_failures(self):
        metrics = dfkv_hicache._push_metrics
        recorder = unittest.mock.Mock()
        cfg = HiCacheStorageConfig(
            tp_rank=0, tp_size=1, is_mla_model=True, model_name="shutdown",
            extra_config={"members": "n0=127.0.0.1:1", "interface_v1": 1,
                          "model_revision": "rev", "client_stats_poll_s": 60,
                          "peer_latency_poll_s": 0})

        def peer_poller(snapshot, interval):
            return metrics.PeerLatencyPoller(snapshot, recorder, interval)

        with unittest.mock.patch.dict(os.environ, DFKV_CLIENT_NODE_DEDUP="0"), \
                unittest.mock.patch.object(dfkv_hicache, "_load_lib", return_value=_OpenOnlyLib()), \
                unittest.mock.patch.object(metrics, "start_peer_latency_poller", peer_poller), \
                unittest.mock.patch.object(dfkv_hicache, "_read_snapshot") as read:
            read.return_value = "dfkv_client_ops_served_total 1\n"
            st = dfkv_hicache.DfkvHiCache(cfg)
            self.addCleanup(st.close)
            stats, peer = st._poller, st._peer_lat_poller
            assert stats is not None and peer is not None
            peer.poll_once()
            recorder.record_client_poll.assert_called_once_with(True)
            health = stats.health()
            read.reset_mock()
            recorder.reset_mock()
            # Force a tick after close has been claimed but before either
            # poller receives its stop request.
            request_stop = stats.request_stop
            ticks = []

            def tick_before_stop():
                if not ticks:
                    ticks.append(True)
                    stats._poll()
                    peer._poll()
                request_stop()

            with unittest.mock.patch.object(stats, "request_stop", tick_before_stop):
                st.close()
            self.assertTrue(ticks)
            read.assert_not_called()
            self.assertEqual(stats.health(), health)
            recorder.record_client_poll.assert_not_called()

    def test_worker_timeout_includes_thread_teardown(self):
        draining, release = threading.Event(), threading.Event()

        class SlowExit(dfkv_hicache.ClientWorker):
            def run(self):
                super().run()
                # As with thread-local destructors, the work is finished
                # but the thread itself has not exited yet.
                draining.set()
                release.wait(2)

        worker = SlowExit(daemon=True)
        worker.start()
        try:
            self.assertTrue(draining.wait(2))
            self.assertFalse(worker.wait_for_exit(0.01))
        finally:
            release.set()
            worker.join(2)
        self.assertTrue(worker.wait_for_exit(0))

    def test_finalizing_does_not_free_busy_client_or_wait_for_a_closer(self):
        for mode in ("renewal", "snapshot", "pending"):
            with self.subTest(mode=mode):
                busy, release, stopping = (threading.Event() for _ in range(3))
                closed = []

                def use_handle(*args):
                    if threading.current_thread() is not threading.main_thread():
                        busy.set()
                        release.wait(5)
                    return ""

                st = _plugin(_batch_exist_flat=use_handle)
                st._lib.dfkv_close = closed.append
                if mode == "snapshot":
                    st._poller = dfkv_hicache._ClientStatsPoller(use_handle, 0, 0.005)
                    st._poller.start()
                else:
                    st._renew_async(["a"])
                owner = None
                try:
                    self.assertTrue(busy.wait(2))
                    if mode == "pending":
                        wait = st._renew_thread.wait_for_exit

                        def wait_for_exit():
                            stopping.set()
                            return wait()

                        with unittest.mock.patch.object(st._renew_thread, "wait_for_exit",
                                                        wait_for_exit):
                            owner = threading.Thread(target=st.close, daemon=True)
                            owner.start()
                            self.assertTrue(stopping.wait(2))
                    finished = threading.Event()

                    def finalize():
                        st.close()
                        finished.set()

                    with unittest.mock.patch.object(sys, "is_finalizing", return_value=True):
                        finalizer = threading.Thread(target=finalize, daemon=True)
                        finalizer.start()
                        finalizer.join(1)
                        self.assertTrue(finished.is_set())
                        self.assertEqual(closed, [])
                        self.assertIsNotNone(st._h)
                finally:
                    release.set()
                    if owner is not None:
                        owner.join(2)
                    st.close()
                self.assertEqual(closed, [1])

    def test_shutdown_from_inside_snapshot_defers_close_until_return(self):
        st = _plugin()
        events = []
        st._lib.dfkv_close = lambda h: events.append("close")

        def snapshot():
            if threading.current_thread() is not threading.main_thread():
                st.close()
                events.append("read_complete")
            return "dfkv_client_ops_served_total 1\n"

        poller = st._poller = dfkv_hicache._ClientStatsPoller(snapshot, 0, 0.01)
        poller.start()
        worker = poller._thread
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(events, ["read_complete", "close"])
        st.close()
        self.assertIsNone(st._h)

    def test_last_reference_releases_background_workers(self):
        env = unittest.mock.patch.dict(os.environ, DFKV_CLIENT_NODE_DEDUP="0")
        env.start()
        self.addCleanup(env.stop)
        for renew, stats in ((False, False), (True, False), (False, True),
                             (True, True)):
            with self.subTest(renew=renew, stats=stats):
                cfg = HiCacheStorageConfig(
                    tp_rank=0, tp_size=1, is_mla_model=True, model_name="gc",
                    extra_config={"members": "n0=127.0.0.1:1", "interface_v1": 1,
                                  "model_revision": "rev", "peer_latency_poll_s": 0,
                                  "client_stats_poll_s": 60 if stats else 0})
                lib = _OpenOnlyLib()
                closed = []
                lib.dfkv_close = closed.append
                with unittest.mock.patch.object(dfkv_hicache, "_load_lib",
                                                return_value=lib):
                    st = dfkv_hicache.DfkvHiCache(cfg)
                threads = [st._poller._thread] if stats else []
                if renew:
                    st._batch_exist_flat = lambda keys: [True] * len(keys)
                    st._renew_async([b"key"])
                    st._renew_q.join()
                    threads.append(st._renew_thread)
                ref = weakref.ref(st)
                del st
                gc.collect()
                try:
                    for thread in threads:
                        thread.join(1)
                        self.assertFalse(thread.is_alive())
                    self.assertIsNone(ref())
                    self.assertEqual([h.value for h in closed], [0xBEEF])
                finally:
                    if ref() is not None:
                        ref().close()

    def test_close_waits_for_both_snapshot_readers(self):
        reading, release = threading.Event(), threading.Event()
        events = []

        def snapshot():
            if threading.current_thread() is not threading.main_thread():
                events.append("reading")
                reading.set()
                release.wait(10)
                events.append("read_complete")
                raise RuntimeError("snapshot failed")
            return "dfkv_client_ops_served_total 1\n"

        for peer in (False, True):
            with self.subTest(peer=peer):
                events.clear()
                reading.clear()
                release.clear()
                st = _plugin()
                st._lib.dfkv_close = lambda h: events.append("close")
                if peer:
                    metrics = dfkv_hicache._push_metrics
                    poller = metrics.PeerLatencyPoller(snapshot, metrics._NoopRecorder(), 0.01)
                    st._peer_lat_poller = poller
                else:
                    poller = dfkv_hicache._ClientStatsPoller(snapshot, 0, 0.01)
                    st._poller = poller
                poller.start()
                worker = poller._thread
                closer = threading.Thread(target=st.close)
                try:
                    self.assertTrue(reading.wait(5))
                    closer.start()
                    self.assertTrue(poller._stop.wait(5))
                    closer.join(2.2)
                    self.assertIs(poller._thread, worker)
                    self.assertEqual(events, ["reading"])
                finally:
                    release.set()
                    worker.join(5)
                    if closer.ident is not None:
                        closer.join(5)
                self.assertFalse(worker.is_alive() or closer.is_alive())
                st.close()
                self.assertEqual(events, ["reading", "read_complete", "close"])
                self.assertIsNone(st._h)

    def test_reentrant_close_from_worker_does_not_deadlock(self):
        st = _plugin()
        events = []
        st._lib.dfkv_close = lambda h: events.append("close")

        def snapshot():
            if threading.current_thread() is not threading.main_thread():
                st.close()
                st.close()
                events.append("read_complete")
            return "dfkv_client_ops_served_total 1\n"

        poller = st._poller = dfkv_hicache._ClientStatsPoller(snapshot, 0, 0.01)
        poller.start()
        worker = poller._thread
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(events, ["read_complete", "close"])
        self.assertIsNone(st._h)

    def test_last_reference_releases_peer_latency_poller(self):
        metrics = dfkv_hicache._push_metrics
        metrics._reset_for_test()
        self.addCleanup(metrics._reset_for_test)
        env = unittest.mock.patch.dict(os.environ, DFKV_CLIENT_NODE_DEDUP="0")
        env.start()
        self.addCleanup(env.stop)

        class _EnabledNoopRecorder(metrics._NoopRecorder):
            enabled = True

            def shutdown(self, flush=True):
                pass

        metrics._configured = True
        metrics._recorder = _EnabledNoopRecorder()
        cfg = HiCacheStorageConfig(
            tp_rank=0, tp_size=1, is_mla_model=True, model_name="gc-peer",
            extra_config={"members": "n0=127.0.0.1:1", "interface_v1": 1,
                          "model_revision": "rev", "peer_latency_poll_s": 60,
                          "client_stats_poll_s": 0})
        lib = _OpenOnlyLib()
        closed = []
        lib.dfkv_close = closed.append
        with unittest.mock.patch.object(dfkv_hicache, "_load_lib",
                                        return_value=lib):
            st = dfkv_hicache.DfkvHiCache(cfg)
        peer_thread = st._peer_lat_poller._thread
        self.assertIsNotNone(peer_thread)
        self.assertIs(metrics._peer_poller, st._peer_lat_poller)
        ref = weakref.ref(st)
        del st
        gc.collect()
        try:
            peer_thread.join(1)
            self.assertFalse(peer_thread.is_alive())
            self.assertIsNone(ref())
            self.assertEqual([h.value for h in closed], [0xBEEF])
        finally:
            if ref() is not None:
                ref().close()

    def test_process_exit_does_not_hang_with_live_background_workers(self):
        common = os.path.join(HERE, "..", "..", "integration", "common", "src")
        hicache = os.path.join(HERE, "..", "..", "integration", "hicache")
        script = """
import ctypes, os, unittest.mock
import dfkv_hicache
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig

class _Lib:
    def dfkv_open_v2(self, *_a):
        return ctypes.c_void_p(0xBEEF)
    def dfkv_transport_mode(self, *_a):
        return b"tcp"
    def dfkv_close(self, *_a):
        return None
    def dfkv_version(self, *_a):
        return b"0.0.0"

os.environ["DFKV_CLIENT_NODE_DEDUP"] = "0"
cfg = HiCacheStorageConfig(
    tp_rank=0, tp_size=1, is_mla_model=True, model_name="exit-gc",
    extra_config={"members": "n0=127.0.0.1:1", "interface_v1": 1,
                  "model_revision": "rev", "peer_latency_poll_s": 0,
                  "client_stats_poll_s": 0.01})
with unittest.mock.patch.object(dfkv_hicache, "_load_lib", return_value=_Lib()):
    st = dfkv_hicache.DfkvHiCache(cfg)
st._batch_exist_flat = lambda keys: [True] * len(keys)
st._renew_async([b"key"])
st._renew_q.join()
st._self_cycle = st
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([HERE, hicache, common])
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class DpAttentionKeysAreShared(unittest.TestCase):
    """Under DP-attention SGLang hands the storage backend the attention-
    group-local TP rank and size (cache_controller: tp_rank = attn_tp_rank,
    tp_size = attn_tp_size). The keys must come from those, so the same
    attention shard in two DP groups shares its objects; keys from the
    global TP rank would share nothing across DP groups."""

    def setUp(self):
        env = unittest.mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ["DFKV_CLIENT_NODE_DEDUP"] = "0"

    def _backend(self, global_tp_rank, attn_dp_rank):
        # TP 8 as 2 DP groups of attention TP 4; this rank is attention rank 1.
        parallel = types.SimpleNamespace(
            tp_rank=global_tp_rank, tp_size=8, attn_tp_rank=1, attn_tp_size=4,
            attn_dp_rank=attn_dp_rank, attn_cp_size=1, attn_cp_rank=0)
        cfg = HiCacheStorageConfig(
            tp_rank=1, tp_size=4, is_mla_model=False, model_name="dp-test",
            extra_config={"members": "n0=127.0.0.1:1", "interface_v1": 1, "model_revision": "test-rev",
                          "client_stats_poll_s": 0})
        with unittest.mock.patch.object(dfkv_hicache, "_load_lib",
                                        return_value=_OpenOnlyLib()), \
                unittest.mock.patch.object(
                    dfkv_hicache, "_probe_parallel_context",
                    return_value=(parallel, None)):
            st = dfkv_hicache.DfkvHiCache(cfg, cfg.extra_config)
        st._pool_component_names = {"state": ("temporal",)}
        st._pool_replicated = {"state": False}
        st._note_pool_layout("kv", _HostPool(components=2, nbytes=4096))
        st._note_pool_layout("state", _HostPool(components=1, nbytes=4096))
        return st

    def test_same_attention_shard_in_two_dp_groups_shares_keys(self):
        group0 = self._backend(global_tp_rank=1, attn_dp_rank=0)
        group1 = self._backend(global_tp_rank=5, attn_dp_rank=1)
        self.assertEqual((group0.tp_rank, group0.tp_size), (1, 4))
        self.assertEqual(group0._keys("p"), group1._keys("p"))
        self.assertEqual(group0._pool_keys("state", "p"),
                         group1._pool_keys("state", "p"))
        self.assertEqual(group0._keys("p"), [
            shard_key("p", pool=group0._pool_id("kv", 2),
                      shard=(("tp", 4, 1),), component=c)
            for c in ("k", "v")])


class KeysArePackedOnce(unittest.TestCase):
    """Each object key used to be validated and packed in full (pool_key per
    key). The affixes of a pool's coordinates are packed once."""

    def test_pool_key_is_not_built_per_key(self):
        st = _plugin(is_mla=False, tp_size=8, tp_rank=3)
        st._pool_component_names = {"state": ("temporal", "conv0")}
        st._pool_replicated = {"state": False}
        shard = (("tp", 8, 3),)
        expected = [shard_key(f"q{i}", pool="kv", shard=shard, component=c)
                    for i in range(100) for c in ("k", "v")]
        expected_side = [shard_key(f"q{i}", pool="state", shard=shard,
                                   component=c)
                         for i in range(100) for c in ("temporal", "conv0")]
        calls = []

        def counted(real):
            def call(*a, **k):
                calls.append(real.__name__)
                return real(*a, **k)
            return call

        frames = getattr(dfkv_hicache, "_key_frames", None)
        if frames is not None:
            frames.cache_clear()
        with unittest.mock.patch.object(
                dfkv_hicache, "shard_key_affixes",
                counted(dfkv_hicache.shard_key_affixes)):
            keys = [sk for i in range(100) for sk in st._keys(f"q{i}")]
            side = [sk for i in range(100)
                    for sk in st._pool_keys("state", f"q{i}")]
        self.assertEqual(keys, expected)
        self.assertEqual(side, expected_side)
        self.assertLessEqual(len(calls), 4, "once per (pool, component)")


class MarkersShareTheScratchSafely(unittest.TestCase):
    """Marker writes and reads of one backend from several threads at once
    share its scratch buffer without a lock: a PUT only reads byte 0, a GET
    only writes the bytes after it, and what a GET writes is never read (the
    result is the hit flag). Each call's destinations stay distinct."""

    def test_scratch_is_created_and_registered_once_under_races(self):
        # Threads asking for the scratch at once on a fresh backend: one
        # buffer, registered once. Registration is slow here, so without
        # the guard each thread made and registered its own.
        st = _plugin(transport_mode="rdma")
        registered = []

        def slow_register(base, size):
            registered.append((base, size))
            time.sleep(0.01)
            return True

        st.register_memory = slow_register
        start = threading.Barrier(8)
        got = []

        def ask():
            start.wait()
            got.append(st._marker_buffer(4)[0])

        threads = [threading.Thread(target=ask) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        self.assertEqual(len(registered), 1, registered)
        self.assertEqual(len({id(buf) for buf in got}), 1)

    def test_marker_pools_of_one_v2_read_get_distinct_offsets(self):
        st = _plugin(
            registered_pools={"anchor": object(), "c4": object()},
            _pool_component_names={"anchor": ("all",), "c4": ("all",)},
            _pool_replicated={"anchor": False, "c4": False},
            _pool_logical={"anchor": True, "c4": True})
        seen = {}

        class Lib:
            def dfkv_batch_get(self, _h, karr, klens, parr, sarr, n, out):
                seen["dests"] = [parr[i] for i in range(n)]
                for i in range(n):
                    out[i] = 1
                return 0

        st._lib = Lib()
        res, _io = st._v2_io(
            [PoolTransfer("anchor", host_indices=[0, 1, 2], keys=["a", "b", "c"]),
             PoolTransfer("c4", host_indices=[0, 1], keys=["a", "b"])],
            putting=False)
        self.assertEqual(res, {"anchor": [True] * 3, "c4": [True] * 2})
        self.assertEqual(len(seen["dests"]), 5)
        self.assertEqual(len(set(seen["dests"])), 5, seen["dests"])
        _scratch, put_source = st._marker_buffer(1, put=True)
        self.assertNotIn(put_source, seen["dests"])

    def test_concurrent_marker_writes_and_reads(self):
        store = set()
        lock = threading.Lock()
        errors = []

        class Lib:
            def dfkv_batch_put(self, _h, karr, klens, parr, sarr, n, out):
                with lock:
                    for i in range(n):
                        store.add(ctypes.string_at(karr[i], klens[i]))
                        out[i] = 1
                return 0

            def dfkv_batch_get(self, _h, karr, klens, parr, sarr, n, out):
                dests = [parr[i] for i in range(n)]
                if len(set(dests)) != n:
                    errors.append("destinations of one call overlap")
                for i in range(n):
                    ctypes.memset(parr[i], 0xA5, 1)   # the transport's write
                    with lock:
                        out[i] = int(ctypes.string_at(karr[i], klens[i])
                                     in store)
                return 0

        st = _plugin(_lib=Lib(), transport_mode="tcp",
                     _backup_exist_gate=False)
        st.mem_pool_host = types.SimpleNamespace(
            get_page_buffer_meta=lambda indices: None)
        st._anchor_notice_printed = True
        _scratch, source = st._marker_buffer(1, put=True)
        source_byte = ctypes.string_at(source, 1)

        def worker(t):
            for r in range(200):
                stored = [f"t{t}-{r}-{i}" for i in range(8)]
                if st.batch_set_v1(stored, list(range(8))) != [True] * 8:
                    errors.append("write")
                got = st.batch_get_v1(stored + [f"absent{t}-{r}"],
                                      list(range(9)))
                if got != [True] * 8 + [False]:
                    errors.append(f"read {got}")

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(ctypes.string_at(source, 1), source_byte)
        self.assertIs(st._marker_buffer(1)[0], _scratch, "one shared scratch")


class ExtraConfigThroughTheBackend(unittest.TestCase):
    """The checks through the public path: construct, register a pool."""

    def setUp(self):
        # Construction writes the native client's settings to os.environ.
        env = unittest.mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ["DFKV_CLIENT_NODE_DEDUP"] = "0"
        os.environ.pop("DFKV_RDMA_NUMA", None)

    def _backend(self, **extra):
        cfg = HiCacheStorageConfig(
            tp_rank=0, tp_size=1, is_mla_model=True, model_name="cfg-test",
            extra_config={"members": "n0=127.0.0.1:1", "interface_v1": 1, "model_revision": "test-rev",
                          "client_stats_poll_s": 0, **extra})
        with unittest.mock.patch.object(dfkv_hicache, "_load_lib",
                                        return_value=_OpenOnlyLib()):
            return dfkv_hicache.DfkvHiCache(cfg, cfg.extra_config)

    def test_misspelt_identity_key_refuses_construction(self):
        with self.assertRaisesRegex(ValueError, "did you mean"):
            self._backend(modle_revision="r1")

    def test_registration_checks_the_declared_page_size(self):
        class Pool(_HostPool):
            page_size = 64
            dcp_size = 4

        dcp = {"dcp_size": 4, "dcp_rank": 0}
        self._backend(page_size=256, **dcp).register_mem_pool_host(Pool())
        self._backend(page_size=64, **dcp).register_mem_pool_host(Pool())
        with self.assertRaisesRegex(RuntimeError, "page_size is 32"):
            self._backend(page_size=32, **dcp).register_mem_pool_host(Pool())

    def test_rdma_numa_string_zero_is_off(self):
        # "rdma_numa": "0" used to turn NUMA rail selection on (truthy str).
        for value, expected in (("0", None), ("off", None), ("1", "1")):
            os.environ.pop("DFKV_RDMA_NUMA", None)
            self._backend(rdma_numa=value)
            self.assertEqual(os.environ.get("DFKV_RDMA_NUMA"), expected, value)


class _RecordingMetrics:
    """Collects the v2 metric calls with their arguments."""

    def __init__(self):
        self.calls = []

    def on_set_v2(self, **kwargs):
        self.calls.append(("set_v2", kwargs))

    def on_get_v2(self, **kwargs):
        self.calls.append(("get_v2", kwargs))


class ConcurrentV2Transfers(unittest.TestCase):
    """SGLang backs up (batch_set_v2) and prefetches (batch_get_v2) on
    different threads. Each call must report its own pools, bytes and time.

    The transfer used to hand these to its caller through instance
    attributes. A set that had finished its transfer but not yet read them,
    while a get ran to completion, read the get's pool names: its metrics took
    the get's bytes, and with different pools it failed with a KeyError.
    """

    def test_set_and_get_each_see_their_own_result(self):
        metrics = _RecordingMetrics()
        st = _plugin(
            registered_pools={"state": _HostPool(nbytes=100),
                              "index": _HostPool(nbytes=7)},
            _pool_component_names={"state": ("all",), "index": ("all",)},
            _pool_replicated={"state": False, "index": False},
            _metrics=metrics,
        )
        st._put_flat = lambda sks, _ptrs, _sizes, _gated=None: ([True] * len(sks), 0)
        outcome = {}

        def backup():
            try:
                outcome["set"] = st.batch_set_v2(
                    [PoolTransfer("state", host_indices=[0, 1],
                                  keys=["k1", "k2"])])
            except Exception as exc:  # reported below, in the test thread
                outcome["error"] = exc

        # Hold the set between the end of its transfer and its use of the
        # transfer's volume: formatting the result is the first thing it does
        # in between.
        writer = threading.Thread(target=backup)
        transferred, release = threading.Event(), threading.Event()
        fmt_pool_results = dfkv_hicache._fmt_pool_results

        def held(results):
            if threading.current_thread() is writer:
                transferred.set()
                release.wait(5)
            return fmt_pool_results(results)

        dfkv_hicache._fmt_pool_results = held
        try:
            writer.start()
            self.assertTrue(transferred.wait(5), outcome.get("error"))
            got = st.batch_get_v2(
                [PoolTransfer("index", host_indices=[0], keys=["k3"])])
            release.set()
            writer.join(5)
        finally:
            release.set()
            dfkv_hicache._fmt_pool_results = fmt_pool_results
        self.assertFalse(writer.is_alive())

        self.assertNotIn("error", outcome, repr(outcome.get("error")))
        self.assertEqual(got, {"index": [True]})
        self.assertEqual(outcome["set"], {"state": [True, True]})
        by_op = dict(metrics.calls)
        self.assertEqual(len(metrics.calls), 2)
        self.assertEqual(by_op["get_v2"]["pages"], 1)
        self.assertEqual(by_op["get_v2"]["nbytes"], 7)
        self.assertEqual(by_op["set_v2"]["pages"], 2)
        self.assertEqual(by_op["set_v2"]["ok_pages"], 2)
        self.assertEqual(by_op["set_v2"]["nbytes"], 200)

    def test_transfer_leaves_no_result_on_the_instance(self):
        st = _plugin(
            registered_pools={"state": _HostPool()},
            _pool_component_names={"state": ("all",)},
            _pool_replicated={"state": False},
        )
        before = set(vars(st))
        results, io = st._v2_io(
            [PoolTransfer("state", host_indices=[0], keys=["k"])],
            putting=False)
        self.assertEqual(results, {"state": [True]})
        self.assertEqual((io.nbytes, io.pools), (64, ("state",)))
        self.assertEqual(set(vars(st)), before)


class _Metrics2(_RecordingMetrics):
    def on_set(self, **kwargs):
        self.calls.append(("set", kwargs))


class _ObjectStore:
    """A native client that stores object sizes by key: an exact-size GET of
    a stored key hits, as in libdfkv. No bytes move (pointers are fake)."""

    def __init__(self):
        self.objects = {}

    def dfkv_max_sg_segs(self, _handle):
        return 4

    @staticmethod
    def _key(karr, klens, i):
        return ctypes.string_at(karr[i], klens[i])

    def dfkv_batch_put(self, _h, karr, klens, _parr, sarr, n, out):
        for i in range(n):
            self.objects[self._key(karr, klens, i)] = sarr[i]
            out[i] = 1
        return 0

    def dfkv_batch_get(self, _h, karr, klens, _parr, sarr, n, out):
        for i in range(n):
            out[i] = int(self.objects.get(self._key(karr, klens, i)) == sarr[i])
        return 0

    def dfkv_batch_exist(self, _h, karr, klens, n, out):
        for i in range(n):
            out[i] = int(self._key(karr, klens, i) in self.objects)
        return 0


class HostWritesWhileDeviceDirect(unittest.TestCase):
    """A host-form batch_set_v1 while primary KV is stored device-direct (the
    controller fell back to the host path after the device pool was
    registered) stores bare keys that the device-form existence probes never
    look up. It is written as before, logged once and counted."""

    def _plugin(self, **attrs):
        return _plugin(_lib=_ObjectStore(), _backup_exist_gate=False,
                       _metrics=dfkv_hicache._Metrics(0), **attrs)

    def test_warned_once_and_counted(self):
        st = self._plugin(mem_pool_device=object(),
                          _device_direct_requested=True)
        with self.assertLogs(dfkv_hicache._log, "WARNING") as logs:
            self.assertEqual(st.batch_set_v1(["a", "b"], [0, 1]), [True] * 2)
            self.assertEqual(st.batch_set_v1(["c"], [0]), [True])
        self.assertEqual(len(logs.output), 1)
        self.assertIn("not be found", logs.output[0])
        self.assertEqual(
            st._metrics.snapshot()["host_writes_while_device_direct_pages"], 3)
        self.assertEqual(len(st._lib.objects), 3, "the pages are still written")

    def test_host_form_without_device_direct_is_silent(self):
        st = self._plugin(mem_pool_device=object())   # bypass not requested
        with self.assertNoLogs(dfkv_hicache._log, "WARNING"):
            st.batch_set_v1(["a"], [0])
        self.assertEqual(
            st._metrics.snapshot()["host_writes_while_device_direct_pages"], 0)


class _LaidOutHostPool(_HostPool):
    """An MHA host pool: two objects (k, v) per page of the same size in
    every layout, but bytes in an order that depends on the layout."""

    def __init__(self, layout, dtype="torch.bfloat16"):
        super().__init__(components=2, nbytes=4096)
        self.layout = layout
        self.dtype = dtype
        self.page_size = 64


class RuntimeLayoutBinding(unittest.TestCase):
    """bind_runtime_layout (always on under key schema v3): objects of a pool
    with another byte format (same size, so the exact-size read accepts
    them) are not served as this pool's."""

    def _plugin(self, store, pool, bind):
        st = _plugin(is_mla=False, _lib=store, transport_mode="tcp",
                     _backup_exist_gate=False, _put_retry_recovered=0,
                     _registered_regions=set(), _bind_runtime_layout=bind)
        st.register_mem_pool_host(pool)
        return st

    def _write_then_read(self, writer_pool, reader_pool, bind):
        store = _ObjectStore()
        writer = self._plugin(store, writer_pool, bind)
        reader = self._plugin(store, reader_pool, bind)
        self.assertEqual(writer.batch_set_v1(["page"], [0]), [True])
        return reader.batch_get_v1(["page"], [0]), reader.batch_exists(["page"])

    def test_another_layout_or_dtype_misses(self):
        for reader in (_LaidOutHostPool("page_first_direct"),
                       _LaidOutHostPool("page_head"),
                       _LaidOutHostPool("page_first", dtype="torch.float16")):
            got = self._write_then_read(_LaidOutHostPool("page_first"),
                                        reader, bind=True)
            self.assertEqual(got, ([False], 0), reader.layout)

    def test_same_layout_still_hits(self):
        got = self._write_then_read(_LaidOutHostPool("page_first"),
                                    _LaidOutHostPool("page_first"), bind=True)
        self.assertEqual(got, ([True], 1))

    def test_side_pools_are_bound_by_their_own_pool(self):
        store = _ObjectStore()
        keys = []
        for layout in ("layer_first", "page_first"):
            st = self._plugin(store, _LaidOutHostPool("page_first"), bind=True)
            st._pool_component_names = {"state": ("all",)}
            st._pool_replicated = {"state": False}
            st._note_pool_layout("state", _LaidOutHostPool(layout))
            keys.append(st._pool_keys("state", "page"))
        self.assertNotEqual(keys[0], keys[1])

    def test_another_pool_class_with_the_same_strings_misses(self):
        class PackedHostPool(_LaidOutHostPool):
            """Same layout and dtype strings, another packing."""

        got = self._write_then_read(_LaidOutHostPool("page_first"),
                                    PackedHostPool("page_first"), bind=True)
        self.assertEqual(got, ([False], 0))

    def test_objects_per_page_are_part_of_the_tag(self):
        st = self._plugin(_ObjectStore(), _LaidOutHostPool("page_first"),
                          bind=True)
        self.assertNotEqual(st._pool_id("kv", 1), st._pool_id("kv", 2))

    def _device_form(self, device_pool, host_layout="page_first"):
        st = self._plugin(_ObjectStore(), _LaidOutHostPool(host_layout),
                          bind=True)
        st.is_mla = True
        st._device_direct_requested = True
        st.register_memory = lambda base, size: True
        st.register_mem_pool_device(device_pool)
        return st

    def test_device_form_keys_are_tagged_by_the_device_pool(self):
        # Equal host pools, device pools that segment a page differently:
        # the device-form objects differ, so must their keys; the host-form
        # keys stay tagged by the (equal) host pool.
        a = self._device_form(_MlaDevicePool(layers=6, kv_cache_dim=8))
        b = self._device_form(_MlaDevicePool(layers=6, kv_cache_dim=4))
        self.assertTrue(a._device_direct_active())
        self.assertNotEqual(a._stored_keys("kv", "p"), b._stored_keys("kv", "p"))
        self.assertEqual(a._keys("p"), b._keys("p"))
        self.assertNotEqual(a._keys("p", device=True), a._keys("p"))
        dtype_b = _MlaDevicePool(layers=6, kv_cache_dim=8)
        dtype_b.dtype = "torch.float8_e5m2"
        b = self._device_form(dtype_b)
        self.assertNotEqual(a._stored_keys("kv", "p"), b._stored_keys("kv", "p"))

    def test_device_form_is_shared_across_host_layouts(self):
        # The device-form objects do not depend on the host layout: no miss
        # between instances that differ only there. Host-form keys differ.
        a = self._device_form(_MlaDevicePool(layers=6), "page_first")
        b = self._device_form(_MlaDevicePool(layers=6), "page_first_direct")
        self.assertEqual(a._stored_keys("kv", "p"), b._stored_keys("kv", "p"))
        self.assertNotEqual(a._keys("p"), b._keys("p"))
        # Another device pool class, or another layer count, does not share.
        class OtherDevicePool(_MlaDevicePool):
            pass

        for other in (OtherDevicePool(layers=6), _MlaDevicePool(layers=5)):
            c = self._device_form(other)
            self.assertNotEqual(a._keys("p", device=True),
                                c._keys("p", device=True), type(other))

    def test_sidecar_draft_and_device_form_keys_carry_the_tag(self):
        st = self._device_form(_MlaDevicePool(layers=6))
        st._pool_component_names = {"indexer": ("all",)}
        st._pool_replicated = {"indexer": True}
        st._sidecar_device_pools = {"indexer": object()}
        st._note_pool_layout("indexer", _MlaDevicePool(layers=6), device=True)
        st._note_pool_layout("draft", _MlaDevicePool(layers=2), device=True)
        tagged = {
            "sidecar": st._pool_keys("indexer", "p", True),
            "sidecar stored": st._stored_keys("indexer", "p"),
            "draft": st._draft_keys("p", 1),
            "kv stored": st._stored_keys("kv", "p"),
        }
        st._bind_runtime_layout = False
        untagged = {
            "sidecar": st._pool_keys("indexer", "p", True),
            "sidecar stored": st._stored_keys("indexer", "p"),
            "draft": st._draft_keys("p", 1),
            "kv stored": st._stored_keys("kv", "p"),
        }
        for form, keys in tagged.items():
            self.assertNotEqual(keys, untagged[form], form)
            self.assertTrue(all(b"@" in k for k in keys), form)

    def test_missing_fields_are_warned_once_per_pool(self):
        class Bare:
            page_size = 64

            def get_page_buffer_meta(self, indices):
                return [0x1000] * 2, [4096] * 2

        st = _plugin(is_mla=False, _lib=_ObjectStore(), transport_mode="tcp",
                     _registered_regions=set(), _bind_runtime_layout=True)
        with self.assertLogs(dfkv_hicache._log, "WARNING") as logs:
            st.register_mem_pool_host(Bare())
            st.register_mem_pool_host(Bare())
        self.assertEqual(len(logs.output), 2, logs.output)
        self.assertIn("'layout'", logs.output[0])
        self.assertIn("'dtype'", logs.output[1])

    def test_device_pools_are_not_warned_for_layout(self):
        # Device pools have no layout choice and no `layout` attribute:
        # only a missing dtype is reported.
        st = self._plugin(_ObjectStore(), _LaidOutHostPool("page_first"),
                          bind=True)
        with self.assertNoLogs(dfkv_hicache._log, "WARNING"):
            st._note_pool_layout("indexer", _MlaDevicePool(layers=2),
                                 device=True)
        no_dtype = _MlaDevicePool(layers=2)
        del no_dtype.dtype
        with self.assertLogs(dfkv_hicache._log, "WARNING") as logs:
            st._note_pool_layout("draft", no_dtype, device=True)
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("'dtype'", logs.output[0])

    def test_keys_of_an_unregistered_pool_are_refused(self):
        st = _plugin(is_mla=False, _bind_runtime_layout=True)
        with self.assertRaisesRegex(RuntimeError, "before the pool"):
            st._keys("page")

    def test_reregistering_another_format_is_refused(self):
        st = self._plugin(_ObjectStore(), _LaidOutHostPool("page_first"),
                          bind=True)
        with self.assertRaisesRegex(RuntimeError, "another layout"):
            st.register_mem_pool_host(_LaidOutHostPool("page_head"))


class DeviceReadsReturnTheirIo(unittest.TestCase):
    """The device-direct read helpers return a _V2Io, like their write
    twins, instead of a bare (results, bytes, seconds) tuple."""

    def _plugin(self):
        metrics = _Metrics2()
        metrics.on_get = lambda **kwargs: metrics.calls.append(("get", kwargs))
        st = _plugin(mem_pool_device=_MlaDevicePool(layers=6), _metrics=metrics)
        st._batch_get_sg = lambda sks, sp, sc: (
            [1] * len(sks), [sum(c) for c in sc])
        return st, metrics

    def test_kv_read_returns_its_io(self):
        st, _metrics = self._plugin()
        res, io = st._kv_device_get(["p"], [0, 1])
        self.assertEqual(res, [True])
        # 6 layers x one page of 2 tokens x 8 bytes.
        self.assertEqual((io.nbytes, io.pools, io.recovered), (96, ("kv",), 0))

    def test_v2_device_read_reports_the_kv_volume(self):
        st, metrics = self._plugin()
        self.assertEqual(st.batch_get_v2_device(["p"], [0, 1], []),
                         {"kv": [True]})
        self.assertEqual(metrics.calls[0][0], "get")
        self.assertEqual(metrics.calls[0][1]["nbytes"], 96)


class DeviceV2SetMetrics(unittest.TestCase):
    """batch_set_v2_device: the sidecar metric counts the pools that did I/O,
    with the bytes and time of the host sidecars too."""

    def _plugin(self, writer):
        metrics = _Metrics2()
        st = _plugin(
            _mla_replica_writer=writer,
            registered_pools={"state": _HostPool(nbytes=100)},
            _pool_component_names={"state": ("all",), "indexer": ("all",)},
            _pool_replicated={"state": False, "indexer": True},
            _sidecar_device_pools={"indexer": object()},
            _metrics=metrics,
        )
        st._put_flat = lambda sks, _ptrs, _sizes, _gated=None: ([True] * len(sks), 1)
        return st, metrics

    def _set(self, st):
        return st.batch_set_v2_device(
            ["k1", "k2"], [0, 1],
            [PoolTransfer("state", host_indices=[0, 1], keys=["k1", "k2"]),
             types.SimpleNamespace(name="indexer", keys=["k1", "k2"],
                                   host_indices=None, device_indices=[0, 1])])

    def test_follower_counts_its_rank_sharded_host_sidecar(self):
        # The latent and the replicated indexer are skipped on a follower,
        # but the rank-sharded state is written there and must be counted.
        st, metrics = self._plugin(writer=False)
        res = self._set(st)
        self.assertEqual(res["state"], [True, True])
        self.assertEqual(len(metrics.calls), 1, "the sidecar write is counted")
        self.assertEqual(metrics.calls, [("set_v2", {
            "pages": 2, "ok_pages": 2, "nbytes": 200,
            "seconds": metrics.calls[0][1]["seconds"]})])

    def test_retry_recoveries_come_back_with_the_result(self):
        st, _metrics = self._plugin(writer=False)
        results, io = st._v2_io(
            [PoolTransfer("state", host_indices=[0], keys=["k"])],
            putting=True)
        self.assertEqual(results, {"state": [True]})
        self.assertEqual(io.recovered, 1)
        self.assertNotIn("_put_retry_recovered", vars(st))


@contextlib.contextmanager
def _parallel_api(get_parallel):
    """An SGLang build whose parallel-context API is ``get_parallel``."""
    name = "sglang.srt.runtime_context"
    previous = sys.modules.get(name)
    module = types.ModuleType(name)
    module.get_parallel = get_parallel
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def _uninitialized():
    raise AssertionError("parallel state is not initialized")


def _storage_config(**kwargs):
    return HiCacheStorageConfig(tp_rank=0, tp_size=8, **kwargs)


class ParallelCoordinates(unittest.TestCase):
    """Storage coordinates when SGLang's parallel context cannot be read.

    They used to fall back to pcp=0/1 and dcp=0/1 without a word. A rank of
    a sharded deployment then stored and read under another rank's keys.
    """

    resolve = staticmethod(dfkv_hicache._resolve_parallel_coordinates)

    def test_api_present_but_failing_refuses_unknown_coordinates(self):
        with _parallel_api(_uninitialized):
            # Without the storage config, PCP is unknown as well. This used
            # to resolve to pcp=0/1 and dcp=0/1.
            with self.assertRaisesRegex(RuntimeError, "pcp coordinate"):
                self.resolve({})
            with self.assertRaisesRegex(RuntimeError, "dcp coordinate"):
                self.resolve({}, storage_config=_storage_config())

    def test_dcp_carried_by_the_storage_config_is_used(self):
        # Current SGLang passes dcp_size/dcp_rank in HiCacheStorageConfig.
        config = types.SimpleNamespace(
            tp_rank=1, tp_size=8, attn_cp_size=1, attn_cp_rank=0,
            dcp_size=2, dcp_rank=1)
        for api, context in ((_uninitialized, "failed"), (None, "missing")):
            sources = {}
            with (_parallel_api(api) if api else contextlib.nullcontext()):
                got = self.resolve({}, storage_config=config, sources=sources)
            self.assertEqual(got, ((1, 0), (2, 1), None))
            self.assertEqual(
                sources, {"pcp": "storage_config", "dcp": "storage_config",
                          "context": context})

    def test_context_whose_fields_raise_is_a_failed_context(self):
        class Uninitialized:
            attn_cp_size = 4
            attn_cp_rank = 1

            @property
            def attn_dcp_size(self):
                raise AssertionError("decode CP group is not initialized")

            attn_dcp_rank = attn_dcp_size
            attn_tp_rank = 0

        with _parallel_api(Uninitialized):
            # The DCP coordinate is unknown: refuse, as for get_parallel
            # itself raising.
            with self.assertRaisesRegex(RuntimeError, "dcp coordinate"):
                self.resolve({}, storage_config=_storage_config())
            # With the coordinates given elsewhere it resolves, and nothing
            # is taken from the failed context (not even attn_tp_rank).
            sources = {}
            got = self.resolve(
                {"dcp_size": 2, "dcp_rank": 1},
                storage_config=_storage_config(attn_cp_size=2, attn_cp_rank=1),
                sources=sources)
        self.assertEqual(got, ((2, 1), (2, 1), None))
        self.assertEqual(sources, {"pcp": "storage_config",
                                   "dcp": "extra_config", "context": "failed"})

    def test_storage_config_axis_needs_both_size_and_rank(self):
        # A size without a rank is not a coordinate; never rank 0 by default.
        config = types.SimpleNamespace(
            tp_rank=1, tp_size=8, attn_cp_size=1, attn_cp_rank=0, dcp_size=2)
        with _parallel_api(_uninitialized):
            with self.assertRaisesRegex(RuntimeError, "dcp coordinate"):
                self.resolve({}, storage_config=config)

    def test_a_given_probe_is_used_and_not_repeated(self):
        def probed_again():
            raise AssertionError("probed twice")

        with _parallel_api(probed_again):
            got = self.resolve({}, probe=(None, None),
                               storage_config=_storage_config())
        self.assertEqual(got, ((1, 0), (1, 0), None))

    def test_mla_cp_from_the_storage_config_needs_an_explicit_layout(self):
        # Without the API, attn_cp_size>1 now reaches the CP layout check.
        pcp, dcp, _rank = self.resolve(
            {}, storage_config=_storage_config(attn_cp_size=2, attn_cp_rank=1))
        with self.assertRaisesRegex(Exception, "prefill_cp_storage_layout"):
            dfkv_hicache._resolve_prefill_cp_storage_layout(
                {}, is_mla=True, pcp_size=pcp[0], dcp_size=dcp[0],
                parallel=None)

    def test_api_present_but_failing_accepts_explicit_coordinates(self):
        sources = {}
        with _parallel_api(_uninitialized):
            pcp, dcp, attn_tp_rank = self.resolve(
                {"dcp_size": 2, "dcp_rank": 1},
                storage_config=_storage_config(attn_cp_size=4, attn_cp_rank=2),
                sources=sources)
        self.assertEqual((pcp, dcp, attn_tp_rank), ((4, 2), (2, 1), None))
        self.assertEqual(
            sources, {"pcp": "storage_config", "dcp": "extra_config",
                      "context": "failed"})

    def test_build_without_the_api_takes_pcp_from_the_storage_config(self):
        # The test shim has no parallel-context module at all.
        sources = {}
        pcp, dcp, attn_tp_rank = self.resolve(
            {}, storage_config=_storage_config(attn_cp_size=4, attn_cp_rank=3),
            sources=sources)
        self.assertEqual((pcp, dcp, attn_tp_rank), ((4, 3), (1, 0), None))
        self.assertEqual(sources, {"pcp": "storage_config", "dcp": "default",
                                   "context": "missing"})

    def test_build_without_the_api_and_no_cp_is_unsharded(self):
        sources = {}
        self.assertEqual(
            self.resolve({}, storage_config=_storage_config(),
                         sources=sources),
            ((1, 0), (1, 0), None))
        self.assertEqual(self.resolve({}), ((1, 0), (1, 0), None))

    def test_invalid_storage_config_axis_is_rejected(self):
        with self.assertRaises(ValueError):
            self.resolve(
                {}, storage_config=_storage_config(attn_cp_size=4,
                                                   attn_cp_rank=4))

    def test_available_context_is_still_the_source(self):
        context = types.SimpleNamespace(
            attn_cp_size=8, attn_cp_rank=3, attn_dcp_size=2, attn_dcp_rank=1,
            attn_tp_rank=0)
        sources = {}
        with _parallel_api(lambda: context):
            got = self.resolve(
                {}, storage_config=_storage_config(), sources=sources)
        self.assertEqual(got, ((8, 3), (2, 1), 0))
        self.assertEqual(
            sources, {"pcp": "parallel_context", "dcp": "parallel_context",
                      "context": "available"})

    def test_probe_tells_a_missing_api_from_a_failing_one(self):
        self.assertEqual(dfkv_hicache._probe_parallel_context(), (None, None))
        with _parallel_api(_uninitialized):
            context, failure = dfkv_hicache._probe_parallel_context()
        self.assertIsNone(context)
        self.assertIsInstance(failure, AssertionError)

    def test_fallback_is_counted(self):
        metrics = dfkv_hicache._Metrics(0)
        metrics.on_parallel_context_fallback()
        self.assertEqual(metrics._c["parallel_context_fallbacks"], 1)


class _DcpPool:
    def __init__(self, dcp_size):
        self.page_size = 4
        self.dcp_size = dcp_size


class PoolDcpCrossCheck(unittest.TestCase):
    """A pool laid out for decode CP contradicts coordinates without it."""

    def test_pool_with_another_dcp_width_is_refused(self):
        st = _plugin(dcp_size=1, _coordinate_sources={"dcp": "default"})
        with self.assertRaisesRegex(RuntimeError, "dcp_size=2"):
            st.register_mem_host_pool_v2(_DcpPool(2), "state")
        st.transport_mode = "tcp"
        with self.assertRaisesRegex(RuntimeError, "dcp_size=2"):
            st.register_mem_pool_host(_DcpPool(2))

    def test_matching_or_absent_width_passes(self):
        st = _plugin(dcp_size=2, dcp_rank=1)
        st._check_pool_dcp(_DcpPool(2), "pool")
        st._check_pool_dcp(object(), "pool")   # e.g. a state pool, page 1
        st._check_pool_dcp(_DcpPool(1), "pool")


class _WriteOnceStore(_ObjectStore):
    """libdfkv as the nodes behave: a PUT of a present key keeps the stored
    value; an exact GET of a key stored with another length reports
    LENGTH_MISMATCH; REMOVE drops a key. Keys in `refused` read INVALID,
    as under this process's block bound or a node's refusal."""

    def __init__(self):
        super().__init__()
        self.removed = []
        self.refused = set()

    def dfkv_batch_put(self, _h, karr, klens, _parr, sarr, n, out):
        for i in range(n):
            self.objects.setdefault(self._key(karr, klens, i), sarr[i])
            out[i] = 1
        return 0

    def dfkv_batch_get_st(self, _h, karr, klens, _parr, sarr, n, out, st):
        for i in range(n):
            have = self.objects.get(self._key(karr, klens, i))
            out[i] = int(have == sarr[i])
            st[i] = (0 if out[i] else 1 if have is None else 8)
            if self._key(karr, klens, i) in self.refused:
                out[i], st[i] = 0, 5
        return 0

    def dfkv_batch_remove(self, _h, karr, klens, n, out):
        for i in range(n):
            key = self._key(karr, klens, i)
            self.removed.append(key)
            out[i] = int(self.objects.pop(key, None) is not None)
        return 0


class LengthMismatchHeal(unittest.TestCase):
    """HIC-26: a key stored with another length than this process reads was
    reported present by the backup's existence gate and never rewritten, so
    the page was recomputed on every read. It is now rewritten once per key
    per process; later mismatches of that key are only counted."""

    def _plugin(self, store, gate=True):
        st = _plugin(is_mla=False, _lib=store, transport_mode="tcp",
                     _backup_exist_gate=gate, _put_retry_recovered=0,
                     _registered_regions=set(), _bind_runtime_layout=False)
        st.register_mem_pool_host(_HostPool(components=2, nbytes=4096))
        return st

    def _poison(self, store, st, size=2048):
        for key in st._keys("page"):
            store.objects[key] = size

    def test_a_key_of_another_length_is_rewritten_by_the_next_backup(self):
        for size in (2048, 8192):  # shorter and larger than the read
            for gate in (True, False):
                with self.subTest(size=size, gate=gate):
                    store = _WriteOnceStore()
                    st = self._plugin(store, gate)
                    self._poison(store, st, size)
                    self.assertEqual(st.batch_get_v1(["page"], [0]), [False])
                    self.assertEqual(st.batch_set_v1(["page"], [0]), [True])
                    self.assertEqual(st.batch_get_v1(["page"], [0]), [True])
                    self.assertEqual(sorted(store.removed),
                                     sorted(st._keys("page")))

    def test_a_key_is_rewritten_once_then_only_counted(self):
        store = _WriteOnceStore()
        st = self._plugin(store)
        with self.assertLogs(dfkv_hicache._log, "WARNING") as logs:
            for _round in range(3):
                # Another layout writes its object back each round.
                self._poison(store, st)
                self.assertEqual(st.batch_get_v1(["page"], [0]), [False])
                st.batch_set_v1(["page"], [0])
        self.assertEqual(len(store.removed), 2)  # k and v, once
        self.assertEqual(st._metrics._c.get("length_mismatch_keys", 0), 6)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("model_revision", logs.output[0])

    def test_an_invalid_read_never_removes(self):
        # INVALID is no evidence of a stored length: this process's block
        # bound, a bad buffer or a node's refusal answer it too.
        store = _WriteOnceStore()
        st = self._plugin(store)
        st.batch_set_v1(["page"], [0])
        store.refused.update(st._keys("page"))
        self.assertEqual(st.batch_get_v1(["page"], [0]), [False])
        st.batch_set_v1(["page"], [0])
        self.assertEqual(store.removed, [])
        self.assertEqual(st._metrics._c.get("length_mismatch_keys", 0), 0)

    def test_a_key_corrected_or_gone_before_the_backup_is_not_removed(self):
        for fix in ("rewritten", "removed", "now_refused"):
            with self.subTest(fix=fix):
                store = _WriteOnceStore()
                st = self._plugin(store)
                self._poison(store, st)
                self.assertEqual(st.batch_get_v1(["page"], [0]), [False])
                for key in st._keys("page"):
                    if fix == "rewritten":
                        store.objects[key] = 4096
                    elif fix == "removed":
                        del store.objects[key]
                    else:
                        store.refused.add(key)
                st.batch_set_v1(["page"], [0])
                self.assertEqual(store.removed, [])

    def test_the_reread_goes_through_one_bounded_scratch_buffer(self):
        class Recording(_WriteOnceStore):
            def __init__(self):
                super().__init__()
                self.reads = []

            def dfkv_batch_get_st(self, h, karr, klens, parr, sarr, n, out, st):
                self.reads.append([(parr[i], sarr[i]) for i in range(n)])
                return super().dfkv_batch_get_st(
                    h, karr, klens, parr, sarr, n, out, st)

        store = Recording()
        st = self._plugin(store)
        st._HEAL_REREAD_BYTES = 4096   # one 4096-byte object per chunk
        self._poison(store, st)        # k and v, 4096 bytes each
        st.batch_get_v1(["page"], [0])
        del store.reads[:]
        st.batch_set_v1(["page"], [0])
        self.assertEqual(len(store.reads), 2, "two chunks")
        spans = {ptr for chunk in store.reads for ptr, _size in chunk}
        self.assertEqual(len(spans), 1, "the same scratch buffer")
        self.assertNotEqual(spans, {0x1000}, "not the write's source")
        self.assertEqual(len(store.removed), 2)

    def test_a_present_key_of_the_right_length_is_not_touched(self):
        store = _WriteOnceStore()
        st = self._plugin(store)
        st.batch_set_v1(["page"], [0])
        self.assertEqual(st.batch_get_v1(["page"], [0]), [True])
        st.batch_set_v1(["page"], [0])
        self.assertEqual(store.removed, [])
        self.assertEqual(st._metrics._c.get("length_mismatch_keys", 0), 0)

    def test_side_pool_read_heals_too(self):
        store = _WriteOnceStore()
        st = self._plugin(store)
        st._pool_component_names = {"state": ("all",)}
        st._pool_replicated = {"state": False}
        st.registered_pools = {"state": _HostPool(components=1, nbytes=512)}
        tr = types.SimpleNamespace(name="state", keys=["page"],
                                   host_indices=[0])
        for key in st._pool_keys("state", "page"):
            store.objects[key] = 100
        self.assertEqual(st._v2_io([tr], putting=False)[0]["state"], [False])
        st._v2_io([tr], putting=True)
        self.assertEqual(st._v2_io([tr], putting=False)[0]["state"], [True])

    def test_device_read_of_another_length_heals_the_device_write(self):
        class SgStore(_WriteOnceStore):
            def dfkv_batch_put_sg(self, _h, karr, klens, _p, sarr, nb, n, out):
                for i in range(n):
                    size = sum(sarr[i][j] for j in range(nb[i]))
                    self.objects.setdefault(self._key(karr, klens, i), size)
                    out[i] = 1
                return 0

            def dfkv_batch_get_auto_sg_st(self, _h, karr, klens, _p, carr,
                                          nb, n, hit, length, st):
                for i in range(n):
                    cap = sum(carr[i][j] for j in range(nb[i]))
                    have = self.objects.get(self._key(karr, klens, i))
                    ok = have is not None and have <= cap
                    hit[i], length[i] = int(ok), have if ok else 0
                    st[i] = 0 if ok else 1 if have is None else 8
                    if self._key(karr, klens, i) in self.refused:
                        hit[i], length[i], st[i] = 0, 0, 5
                return 0

            def dfkv_batch_get_auto_sg(self, *args):
                return self.dfkv_batch_get_auto_sg_st(
                    *args, (ctypes.c_uint8 * args[6])())

        for stored in (100, 1000):  # shorter (a short hit) and larger
            with self.subTest(stored=stored):
                store = SgStore()
                st = self._plugin(store)
                key = b"group-0"
                store.objects[key] = stored
                with unittest.mock.patch.object(dfkv_hicache, "_gpu_load_fence"):
                    hits, lens = st._batch_get_sg([key], [[0x1000]], [[512]])
                self.assertFalse(hits[0] == 1 and lens[0] >= 512)
                st._put_sg_flat_impl([key], [[0x1000]], [[512]])
                self.assertEqual(store.objects[key], 512)
                self.assertEqual(store.removed, [key])
        with self.subTest(stored="refused"):
            store = SgStore()
            st = self._plugin(store)
            store.objects[key] = 512
            store.refused.add(key)
            self.assertEqual(st._batch_get_sg([key], [[0x1000]], [[512]]),
                             ([0], [0]))
            st._put_sg_flat_impl([key], [[0x1000]], [[512]])
            self.assertEqual(store.removed, [])


if __name__ == "__main__":
    unittest.main()
