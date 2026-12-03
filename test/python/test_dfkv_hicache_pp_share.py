"""pp_share_boundaries: instances of different PP sizes share pages.

Each page is stored as one object per segment between consecutive edges,
keyed by the segment's absolute layer range. A stock PP stage keys its
objects by its own layer range, so a stage whose range is one segment is a
stock stage byte for byte, and a PP1 instance cut on the stage edges reads
and writes the stages' objects. Spawns real dfkv_server nodes like
test_dfkv_hicache; no torch or GPU.
"""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "integration", "hicache"))

from sglang.srt.mem_cache.hicache_storage import (  # noqa: E402
    HiCacheStorageConfig, PoolTransfer)
import dfkv_hicache  # noqa: E402
from dfkv_common import shard_key  # noqa: E402
import test_dfkv_hicache as base  # noqa: E402
from test_dfkv_hicache import FakeMlaPool, SERVER_BIN  # noqa: E402

PAGE = 64
STRIDE = 256  # bytes of one layer in one page


class LayerPool(FakeMlaPool):
    """A page_first_direct MLA host pool of one PP stage: ``layers`` layers
    a page, the last ``layers - target`` of them a fused MTP draft."""

    def __init__(self, layers, target=None, start=0,
                 layout="page_first_direct", pages=2):
        super().__init__(pages, layers * STRIDE, PAGE)
        self.layout = layout
        self.layer_num = layers
        self.target_layer_num = layers if target is None else target
        self.start_layer = start

    def fill(self, page, first_layer):
        """Layer l of the page holds byte first_layer + l (a model-wide id)."""
        for l in range(self.layer_num):
            s = page * self.page_bytes + l * STRIDE
            self.buf[s:s + STRIDE] = first_layer + l

    def layer_bytes(self, page, l):
        s = page * self.page_bytes + l * STRIDE
        return bytes(self.buf[s:s + STRIDE])


class IndexerPool(LayerPool):
    """DSAIndexerPoolHost: only full-attention layers, compact on the host.
    ``mapping`` maps stage-local device layers (target, then draft) to host
    layers."""

    def __init__(self, mapping, target, start=0, pages=2):
        super().__init__(len(mapping), start=start, pages=pages)
        self._device_to_host_layer = dict(mapping)
        self._live_target_layers = [l for l in mapping if l < target]
        self._draft_device_layer_ids = [l for l in mapping if l >= target]
        self.target_layer_num = len(self._live_target_layers)


class PpShareKeyTest(unittest.TestCase):
    """Keys only: no server or native library."""

    def _keyonly(self, edges=None, pp_size=1, layers=None):
        st = dfkv_hicache.DfkvHiCache.__new__(dfkv_hicache.DfkvHiCache)
        st.tp_rank, st.tp_size, st.is_mla = 0, 8, True
        st.pp_size, st.pp_rank = pp_size, 0
        st.enable_pp = pp_size > 1
        st.pcp_size, st.pcp_rank, st.dcp_size, st.dcp_rank = 1, 0, 1, 0
        st.prefill_cp_storage_layout = None
        if layers is not None:
            st._pp_layers = layers
        st._pp_share = dfkv_hicache._pp_share_edges(edges)
        return st

    def test_edges_are_validated(self):
        self.assertIsNone(dfkv_hicache._pp_share_edges(None))
        self.assertEqual(dfkv_hicache._pp_share_edges([0, 39, 78]), (0, 39, 78))
        for bad in ([39, 78], [0], [0, 39, 39, 78], [0, 40, 39, 78],
                    [0, "39", 78], [0, 39.0, 78], [0, True, 78], "0,39,78", 78):
            with self.assertRaises(ValueError, msg=repr(bad)):
                dfkv_hicache._pp_share_edges(bad)

    def test_misspelt_key_fails_startup(self):
        cfg = {"interface_v1": 1, "model_revision": "m",
               "pp_share_boundary": [0, 4, 8]}
        with self.assertRaises(ValueError):
            dfkv_hicache._validate_extra_config(cfg)

    def test_pp1_segments_are_the_stock_stage_keys(self):
        pp1 = self._keyonly([0, 4, 8])
        stage0 = self._keyonly(pp_size=2, layers=(0, 4))
        stage1 = self._keyonly(pp_size=2, layers=(4, 8))
        self.assertEqual(pp1._keys("h"), stage0._keys("h") + stage1._keys("h"))
        self.assertEqual(stage1._keys("h"), [shard_key(
            "h", pool="kv", shard=(("layers", 4, 8),), component="all")])

    def test_stage_on_one_segment_keeps_stock_keys(self):
        stock = self._keyonly(pp_size=2, layers=(4, 8))
        shared = self._keyonly([0, 4, 8], pp_size=2, layers=(4, 8))
        self.assertEqual(shared._keys("h"), stock._keys("h"))

    def test_finer_grid_cuts_a_stage(self):
        st = self._keyonly([0, 4, 6, 8], pp_size=2, layers=(4, 8))
        self.assertEqual(st._keys("h"), [
            shard_key("h", pool="kv", shard=(("layers", b, e),),
                      component="all") for b, e in ((4, 6), (6, 8))])
        self.assertEqual(st._sub(), 2)

    def test_whole_model_segment_is_the_stock_pp1_key(self):
        self.assertEqual(self._keyonly([0, 8])._keys("h"),
                         self._keyonly()._keys("h"))

    def test_stage_off_the_edges_fails(self):
        st = self._keyonly([0, 4, 8], pp_size=4, layers=(2, 4))
        with self.assertRaisesRegex(RuntimeError, "not both edges"):
            st._keys("h")


@unittest.skipUnless(os.path.exists(SERVER_BIN), "dfkv_server not built")
class PpShareServerTest(unittest.TestCase):
    """Writes and reads against a real dfkv_server."""

    setUpClass = classmethod(base.DingoFSHiCacheTest.setUpClass.__func__)
    tearDownClass = classmethod(base.DingoFSHiCacheTest.tearDownClass.__func__)
    _node = base.DingoFSHiCacheTest._node

    def setUp(self):
        self.members, _, _ = self._node("pps")

    def _plugin(self, pool=None, edges=None, pp_rank=0, pp_size=1,
                revision="pp-share-rev"):
        extra = {"members": self.members, "interface_v1": 1,
                 "model_revision": revision}
        if edges is not None:
            extra["pp_share_boundaries"] = edges
        cfg = HiCacheStorageConfig(
            tp_rank=0, tp_size=8, is_mla_model=True, model_name="glm-pp",
            pp_rank=pp_rank, pp_size=pp_size, extra_config=extra)
        st = dfkv_hicache.DfkvHiCache(cfg, cfg.extra_config)
        if pool is not None:
            st.register_mem_pool_host(pool)
        return st

    @staticmethod
    def _idx(page=0):
        return list(range(page * PAGE, (page + 1) * PAGE))

    def test_pp1_writes_what_stock_stages_read(self):
        pool = LayerPool(9, target=8)  # 8 layers + a fused MTP draft
        pool.fill(0, 10)
        writer = self._plugin(pool, edges=[0, 4, 8])
        self.assertEqual(writer.batch_set_v1(["p"], self._idx()), [True])
        s0 = LayerPool(4, start=0)
        s1 = LayerPool(5, target=4, start=4)
        st0 = self._plugin(s0, pp_rank=0, pp_size=2)
        st1 = self._plugin(s1, pp_rank=1, pp_size=2)
        self.assertEqual(st0.batch_get_v1(["p"], self._idx()), [True])
        self.assertEqual(st1.batch_get_v1(["p"], self._idx()), [True])
        for l in range(4):
            self.assertEqual(s0.layer_bytes(0, l), pool.layer_bytes(0, l))
        for l in range(5):  # target layers 4..7, then the draft
            self.assertEqual(s1.layer_bytes(0, l), pool.layer_bytes(0, 4 + l))

    def test_stock_stages_write_what_pp1_reads(self):
        s0 = LayerPool(4, start=0)
        s1 = LayerPool(5, target=4, start=4)
        s0.fill(0, 30)
        s1.fill(0, 34)
        self.assertEqual(self._plugin(s0, pp_rank=0, pp_size=2)
                         .batch_set_v1(["q"], self._idx()), [True])
        pool = LayerPool(9, target=8)
        reader = self._plugin(pool, edges=[0, 4, 8])
        # Half the page is not a page: one stage alone is a miss.
        self.assertEqual(reader.batch_exists(["q"]), 0)
        self.assertEqual(self._plugin(s1, pp_rank=1, pp_size=2)
                         .batch_set_v1(["q"], self._idx()), [True])
        self.assertEqual(reader.batch_exists(["q"]), 1)
        self.assertEqual(reader.batch_get_v1(["q"], self._idx()), [True])
        for l in range(9):
            self.assertEqual(pool.layer_bytes(0, l), bytes([30 + l]) * STRIDE)

    def test_pp2_and_pp4_share_on_a_common_grid(self):
        edges = [0, 2, 4, 6, 8]
        pp2 = LayerPool(4, start=4)
        pp2.fill(0, 50)
        self.assertEqual(
            self._plugin(pp2, edges=edges, pp_rank=1, pp_size=2)
            .batch_set_v1(["g"], self._idx()), [True])
        for rank, start in ((2, 4), (3, 6)):
            pool = LayerPool(2, start=start)
            st = self._plugin(pool, edges=edges, pp_rank=rank, pp_size=4)
            self.assertEqual(st.batch_get_v1(["g"], self._idx()), [True])
            for l in range(2):
                self.assertEqual(pool.layer_bytes(0, l),
                                 bytes([50 + start - 4 + l]) * STRIDE)

    def test_sparse_indexer_and_draft_follow_their_layers(self):
        # Full-attention layers 0, 1, 2 and 6 of 8, then the draft (device 8).
        kv = LayerPool(9, target=8)
        ix = IndexerPool({0: 0, 1: 1, 2: 2, 6: 3, 8: 4}, target=8)
        kv.fill(0, 10)
        ix.fill(0, 100)
        writer = self._plugin(edges=[0, 4, 8])
        writer.register_mem_host_pool_v2(kv, "kv")
        writer.register_mem_host_pool_v2(ix, "indexer")
        trs = [PoolTransfer(name="kv", host_indices=self._idx(), keys=["s"]),
               PoolTransfer(name="indexer", host_indices=self._idx(),
                            keys=["s"])]
        self.assertEqual(writer.batch_set_v2(trs),
                         {"kv": [True], "indexer": [True]})
        # Stock stage 1: device layers are stage-local (layer 6 is 2, the
        # draft 4).
        kv1 = LayerPool(5, target=4, start=4)
        ix1 = IndexerPool({2: 0, 4: 1}, target=4, start=4)
        st1 = self._plugin(pp_rank=1, pp_size=2)
        st1.register_mem_host_pool_v2(kv1, "kv")
        st1.register_mem_host_pool_v2(ix1, "indexer")
        self.assertEqual(st1.batch_get_v2(trs),
                         {"kv": [True], "indexer": [True]})
        self.assertEqual(ix1.layer_bytes(0, 0), ix.layer_bytes(0, 3))
        self.assertEqual(ix1.layer_bytes(0, 1), ix.layer_bytes(0, 4))
        self.assertEqual(
            st1.batch_exists_v2(["s"], [trs[1]]).kv_hit_pages, 1)

    def test_segment_without_indexer_layers_fails(self):
        writer = self._plugin(LayerPool(8), edges=[0, 3, 4, 8])
        with self.assertRaisesRegex(RuntimeError, "physical layout"):
            writer.register_mem_host_pool_v2(
                IndexerPool({0: 0, 1: 1, 2: 2, 6: 3}, target=8), "indexer")

    def test_hybrid_state_pool_fails(self):
        # A KDA/Mamba state pool means the pools number layers per stage:
        # there are no absolute layers to cut segments at.
        st = self._plugin(LayerPool(8), edges=[0, 4, 8])
        with self.assertRaisesRegex(RuntimeError, "physical layout") as ctx:
            st.register_mem_host_pool_v2(
                base.FakeHybridStatePool(1, 64, 32), "mamba")
        self.assertIn("absolute layer numbers", str(ctx.exception.__cause__))

    def test_page_first_fails(self):
        with self.assertRaisesRegex(RuntimeError, "page_first_direct"):
            self._plugin(LayerPool(8, layout="page_first"), edges=[0, 4, 8])

    def test_draft_outside_the_last_layers_fails(self):
        with self.assertRaisesRegex(RuntimeError, "draft"):
            self._plugin(LayerPool(5, target=4, start=0), edges=[0, 4, 8],
                         pp_rank=0, pp_size=2)

    def test_layer_count_must_match_the_last_edge(self):
        with self.assertRaisesRegex(RuntimeError, "target layers"):
            self._plugin(LayerPool(8), edges=[0, 4, 10])

    def test_device_direct_and_single_object_apis_refuse(self):
        with patch.dict(os.environ, {"SGLANG_HICACHE_L2_BYPASS": "1"}):
            with self.assertRaisesRegex(RuntimeError, "device-direct"):
                self._plugin(edges=[0, 4, 8])
        st = self._plugin(LayerPool(8), edges=[0, 4, 8])
        self.assertFalse(st.supports_device_transfer())
        with self.assertRaisesRegex(RuntimeError, "segments"):
            st.set("k", b"x")
        with self.assertRaisesRegex(RuntimeError, "segments"):
            st.get("k")

    def test_off_by_default_keeps_one_object_a_page(self):
        pool = LayerPool(8)
        pool.fill(0, 7)
        st = self._plugin(pool)
        self.assertEqual(st._sub(), 1)
        self.assertEqual(st.batch_set_v1(["o"], self._idx()), [True])
        whole = self._plugin(LayerPool(8), edges=[0, 8])
        self.assertEqual(whole.batch_exists(["o"]), 1)


if __name__ == "__main__":
    unittest.main()
