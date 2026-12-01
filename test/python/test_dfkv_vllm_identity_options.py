"""What the vLLM object identity binds beyond the bytes' layout.

* Key schema v3: the namespace carries no compute topology. An object key
  names the share of a block it holds (``key_shard``): nothing for a full
  replica, the TP share with the number of distinct shares, PCP/DCP token
  shards, and a PP stage's absolute layers. The DP size is in neither.
* The weights version fell back to the model path: for a local directory
  that does not change when other weights are put there. Now a warning, or an
  error with ``require_model_revision``.

Runs on the stand-ins of test_dfkv_vllm_worker.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_dfkv_vllm_worker  # noqa: E402,F401  (installs the stand-ins)

from dfkv_vllm import worker as worker_module  # noqa: E402
from dfkv_vllm.data import KeyMetadata, key_affixes, key_shard  # noqa: E402


def _md(**kw) -> KeyMetadata:
    base = dict(model_name="m", dp_size=1, dp_rank=-1, tp_size=8, tp_rank=-1,
                pcp_size=1, pcp_rank=0, dcp_size=1, dcp_rank=0,
                pp_size=1, pp_rank=0)
    base.update(kw)
    return KeyMetadata(**base)


class KeySchemaV3(unittest.TestCase):
    def test_replica_keys_ignore_tp_and_dp(self) -> None:
        self.assertEqual(key_affixes(_md(tp_size=8, dp_size=2)),
                         key_affixes(_md(tp_size=1, dp_size=8)))
        self.assertEqual(key_shard(_md()), ())

    def test_a_kv_head_share_is_the_same_across_tp_sizes(self) -> None:
        # 4 KV heads: TP8 ranks 2 and 3 hold head 1, as TP4 rank 1 does.
        self.assertEqual(worker_module._tp_shares(8, 4), 4)
        self.assertEqual(worker_module._tp_shares(4, 4), 4)
        stripe = worker_module._key_stripe_identity(
            tp_rank=3, tp_size=8, pcp_rank=0, pcp_size=1, dcp_rank=0,
            dcp_size=1, num_kv_heads=4, use_mla=False)
        self.assertEqual(stripe.tp_rank, 1)
        tp8 = _md(tp_size=8, tp_rank=stripe.tp_rank, tp_shares=4)
        tp4 = _md(tp_size=4, tp_rank=1, tp_shares=4)
        self.assertEqual(key_affixes(tp8), key_affixes(tp4))
        self.assertEqual(key_shard(tp8), (("tp", 4, 1),))

    def test_a_head_split_names_its_split_size(self) -> None:
        # 8 KV heads: rank 1 of TP8 holds head 1, rank 1 of TP4 heads 2-3.
        self.assertEqual(worker_module._tp_shares(8, 8), 8)
        self.assertEqual(worker_module._tp_shares(4, 8), 4)
        self.assertNotEqual(
            key_affixes(_md(tp_size=8, tp_rank=1, tp_shares=8)),
            key_affixes(_md(tp_size=4, tp_rank=1, tp_shares=4)))
        # MQA (one KV head) is a replica across TP.
        self.assertEqual(worker_module._tp_shares(8, 1), 1)
        self.assertEqual(key_shard(_md(tp_rank=0, tp_shares=1)), ())

    def test_token_shards_and_stage_layers_stay_in_the_key(self) -> None:
        self.assertEqual(key_shard(_md(pcp_size=2, pcp_rank=1)),
                         (("pcp", 2, 1),))
        self.assertEqual(key_shard(_md(dcp_size=4, dcp_rank=3)),
                         (("dcp", 4, 3),))
        self.assertEqual(
            key_shard(_md(pp_size=2, pp_rank=1, layers=(30, 61))),
            (("layers", 30, 61),))
        with self.assertRaisesRegex(ValueError, "layer range"):
            key_shard(_md(pp_size=2, pp_rank=1))


class ModelRevision(unittest.TestCase):
    def _config(self, model, revision=None, commit=None):
        return SimpleNamespace(
            model=model, revision=revision,
            hf_config=SimpleNamespace(_commit_hash=commit),
        )

    def test_a_known_version_is_used(self) -> None:
        resolve = worker_module._resolve_model_revision
        self.assertEqual(resolve({"model_revision": "v3"}, self._config("org/m", "r")), "v3")
        self.assertEqual(resolve({}, self._config("org/m", "r", "c")), "r")
        self.assertEqual(resolve({}, self._config("org/m", None, "c")), "c")

    def test_a_hub_id_without_version_falls_back_quietly(self) -> None:
        with self.assertNoLogs(worker_module.logger, level=logging.WARNING):
            self.assertEqual(
                worker_module._resolve_model_revision({}, self._config("org/m")),
                "org/m",
            )

    def test_a_local_path_without_version_warns_or_fails(self) -> None:
        with tempfile.TemporaryDirectory() as path:
            with self.assertLogs(worker_module.logger, level=logging.WARNING) as logs:
                self.assertEqual(
                    worker_module._resolve_model_revision({}, self._config(path)),
                    path,
                )
            self.assertIn("model_revision", logs.output[0])
            with self.assertRaises(ValueError):
                worker_module._resolve_model_revision(
                    {"require_model_revision": "true"}, self._config(path))
            # An explicit version settles it.
            self.assertEqual(
                worker_module._resolve_model_revision(
                    {"require_model_revision": "true", "model_revision": "w1"},
                    self._config(path)),
                "w1",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
