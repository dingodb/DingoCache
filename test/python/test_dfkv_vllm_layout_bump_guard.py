"""Guard: the vLLM namespace keeps per-rank object sizes out (key schema v3).

Up to ``vllm-multiwr-v4`` the plan was to bind each group's object size
(``logical_bytes_per_block``) into the namespace at the next layout bump.
Key schema v3 decided against it: that size is one rank's share, so it
differs across TP sizes and would split the namespace of one model by
compute topology. The share is named in the object key instead
(``key_shard``), and a length mismatch is still caught on load. This test
fails if the namespace binds the per-rank size again. Runs on the
stand-ins of test_dfkv_vllm_worker.
"""

from __future__ import annotations

import ast
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_dfkv_vllm_worker  # noqa: E402,F401  (installs the stand-ins)


WORKER = (
    Path(__file__).resolve().parents[2]
    / "integration" / "vllm" / "src" / "dfkv_vllm" / "worker.py"
)

def _namespace_layout_fields() -> set[str]:
    tree = ast.parse(WORKER.read_text())
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "canonical_namespace"
        ):
            for keyword in node.keywords:
                if keyword.arg == "layout_fields" and isinstance(keyword.value, ast.Dict):
                    return {
                        k.value for k in keyword.value.keys
                        if isinstance(k, ast.Constant)
                    }
    raise AssertionError("canonical_namespace(layout_fields={...}) not found in worker.py")


class LayoutBumpGuard(unittest.TestCase):
    def test_namespace_binds_the_key_schema_not_per_rank_sizes(self) -> None:
        fields = _namespace_layout_fields()
        self.assertIn("key_schema", fields)
        for per_rank in ("logical_bytes_per_block", "num_kv_heads",
                         "num_layers", "pcp_size", "dcp_size"):
            self.assertNotIn(per_rank, fields)
