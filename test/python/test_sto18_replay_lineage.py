"""Deterministic offline bounds for declared vLLM parent lineage."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
# Reuse the existing CPU-only import stand-ins, not replacement worker logic.
import test_dfkv_vllm_worker  # noqa: E402,F401

sys.path.insert(0, str(ROOT / "integration" / "common" / "src"))
sys.path.insert(0, str(ROOT / "integration" / "vllm" / "src"))
sys.path.insert(0, str(ROOT / "integration" / "vllm" / "tests"))
from _coordinator_fake import fake_coordinator  # noqa: E402
from dfkv_common.replay_lineage import project_replay_lineage  # noqa: E402
from dfkv_common import replay_trace as rt  # noqa: E402
from dfkv_common.replay_trace import block_key_filename  # noqa: E402
from dfkv_vllm.data import KeyMetadata, PoolKey, ReqMeta, ChunkedTokenDatabase  # noqa: E402
from dfkv_vllm.worker import KVCacheStoreSendingThread  # noqa: E402

NAMESPACE = b"sto18-offline-lineage-test"
BLOCK = 4
MISSING = object()


def _digest(label):
    return hashlib.sha256(label.encode("ascii")).digest()


def _metadata():
    return KeyMetadata(
        model_name="lineage", dp_size=1, dp_rank=-1,
        tp_size=1, tp_rank=0, pcp_size=1, pcp_rank=0,
        dcp_size=1, dcp_rank=0, pp_size=1, pp_rank=0,
    )


def _object_key(child):
    # This is the exact producer used by the real worker, not a test codec.
    return PoolKey(_metadata(), child.hex()).to_bytes()


def _native(child):
    return block_key_filename(NAMESPACE, _object_key(child))


def _object(child, parent=None, *, source="vllm_block_event", object_key=MISSING):
    result = {
        "source_kind": source,
        "object_key": _object_key(child) if object_key is MISSING else object_key,
        "block_hashes": [child],
    }
    if parent is not MISSING:
        result["parent_block_hash"] = parent
    return result


def _request(request_id, objects):
    return {"request_id": request_id, "objects": objects}


def _history(*native_keys):
    return [{"state": "known", "native_key": key} for key in native_keys]


def _project(requests, history, **kwargs):
    return project_replay_lineage(requests, history, key_namespace=NAMESPACE, **kwargs)


def _only(manifest):
    assert len(manifest["records"]) == 1, manifest
    return manifest["records"][0]


class _MemoryStore:
    def __init__(self):
        self.put_keys = []

    def batch_exist(self, keys):
        return [0] * len(keys)

    def batch_put_sg(self, keys, _ptrs, _sizes):
        self.put_keys.append(list(keys))
        return [0] * len(keys)


class _RetryOnceStore(_MemoryStore):
    def __init__(self):
        super().__init__()
        self._failed = False

    def batch_put_sg(self, keys, ptrs, sizes):
        if not self._failed:
            self._failed = True
            self.put_keys.append(list(keys))
            return [1] * len(keys)
        return super().batch_put_sg(keys, ptrs, sizes)


class ReplayLineageTest(unittest.TestCase):
    def test_real_worker_event_none_is_root_and_parent_key_matches_pool_key(self):
        hashes = [_digest("event-0"), _digest("event-1")]
        db = ChunkedTokenDatabase(_metadata(), BLOCK)
        db.set_seg_layout([(0x1000, 8, 8)])
        store = _MemoryStore()
        sender = KVCacheStoreSendingThread(
            store,
            fake_coordinator(BLOCK, store_mask=lambda n: [[True] * (n // BLOCK)]),
            [db], BLOCK, 0, 0, 1, "kv_producer", threading.Event(),
            enable_kv_event=True,
        )
        request = ReqMeta(
            req_id="real-source", token_len_chunk=2 * BLOCK,
            block_ids=([1, 2],), block_hashes=hashes, can_save=True,
            token_ids=list(range(2 * BLOCK)),
        )
        sender.add_stored_request(request)
        sender._handle_request(request)
        events = sender.get_kv_events()
        self.assertEqual(len(events), 2)
        self.assertIsNone(events[0].parent_block_hash)
        self.assertEqual(events[1].parent_block_hash, hashes[0])
        keys = store.put_keys[0]
        self.assertEqual(keys, [_object_key(value) for value in hashes])
        objects = [
            _object(hashes[0], None, object_key=keys[0]),
            _object(hashes[1], events[1].parent_block_hash, object_key=keys[1]),
        ]
        manifest = _project([_request("real-source", objects)], _history(_native(hashes[0])))
        self.assertEqual(manifest["manifest_state"], "established", manifest)
        root = next(item for item in manifest["records"] if item["relation"] == "root")
        child = next(item for item in manifest["records"] if item["relation"] == "parent")
        self.assertEqual(root["relation"], "root")
        self.assertIsNone(root["parent_native_key"])
        self.assertEqual(child["relation"], "parent")
        expected_parent = block_key_filename(NAMESPACE, _object_key(hashes[0]))
        self.assertEqual(child["parent_native_key"], expected_parent)
        self.assertEqual(child["child_native_key"], _native(hashes[1]))

    def _sender_with_trace(self, traces, store, db, *, events):
        writer = rt.ReplayTraceWriter(
            os.path.join(traces, "capture"), role="connector-vllm",
            key_namespace=NAMESPACE, initial_inventory_empty=True,
            max_bytes=1200)
        sender = KVCacheStoreSendingThread(
            store,
            fake_coordinator(BLOCK, store_mask=lambda n: [[True] * (n // BLOCK)]),
            [db], BLOCK, 0, 0, 1, "kv_producer", threading.Event(),
            enable_kv_event=events, replay_trace=writer,
        )
        return writer, sender

    def test_real_put_capture_binds_request_local_call_and_published_parent(self):
        hashes = [_digest("observed-0"), _digest("observed-1")]
        db = ChunkedTokenDatabase(_metadata(), BLOCK)
        db.set_seg_layout([(0x1000, 8, 8)])
        store = _MemoryStore()
        with tempfile.TemporaryDirectory(prefix="dfkv-vllm-lineage-") as traces:
            writer, sender = self._sender_with_trace(traces, store, db, events=True)
            request = ReqMeta(
                req_id="observed-request", token_len_chunk=2 * BLOCK,
                block_ids=([1, 2],), block_hashes=hashes, can_save=True,
                token_ids=list(range(2 * BLOCK)),
            )
            sender.add_stored_request(request)
            sender._handle_request(request)
            paths = writer.paths
            writer.close()
            report = rt.validate_replay_trace(paths)
            self.assertTrue(report["complete_for_replay"], report)
            self.assertEqual(report["vllm_connector_put_count"], 1)
            records = [json.loads(line) for path in paths
                       for line in Path(path).read_text().splitlines()]
            call = next(record for record in records
                        if record["record_type"] == "vllm_connector_put")
            self.assertEqual(call["request"], {
                "id": "observed-request",
                "authority": "vllm_req_meta_req_id",
                "save_generation": request.save_generation,
                "save_generation_scope": "connector_save_fence_only",
            })
            self.assertEqual(call["local_call"]["ordinal"], 0)
            self.assertEqual(call["local_call"]["scope"],
                             "connector_capture_local_not_native_receipt")
            self.assertEqual(call["local_call"]["native_receipt"], {
                "state": "unknown", "reason": "not_supplied_by_c_abi"})
            self.assertEqual(call["local_call"]["retry_ordinal"], {
                "state": "unknown", "reason": "not_supplied"})
            self.assertEqual(call["operation"], "batch_put_sg")
            self.assertEqual(len(call["items"]), 2)
            root, child = call["items"]
            self.assertEqual(root["source_kind"], "vllm_block_event")
            self.assertEqual(root["parent"], {
                "state": "root", "reason": None,
                "block_hash_hex": None, "native_key": None})
            self.assertEqual(child["source_kind"], "vllm_block_event")
            self.assertEqual(child["parent"]["state"], "parent")
            self.assertEqual(child["parent"]["block_hash_hex"], hashes[0].hex())
            self.assertEqual(child["parent"]["native_key"], _native(hashes[0]))
            self.assertEqual(root["block_key"], _native(hashes[0]))
            self.assertEqual(child["block_key"], _native(hashes[1]))
            raw = b"".join(Path(path).read_bytes() for path in paths)
            for forbidden in (b"object_key", b"token_ids", b"payload_bytes",
                              b"route_key", b"pointer"):
                self.assertNotIn(forbidden, raw)
            call["local_call"]["native_receipt"] = {
                "state": "known", "reason": None}
            invalid = Path(traces) / "invalid.jsonl"
            invalid.write_text("".join(
                json.dumps(record, separators=(",", ":")) + "\n"
                for record in records))
            report = rt.validate_replay_trace([invalid])
            self.assertFalse(report["complete_for_replay"])
            self.assertIn("unverified_vllm_native_receipt", report["errors"])

    def test_unpublished_events_stay_unknown_and_repeated_ops_are_not_merged(self):
        child_hash = _digest("reused-object")
        db = ChunkedTokenDatabase(_metadata(), BLOCK)
        db.set_seg_layout([(0x1000, 8, 8)])
        store = _MemoryStore()
        with tempfile.TemporaryDirectory(prefix="dfkv-vllm-local-calls-") as traces:
            writer, sender = self._sender_with_trace(traces, store, db, events=False)
            for _ in range(2):
                request = ReqMeta(
                    req_id="reused-request-id", token_len_chunk=BLOCK,
                    block_ids=([1],), block_hashes=[child_hash], can_save=True,
                )
                sender.add_stored_request(request)
                sender._handle_request(request)
                sender.delete_finished_stored_request(request.req_id)
            paths = writer.paths
            writer.close()
            report = rt.validate_replay_trace(paths)
            self.assertTrue(report["complete_for_replay"], report)
            self.assertEqual(report["vllm_connector_put_count"], 2)
            self.assertGreaterEqual(report["rotation_count"], 1)
            calls = [json.loads(line) for path in paths
                     for line in Path(path).read_text().splitlines()
                     if json.loads(line)["record_type"] == "vllm_connector_put"]
            self.assertEqual(len(calls), 2)
            self.assertEqual([call["request"]["id"] for call in calls],
                             ["reused-request-id", "reused-request-id"])
            self.assertEqual([call["local_call"]["ordinal"] for call in calls], [0, 1])
            self.assertNotEqual(calls[0]["local_call"]["id"],
                                calls[1]["local_call"]["id"])
            for call in calls:
                item = call["items"][0]
                self.assertEqual(item["block_key"], _native(child_hash))
                self.assertEqual(item["source_kind"], "connector_put_object")
                self.assertEqual(item["parent"], {
                    "state": "unknown",
                    "reason": "no_published_vllm_block_event",
                    "block_hash_hex": None, "native_key": None})
                self.assertEqual(item["connector_result_code"], 0)
                self.assertIsNone(item["dfkv_item_status"])
                self.assertEqual(call["local_call"]["retry_ordinal"], {
                    "state": "unknown", "reason": "not_supplied"})

    def test_actual_retry_gets_new_local_call_but_never_invented_ordinal(self):
        child_hash = _digest("retried-object")
        db = ChunkedTokenDatabase(_metadata(), BLOCK)
        db.set_seg_layout([(0x1000, 8, 8)])
        store = _RetryOnceStore()
        with tempfile.TemporaryDirectory(prefix="dfkv-vllm-retry-") as traces:
            writer, sender = self._sender_with_trace(traces, store, db, events=True)
            request = ReqMeta(
                req_id="request-with-retry", token_len_chunk=BLOCK,
                block_ids=([1],), block_hashes=[child_hash], can_save=True,
            )
            sender.add_stored_request(request)
            sender._handle_request(request)
            sender._handle_request(request)
            paths = writer.paths
            writer.close()
            report = rt.validate_replay_trace(paths)
            self.assertTrue(report["complete_for_replay"], report)
            calls = [json.loads(line) for path in paths
                     for line in Path(path).read_text().splitlines()
                     if json.loads(line)["record_type"] == "vllm_connector_put"]
            self.assertEqual(len(calls), 2)
            self.assertEqual({call["request"]["save_generation"] for call in calls},
                             {request.save_generation})
            self.assertEqual([call["local_call"]["ordinal"] for call in calls], [0, 1])
            self.assertEqual([call["items"][0]["connector_result_code"]
                              for call in calls], [1, 0])
            self.assertEqual(calls[0]["items"][0]["parent"]["state"], "unknown")
            self.assertEqual(calls[1]["items"][0]["parent"]["state"], "root")
            for call in calls:
                self.assertEqual(call["local_call"]["retry_ordinal"], {
                    "state": "unknown", "reason": "not_supplied"})

    def test_independent_capture_ids_do_not_change_call_comparison(self):
        with tempfile.TemporaryDirectory(prefix="dfkv-vllm-compare-") as traces:
            streams = []
            for label in ("left", "right"):
                writer = rt.ReplayTraceWriter(
                    os.path.join(traces, label), role="connector-vllm",
                    key_namespace=NAMESPACE, initial_inventory_empty=True)
                call = writer.begin_vllm_call()
                writer.record_vllm_put(
                    call, writer.mark(), request_id="same-request",
                    save_generation=1, keys=[_object_key(_digest("same-object"))],
                    results=[0], event_parents=[None])
                paths = writer.paths
                writer.close()
                self.assertTrue(rt.validate_replay_trace(paths)["complete_for_replay"])
                streams.append(paths)
            comparison = rt.compare_replay_traces(*streams)
            self.assertEqual(comparison["comparison_state"], "compared", comparison)
            self.assertIs(comparison["semantic_equal"], True, comparison)

    def test_trace_rejects_unknown_history_and_local_call_duplicates(self):
        with tempfile.TemporaryDirectory(prefix="dfkv-vllm-unknown-history-") as traces:
            writer = rt.ReplayTraceWriter(
                os.path.join(traces, "capture"), role="connector-vllm",
                key_namespace=NAMESPACE, initial_inventory_empty=False)
            call = writer.begin_vllm_call()
            writer.record_vllm_put(
                call, writer.mark(), request_id="request", save_generation=1,
                keys=[_object_key(_digest("child"))], results=[0],
                event_parents=[None])
            paths = writer.paths
            writer.close()
            report = rt.validate_replay_trace(paths)
            self.assertFalse(report["complete_for_replay"])
            self.assertIn("initial_inventory_unknown", report["errors"])
            records = [json.loads(line) for path in paths
                       for line in Path(path).read_text().splitlines()]
            put_index = next(index for index, record in enumerate(records)
                             if record["record_type"] == "vllm_connector_put")
            original = records[put_index]
            duplicate = dict(original)
            duplicate["sequence"] = original["sequence"] + 1
            records.insert(put_index + 1, duplicate)
            for index, record in enumerate(records):
                record["sequence"] = index
            records[-1]["expected_record_count"] = len(records)
            duplicated = Path(traces) / "duplicate.jsonl"
            duplicated.write_text("".join(
                json.dumps(record, separators=(",", ":")) + "\n"
                for record in records))
            report = rt.validate_replay_trace([duplicated])
            self.assertFalse(report["complete_for_replay"])
            self.assertIn("duplicate_vllm_local_call_id", report["errors"])

    def test_shared_prefix_objects_keep_request_scoped_edges(self):
        first, shared = _digest("shared-root"), _digest("shared-child")
        left, right = _digest("left-tail"), _digest("right-tail")
        requests = [
            _request("request-b", [
                _object(first), _object(shared, first), _object(right, shared)]),
            _request("request-a", [
                _object(first), _object(shared, first), _object(left, shared)]),
        ]
        manifest = _project(requests, _history(_native(first), _native(shared)))
        self.assertEqual(manifest["manifest_state"], "established", manifest)
        self.assertEqual(len(manifest["records"]), 6)
        shared_records = [
            item for item in manifest["records"]
            if item["child_native_key"] == _native(shared)
        ]
        self.assertEqual({item["request_id"] for item in shared_records},
                         {"request-a", "request-b"})
        for request_id, tail in (("request-a", left), ("request-b", right)):
            edge = next(item for item in manifest["records"]
                        if item["request_id"] == request_id
                        and item["child_native_key"] == _native(tail))
            self.assertEqual(edge["parent_native_key"], _native(shared))
        self.assertNotIn("chain_id", json.dumps(manifest))

    def test_repeated_request_id_is_ambiguous_even_for_identical_fragments(self):
        root, left, right = map(_digest, ("root", "left", "right"))
        variants = {
            "identical": [[_object(root)], [_object(root)]],
            "divergent": [
                [_object(root), _object(left, root)],
                [_object(root), _object(right, root)],
            ],
        }
        for label, object_groups in variants.items():
            with self.subTest(fragment_shape=label):
                requests = [
                    _request("reused-id", objects) for objects in object_groups
                ]
                manifest = _project(
                    requests, _history(_native(root), _native(left), _native(right)))
                self.assertEqual(manifest["manifest_state"], "not_established")
                result = _only(manifest)
                self.assertEqual(result["reason"], "duplicate_request_id")
                self.assertEqual(result["path"], "requests[0].request_id")
                self.assertEqual(result["source_paths"], [
                    "requests[0].request_id", "requests[1].request_id"])
                self.assertIsNone(result["child_native_key"])
                self.assertIsNone(result["parent_native_key"])
                self.assertIsNone(result["relation"])

    def test_identical_same_request_objects_deduplicate_with_all_source_paths(self):
        root, child = _digest("dedup-root"), _digest("dedup-child")
        manifest = _project([_request("request", [
            _object(root), _object(child, root), _object(root),
            _object(child, root),
        ])], _history(_native(root)))
        self.assertEqual(manifest["manifest_state"], "established", manifest)
        self.assertEqual(len(manifest["records"]), 2)
        edge = next(item for item in manifest["records"]
                    if item["child_native_key"] == _native(child))
        self.assertEqual(edge["source_paths"], [
            "requests[0].objects[1]", "requests[0].objects[3]"])

    def test_identical_same_request_placement_also_deduplicates(self):
        child = _digest("placement-child")
        manifest = _project([_request("request", [
            _object(child, None, source="offloaded"),
            _object(child, None, source="offloaded"),
        ])], [])
        self.assertEqual(manifest["manifest_state"], "not_established")
        result = _only(manifest)
        self.assertEqual(result["reason"], "placement_only")
        self.assertEqual(result["source_paths"], [
            "requests[0].objects[0]", "requests[0].objects[1]"])

    def test_conflicting_duplicate_never_becomes_an_edge(self):
        root, other, child = map(_digest, ("root", "other", "child"))
        manifest = _project([_request("request", [
            _object(child, root), _object(child, other),
        ])], _history(_native(root), _native(other)))
        result = _only(manifest)
        self.assertEqual(manifest["manifest_state"], "not_established")
        self.assertEqual(result["reason"], "conflicting_duplicate_object")
        self.assertIsNone(result["relation"])
        self.assertIsNone(result["parent_native_key"])
        self.assertEqual(len(result["source_paths"]), 2)

    def test_parent_must_be_declared_in_history_not_another_request(self):
        root, parent, child = map(_digest, ("root", "other-request-parent", "child"))
        requests = [
            _request("consumer", [_object(child, parent)]),
            _request("other-producer", [_object(parent)]),
        ]
        manifest = _project(requests, _history(_native(root)))
        edge = next(item for item in manifest["records"]
                    if item["request_id"] == "consumer")
        self.assertEqual(edge["result"], "not_established")
        self.assertEqual(edge["reason"], "parent_not_in_history")
        self.assertEqual(edge["path"], "requests[0].objects[0].parent_block_hash")
        self.assertEqual(edge["parent_native_key"], _native(parent))
        self.assertIsNone(edge["relation"])

    def test_missingnull_and_wrong_parent_metadata_have_distinct_semantics(self):
        root, child = _digest("root"), _digest("child")
        missing = _only(_project([_request("r", [_object(child, MISSING)])], []))
        self.assertEqual(missing["reason"], "missing_parent_metadata")
        self.assertIsNone(missing["relation"])
        self.assertIsNone(missing["parent_native_key"])
        known_root = _only(_project([_request("r", [_object(root, None)])], []))
        self.assertEqual(known_root["result"], "established")
        self.assertEqual(known_root["relation"], "root")
        for parent in (root[:-1], root.hex(), 7, [], {"state": "unknown"}):
            with self.subTest(parent_type=type(parent).__name__,
                              parent_len=len(parent) if hasattr(parent, "__len__") else None):
                result = _only(_project([_request("r", [_object(child, parent)])], []))
                self.assertEqual(result["reason"], "invalid_parent_block_hash")
                self.assertEqual(result["path"],
                                 "requests[0].objects[0].parent_block_hash")
                self.assertIsNone(result["parent_native_key"])

    def test_truncated_child_and_noncanonical_object_metadata_fail_closed(self):
        root, child = _digest("root"), _digest("child")
        truncated = _object(child, root)
        truncated["block_hashes"] = [child[:-1]]
        result = _only(_project([_request("r", [truncated])], _history(_native(root))))
        self.assertEqual(result["reason"], "invalid_child_block_hash")
        self.assertIsNone(result["child_native_key"])
        for key in (_object_key(child) + b"route-anchor", b"DFKVPOOL\x02bad"):
            with self.subTest(key_length=len(key)):
                result = _only(_project([
                    _request("r", [_object(child, root, object_key=key)])
                ], _history(_native(root))))
                self.assertEqual(result["reason"], "noncanonical_object_key")
                self.assertEqual(result["path"], "requests[0].objects[0].object_key")
                self.assertIsNone(result["child_native_key"])

    def test_offloaded_anchor_and_unknown_none_cannot_fabricate_parentage(self):
        root, child = _digest("root"), _digest("child")
        for source in ("offloaded", "placement", "route_anchor"):
            for parent in (root, None):
                with self.subTest(source=source,
                                  parent="none" if parent is None else "declared"):
                    item = _object(child, parent, source=source)
                    item["route_anchor_native_key"] = _native(root)
                    result = _only(_project(
                        [_request("r", [item])], _history(_native(root))))
                    self.assertEqual(result["reason"], "placement_only")
                    self.assertIsNone(result["parent_native_key"])
                    self.assertIsNone(result["relation"])
        unknown = _only(_project([
            _request("r", [_object(child, None, source="history_unknown")])
        ], []))
        self.assertEqual(unknown["reason"], "unsupported_source_kind")
        self.assertIsNone(unknown["parent_native_key"])
        self.assertIsNone(unknown["relation"])

    def test_mixed_unknown_inventory_suppresses_otherwise_valid_manifest(self):
        root, child = _digest("root"), _digest("child")
        history = _history(_native(root)) + [{"state": "unknown", "native_key": None}]
        manifest = _project([
            _request("r", [_object(root), _object(child, root)])
        ], history)
        self.assertEqual(manifest["manifest_state"], "not_established")
        self.assertEqual(len(manifest["records"]), 2)
        for result in manifest["records"]:
            self.assertEqual(result["result"], "not_established", result)
            self.assertEqual(result["reason"], "history_inventory_incomplete")
            self.assertEqual(result["path"], "history_inventory[1]")
            self.assertIsNone(result["relation"])

    def test_unknown_inventory_fails_closed_with_zero_object_records(self):
        history = [{"state": "unknown", "native_key": None}]
        for label, requests in (("no_requests", []),
                                ("empty_request", [_request("empty", [])])):
            with self.subTest(request_shape=label):
                manifest = _project(requests, history)
                self.assertEqual(manifest["manifest_state"], "not_established")
                result = _only(manifest)
                self.assertEqual(result["reason"], "history_inventory_incomplete")
                self.assertEqual(result["path"], "history_inventory[0]")

    def test_malformed_inventory_fails_closed_with_zero_object_records(self):
        history = [{"state": "known", "native_key": "A" * 48}]
        for label, requests in (("no_requests", []),
                                ("empty_request", [_request("empty", [])])):
            with self.subTest(request_shape=label):
                manifest = _project(requests, history)
                self.assertEqual(manifest["manifest_state"], "not_established")
                result = _only(manifest)
                self.assertEqual(result["reason"], "invalid_history_inventory")
                self.assertEqual(result["path"], "history_inventory[0].native_key")

    def test_invalid_inventory_never_becomes_empty_known_history(self):
        root, child = _digest("root"), _digest("child")
        for native_key in (_native(root).upper(), _native(root)[:-1], None, 7):
            with self.subTest(native_key=native_key):
                manifest = _project([
                    _request("r", [_object(child, root)])
                ], [{"state": "known", "native_key": native_key}])
                result = _only(manifest)
                self.assertEqual(result["result"], "not_established")
                self.assertEqual(result["reason"], "invalid_history_inventory")
                self.assertEqual(result["path"], "history_inventory[0].native_key")
                self.assertIsNone(result["relation"])

    def test_result_order_schema_and_canonical_json_are_deterministic(self):
        z_root, a_root, a_child = map(_digest, ("z-root", "a-root", "a-child"))
        requests = [
            _request("z-request", [_object(z_root)]),
            _request("a-request", [_object(a_child, a_root), _object(a_root)]),
        ]
        history = _history(_native(a_root))
        first = _project(requests, history)
        second = _project(requests, history)
        self.assertEqual(first, second)
        self.assertEqual([item["request_id"] for item in first["records"]],
                         ["a-request", "a-request", "z-request"])
        self.assertEqual([item["child_native_key"] for item in first["records"]],
                         sorted(item["child_native_key"] for item in first["records"]
                                if item["request_id"] == "a-request")
                         + [_native(z_root)])
        self.assertEqual(set(first), {"schema_version", "manifest_state", "records"})
        for result in first["records"]:
            self.assertEqual(set(result), {
                "request_id", "child_native_key", "parent_native_key", "result",
                "relation", "reason", "path", "source_paths",
            })
        canonical = json.dumps(first, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, allow_nan=False)
        self.assertEqual(canonical, json.dumps(second, sort_keys=True,
                                               separators=(",", ":"),
                                               ensure_ascii=True, allow_nan=False))
        self.assertEqual(json.loads(canonical), first)
        self.assertNotIn("chain", canonical)


if __name__ == "__main__":
    unittest.main(verbosity=2)
