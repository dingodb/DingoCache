"""Synthetic, GPU-free CycleStore shadow adapter acceptance tests.

The fake client below tests only adapter barriers/publication.  It is never
used as evidence for the real brpc/braft scenarios; those live in
``cyclestore_shadow_e2e.py`` and invoke the S3 C++ ``CycleStore_Stub`` CLI.
"""

from contextlib import contextmanager
import copy
import hashlib
import multiprocessing
from pathlib import Path
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dfkv_vllm.cyclestore_shadow import (
    CycleShadowCoordinator,
    CycleShadowSettings,
    build_operation,
    validate_publication,
)


LAYOUT = {"layout_digest": hashlib.sha256(b"single-full-attention-layout").hexdigest()}


class FakeCycleClient:
    def __init__(self, *, lookup_gate=None, commit_gate=None):
        self.lookup_gate = lookup_gate
        self.commit_gate = commit_gate
        self.lookup_calls = []
        self.commit_calls = []
        self.lookup_result = "OK"
        self.commit_outcome = "ROOT_CYCLE_CREATED"
        self.issued_at = 299_000
        self.accepted_at = 320_000
        self.generation = 1
        self.intent = "RENEW_OR_EXTEND"
        self.alive_depth = 0
        self.new_nodes = 0
        self.receipt_logical = True
        self.no_replication = False
        self.transport_error = "RESULT_UNSPECIFIED"
        self.commit_transport_results = []

    def call(self, operation, request):
        request = copy.deepcopy(request)
        calls = self.lookup_calls if operation == "lookup" else self.commit_calls
        calls.append(request)
        if operation == "lookup":
            if self.lookup_gate is not None:
                assert self.lookup_gate.wait(5)
            if self.lookup_result != "OK":
                return {"result": self.lookup_result, "shadowOnly": True,
                        "noReplication": self.no_replication}
            return {
                "result": "OK", "token": {"canonicalPayload": "dG9rZW4=",
                                           "tokenAuth": "YXV0aA==", "authKeyId": 1},
                "payload": {"issuedAtMs": str(self.issued_at),
                            "prefillNotAfterMs": str(self.issued_at + 1_000),
                            "commitNotAfterMs": str(self.issued_at + 121_000),
                            "readApplyIndex": "7", "readRootGeneration": "1",
                            "readRootExpireAtMs": "300000",
                            "readRootLockedTtl": "TTL_5M",
                            "canonicalPathDigest": request["path"]["canonicalPathDigest"],
                            "completePageEvidenceDigest": request["path"]["completePageEvidenceDigest"],
                            "familyIncarnation": "1", "dataEpoch": "1",
                            "intent": self.intent, "aliveDepth": self.alive_depth,
                            "requestedTtl": request["requestedTtl"]},
                "authoritativeNowMs": str(self.issued_at),
                "shadowOnly": True, "noReplication": self.no_replication,
                "transportError": self.transport_error,
            }
        if self.commit_gate is not None:
            assert self.commit_gate.wait(5)
        if self.commit_transport_results:
            outcome = self.commit_transport_results.pop(0)
            if outcome is not None:
                return {"transportError": outcome, "shadowOnly": True,
                        "noReplication": False}
        receipt = {
            "outcome": self.commit_outcome,
            "logicalCommitApplied": self.receipt_logical,
            "billingEligibleForNewCycle": self.commit_outcome == "ROOT_CYCLE_CREATED",
            "rootGeneration": str(self.generation),
            "observedCurrentGeneration": "1",
            "acceptedAtMs": str(self.accepted_at),
            "applyIndex": "13", "lockedTtl": "TTL_5M",
            "leaseExpireAtMs": str(self.accepted_at + 300_000) if self.receipt_logical else "0",
            "newNodeCount": self.new_nodes,
            "pathDigest": request["path"]["canonicalPathDigest"],
            "receiptDigest": "cmVjZWlwdA==",
        }
        return {"receipt": receipt, "shadowOnly": True,
                "noReplication": self.no_replication,
                "transportError": self.transport_error, "receiptReplayed": False}


def _settings(client, contributors=("worker:0",), request_dir=None, **overrides):
    return CycleShadowSettings(
        controller_binary=Path("/unused/dfkv_cycle_controller"),
        address="127.0.0.1:1",
        request_dir=request_dir or Path(tempfile.mkdtemp(prefix="cyclestore-shadow-test-")),
        required_contributors=frozenset(contributors), **overrides,
    )


@contextmanager
def _coordinator(client=None, contributors=("worker:0",), **overrides):
    client = client or FakeCycleClient()
    settings = _settings(client, contributors, **overrides)
    coordinator = CycleShadowCoordinator(
        settings, LAYOUT, client=client, wall_clock_ms=lambda: 321_000,
    )
    try:
        yield coordinator, client
    finally:
        try:
            coordinator.close()
        finally:
            shutil.rmtree(settings.request_dir)


def _request(request_id="attempt-1", operation_id="operation-1", pages=2):
    return SimpleNamespace(
        request_id=request_id, num_prompt_tokens=pages * 64,
        num_tokens=pages * 64,
        block_hashes=[hashlib.sha256(f"page-{i}".encode()).digest()
                      for i in range(pages)],
        kv_transfer_params={"dfkv_retention_ttl_s": 300, "dfkv_cyclestore": {
            "schema_version": 1, "operation_id": operation_id,
            "scope_id": "scope-a", "cache_domain_id": "domain-a",
            "requested_ttl": "TTL_5M",
        }},
    )


def _admit(coordinator, request=None):
    request = request or _request()
    operation = coordinator.build_operation(request, 128, 64)
    coordinator.begin_or_replay(request.request_id, operation)
    assert coordinator.wait_for_idle()
    return request, operation


def _ready(coordinator, request, operation, *, put_tokens=64, put_failed_tokens=0):
    coordinator.mark_evidence_ready(
        request.request_id, "worker:0", operation["complete_pages"],
        operation["complete_page_evidence_digest"],
        put_completed_tokens=put_tokens,
        committed_complete_pages=put_tokens // 64,
        put_failed_tokens=put_failed_tokens)


def _stats(prompt=128, cached=64):
    return SimpleNamespace(num_prompt_tokens=prompt, num_cached_tokens=cached,
                           num_computed_tokens=prompt - cached,
                           num_local_cached_tokens=cached,
                           num_external_cached_tokens=0)


def test_off_is_default_and_never_constructs_a_client():
    assert CycleShadowSettings.from_extra_config({}) is None
    assert CycleShadowSettings.from_extra_config(
        {"cyclestore_shadow": {"mode": "off"}}) is None


def test_scheduler_full_l1_hit_still_looks_up_and_replays_one_operation():
    from dfkv_vllm.scheduler import DfkvStoreScheduler

    gate = threading.Event()
    client = FakeCycleClient(lookup_gate=gate)
    with _coordinator(client) as (coordinator, _):
        scheduler = object.__new__(DfkvStoreScheduler)
        scheduler._kv_events = False
        scheduler._retention = {}
        scheduler._failed_load_req_ids = set()
        scheduler._request_trackers = {}
        scheduler.load_specs = {}
        scheduler.lookup_async = False
        scheduler.load_async = False
        scheduler.request_level_loads = False
        scheduler.kv_role = "kv_both"
        scheduler._block_size = 64
        scheduler._hash_block_size = 64
        scheduler._partial_hash_hits = False
        scheduler.cyclestore_shadow = coordinator
        physical_calls = []

        def physical_lookup(request_id, token_len, hashes, non_block=False,
                            retain_ttl_s=0):
            physical_calls.append((token_len, retain_ttl_s))
            return token_len, 300

        scheduler.client = SimpleNamespace(
            lookup=physical_lookup, discard=lambda _request_id: None)
        request = _request()

        assert scheduler.get_num_new_matched_tokens(request, 64) == (None, False)
        # A repeated poll while the first RPC is pending cannot issue a new op.
        assert scheduler.get_num_new_matched_tokens(request, 64) == (None, False)
        gate.set()
        assert coordinator.wait_for_idle()
        assert scheduler.get_num_new_matched_tokens(request, 64) == (0, False)
        assert scheduler.get_num_new_matched_tokens(request, 64) == (0, False)
        assert len(client.lookup_calls) == 1
        assert scheduler.load_specs == {}
        assert scheduler._retention["attempt-1"] == (300, 300, 64)

        _delay, params = scheduler.request_finished(request, ([],))
        assert params["dfkv_cache_usage"] == {
            "cached_tokens": 64, "cache_write_tokens": 64, "applied_ttl_s": 300}
        assert params["dfkv_cyclestore_shadow"]["cycle_state"] == "unknown"


def test_commit_waits_for_prefill_and_full_evidence_then_runs_once():
    with _coordinator() as (coordinator, client):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        assert client.commit_calls == []
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        assert len(client.commit_calls) == 1
        # Duplicate core notification with identical fixed evidence is idempotent.
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        first = coordinator.request_finished(request.request_id)
        second = coordinator.request_finished(request.request_id)
        assert first == second
        assert first["result"] == "shadow_success"
        assert first["lookup_projection"]["read_at_ms"] == 299_000
        assert first["prefill_completed_at_ms"] == 299_500
        assert first["commit_projection"]["accepted_at_ms"] == 320_000
        assert len(client.commit_calls) == 1


def test_request_finished_never_substitutes_for_missing_prefill_barrier():
    with _coordinator() as (coordinator, client):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["cycle_state"] == "unknown"
        assert client.commit_calls == []


def test_late_legal_renewal_uses_299_read_320_apply_not_local_clock():
    with _coordinator() as (coordinator, client):
        client.commit_outcome = "RENEWED"
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "shadow_success"
        assert envelope["commit_projection"]["outcome"] == "RENEWED"
        assert envelope["commit_projection"]["billing_eligible_for_new_cycle"] is False
        assert client.commit_calls[0]["prefillCompletedAtMs"] == "299500"
        assert client.commit_calls[0]["token"]["canonicalPayload"] == "dG9rZW4="
        validate_publication(envelope)


def test_expired_root_creates_next_root_without_changing_physical_hit():
    with _coordinator() as (coordinator, client):
        client.issued_at = 1_400_000
        client.accepted_at = 1_400_100
        client.generation = 2
        client.intent = "CREATE_NEXT_ROOT"
        client.alive_depth = -1
        client.new_nodes = 0
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=1_400_050)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["commit_projection"]["outcome"] == "ROOT_CYCLE_CREATED"
        assert envelope["commit_projection"]["root_generation"] == 2
        assert envelope["physical"]["cached_tokens"] == 64
        assert envelope["shadow_usage"]["cached_tokens"] == 0
        assert envelope["shadow_usage"]["cache_write_tokens"] == 0
        validate_publication(envelope)


def test_degraded_transport_preserves_physical_result_and_unknown_state():
    from dfkv_vllm.scheduler import DfkvStoreScheduler

    client = FakeCycleClient()
    client.lookup_result = "UNAVAILABLE"
    with _coordinator(client) as (coordinator, _):
        scheduler = object.__new__(DfkvStoreScheduler)
        scheduler._kv_events = False
        scheduler._retention = {}
        scheduler._failed_load_req_ids = set()
        scheduler._request_trackers = {}
        scheduler.load_specs = {}
        scheduler.lookup_async = False
        scheduler.load_async = False
        scheduler.request_level_loads = False
        scheduler.kv_role = "kv_both"
        scheduler._block_size = 64
        scheduler._hash_block_size = 64
        scheduler._partial_hash_hits = False
        scheduler.cyclestore_shadow = coordinator
        scheduler.client = SimpleNamespace(
            lookup=lambda *args, **kwargs: (64, 300), discard=lambda _r: None)
        request = _request()
        assert scheduler.get_num_new_matched_tokens(request, 0) in (
            (None, False), (64, False))
        assert coordinator.wait_for_idle()
        # A transport-unavailable publication permits the unchanged physical
        # result on the next replay; it never turns into logical expiry.
        assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
        assert scheduler._retention["attempt-1"] == (300, 300, 64)
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "UNAVAILABLE"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["shadow_usage"]["cached_tokens"] is None


def test_late_applied_never_rewrites_first_degraded_publication():
    commit_gate = threading.Event()
    client = FakeCycleClient(commit_gate=commit_gate)
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        deadline = threading.Event()
        # Wait until the real executor entered its original Commit.
        while not client.commit_calls:
            deadline.wait(0.005)
        frozen = coordinator.request_finished(request.request_id)
        assert frozen["result"] == "degraded"
        assert frozen["reason"] == "commit_in_flight"
        original = copy.deepcopy(frozen)
        commit_gate.set()
        assert coordinator.wait_for_idle()
        assert coordinator.request_finished(request.request_id) == original
        reconcile = coordinator.reconcile_snapshot(request.request_id)
        assert reconcile["late_applied"] is True
        assert reconcile["reconciles"][0]["accepted_at_ms"] == 320_000


def test_stale_incarnation_token_is_deterministic_negative_not_expired_unknown():
    with _coordinator() as (coordinator, client):
        client.commit_outcome = "STALE_LOOKUP_TOKEN"
        client.receipt_logical = False
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["cycle_state"] == "deterministic_negative"
        assert envelope["reason"] == "STALE_LOOKUP_TOKEN"
        assert envelope["commit_projection"]["logical_commit_applied"] is False


def test_missing_rank_or_kda_contributor_cannot_commit_or_become_expired():
    with _coordinator(contributors=("tp:0", "kda:0")) as (coordinator, client):
        request, operation = _admit(coordinator)
        coordinator.mark_evidence_ready(
            request.request_id, "tp:0", operation["complete_pages"],
            operation["complete_page_evidence_digest"],
            put_completed_tokens=64, committed_complete_pages=1)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert client.commit_calls == []
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["cycle_state"] == "unknown"
        assert envelope["reason"] != "EXPIRED"


def test_expired_prefill_deadline_never_starts_commit_or_substitutes_operation():
    with _coordinator() as (coordinator, client):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=300_001)
        assert client.commit_calls == []
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["reason"] == "expired_prefill_window"
        assert envelope["operation_id"] == "operation-1"


def test_usage_integrity_rejects_page_token_mix_and_arithmetic_regression():
    with _coordinator() as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        boundary = copy.deepcopy(envelope)
        validate_publication(envelope, boundary)
        bad = copy.deepcopy(envelope)
        bad["shadow_usage"]["uncached_tokens"] += 64
        with pytest.raises(ValueError, match="P != C'"):
            validate_publication(bad)
        bad = copy.deepcopy(envelope)
        bad["physical"]["computed_tokens"] = -1
        with pytest.raises(ValueError, match="computed_tokens"):
            validate_publication(bad)
        bad = copy.deepcopy(envelope)
        bad["physical"]["cached_tokens"] += 64
        with pytest.raises(ValueError, match="P != C"):
            validate_publication(bad, boundary)


def test_operation_envelope_has_no_token_or_local_accepted_time_substitute():
    request = _request()
    operation = build_operation(request, token_len=128, alignment_tokens=64,
                                layout=LAYOUT)
    encoded = str(operation)
    assert "canonicalPayload" not in encoded
    assert operation["lookup_request"]["operationId"] == "operation-1"
    assert operation["lookup_request"]["path"]["canonicalPathDigest"]
    assert operation["lookup_request"]["path"]["completePageEvidenceDigest"]


def test_nonreplicated_lookup_and_commit_cannot_publish_applied():
    client = FakeCycleClient()
    client.no_replication = True
    with _coordinator(client) as (coordinator, _):
        request, _operation = _admit(coordinator)
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "invalid_replication_evidence"
        assert envelope["cycle_state"] == "unknown"

    client = FakeCycleClient()
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        client.no_replication = True
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "invalid_commit_envelope"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["commit_projection"]["logical_commit_applied"] is False
        assert envelope["commit_projection"]["envelope_valid"] is False


def test_contradictory_transport_and_receipt_is_unknown():
    client = FakeCycleClient()
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        client.transport_error = "UNAVAILABLE"
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        op = coordinator._operations[coordinator._attempts[request.request_id]]
        assert op.commit_response["transportError"] == "UNAVAILABLE"
        assert "clientError" not in op.commit_response
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "invalid_commit_envelope"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["commit_projection"]["transport_error"] == "UNAVAILABLE"
        assert envelope["commit_projection"]["logical_commit_applied"] is False
        assert len(client.commit_calls) == 1


def test_duplicate_scheduler_prefill_keeps_first_timestamp_without_degrading():
    from dfkv_vllm.scheduler import DfkvStoreScheduler

    with _coordinator() as (coordinator, client):
        request, operation = _admit(coordinator)
        times = iter((299_500, 299_800))
        coordinator._wall_clock_ms = lambda: next(times, 300_000)
        scheduler = object.__new__(DfkvStoreScheduler)
        scheduler.cyclestore_shadow = coordinator
        scheduler.kv_role = "kv_both"
        scheduler.on_prefill_executed(request, _stats())
        scheduler.on_prefill_executed(request, _stats())
        op_key = (operation["scope_id"], operation["cache_domain_id"],
                  operation["family_root_hash"], operation["operation_id"])
        assert coordinator._operations[op_key].prefill_completed_at_ms == 299_500
        _ready(coordinator, request, operation)
        assert coordinator.wait_for_idle()
        assert len(client.commit_calls) == 1
        assert client.commit_calls[0]["prefillCompletedAtMs"] == "299500"
        assert coordinator.request_finished(request.request_id)["result"] == "shadow_success"


def test_identical_evidence_replay_after_commit_is_a_noop():
    with _coordinator() as (coordinator, client):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        _ready(coordinator, request, operation)
        assert len(client.commit_calls) == 1
        assert coordinator.request_finished(request.request_id)["result"] == "shadow_success"


def test_finished_operations_reclaim_large_state_and_replay_durable_publications():
    publications = {}
    with _coordinator(queue_capacity=1) as (coordinator, _):
        for index in range(18):
            req = _request(f"attempt-{index}", f"operation-{index}")
            request, operation = _admit(coordinator, req)
            _ready(coordinator, request, operation)
            coordinator.on_prefill_executed(
                request.request_id, _stats(), prefill_completed_at_ms=299_500)
            assert coordinator.wait_for_idle()
            publications[request.request_id] = coordinator.request_finished(request.request_id)
        assert coordinator._operations == {}
        assert coordinator._attempts == {}
        assert len(coordinator._finished) <= 16
        assert len(list(coordinator._publication_dir.glob("*.json"))) == 18
        for attempt_id, expected in publications.items():
            assert coordinator.request_finished(attempt_id) == expected


def test_close_with_full_queue_signals_and_joins_worker():
    gate = threading.Event()
    client = FakeCycleClient(lookup_gate=gate)
    with _coordinator(client, queue_capacity=1) as (coordinator, _):
        first = _request("close-0", "close-op-0")
        first_op = coordinator.build_operation(first, 128, 64)
        coordinator.begin_or_replay(first.request_id, first_op)
        second = _request("close-1", "close-op-1")
        second_op = coordinator.build_operation(second, 128, 64)
        coordinator.begin_or_replay(second.request_id, second_op)
        while not client.lookup_calls:
            time.sleep(0.001)
        closer = threading.Thread(target=coordinator.close)
        closer.start()
        assert closer.is_alive()
        gate.set()
        closer.join(5)
        assert not closer.is_alive()
        assert len(client.lookup_calls) == 1


def test_publication_budget_freezes_unknown_without_a_new_operation():
    gate = threading.Event()
    client = FakeCycleClient(lookup_gate=gate)
    with _coordinator(client, publication_budget_ms=1) as (coordinator, _):
        request = _request()
        operation = coordinator.build_operation(request, 128, 64)
        coordinator.begin_or_replay(request.request_id, operation)
        time.sleep(0.005)
        assert coordinator.begin_or_replay(request.request_id, operation) is True
        gate.set()
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["reason"] == "publication_budget_exceeded"
        assert envelope["operation_id"] == "operation-1"
        assert len(client.lookup_calls) == 1


def test_late_reconcile_before_first_finish_survives_reclaim():
    with _coordinator() as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        # Simulate an externally reconciled late receipt arriving before the
        # first finish/publication snapshot, then reclaim that operation.
        op = coordinator._operations[(operation["scope_id"], operation["cache_domain_id"],
                                     operation["family_root_hash"], operation["operation_id"])]
        op.late_applied = True
        op.reconciles.append({"logical_commit_applied": True, "accepted_at_ms": 320_000})
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "shadow_success"
        assert coordinator._operations == {}
        reconcile = coordinator.reconcile_snapshot(request.request_id)
        assert reconcile["late_applied"] is True
        assert reconcile["reconciles"][0]["accepted_at_ms"] == 320_000


def test_shared_attempt_journal_reload_keeps_original_publication_identity():
    with _coordinator() as (coordinator, _):
        first = _request("shared-a", "operation-1")
        request, operation = _admit(coordinator, first)
        second = _request("shared-b", "operation-1")
        second_operation = coordinator.build_operation(second, 128, 64)
        coordinator.begin_or_replay(second.request_id, second_operation)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        expected = coordinator.request_finished(first.request_id)
        assert coordinator.request_finished(second.request_id) == expected
        assert coordinator._operations == {}
        coordinator._finished.clear()  # force both per-handle journal reloads
        assert coordinator.request_finished(first.request_id) == expected
        assert coordinator.request_finished(second.request_id) == expected
        assert coordinator._finished_attempts == set()


def test_corrupt_journal_does_not_rewrite_commit_or_late_reconcile():
    gate = threading.Event()
    client = FakeCycleClient(commit_gate=gate)
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        while not client.commit_calls:
            time.sleep(0.001)
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["reason"] == "commit_in_flight"
        coordinator._publication_path(request.request_id).write_text("not-json")
        coordinator._finished.clear()
        gate.set()
        assert coordinator.wait_for_idle()
        # Valid committed response is not overwritten by journal decode errors.
        assert coordinator.reconcile_snapshot(request.request_id)["late_applied"] is True
        assert coordinator.request_finished(request.request_id) == envelope


def test_contradictory_lookup_transport_and_token_is_unknown():
    client = FakeCycleClient()
    client.transport_error = "UNAVAILABLE"
    with _coordinator(client) as (coordinator, _):
        request, _operation = _admit(coordinator)
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["reason"] == "invalid_lookup_envelope"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["lookup_projection"] is None
        assert client.commit_calls == []


def test_pr1_requested_ttl_is_validated_and_projected_not_defaulted():
    with _coordinator() as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["lookup_projection"]["requested_ttl"] == "TTL_5M"
        assert envelope["lookup_projection"]["requested_ttl"] != "TTL_UNSPECIFIED"
        assert envelope["evidence_mode"] == "full_evidence"


def test_pr1_requested_ttl_mismatch_cannot_be_reissued_as_valid_token():
    client = FakeCycleClient()

    def wrong_ttl(operation, request):
        response = FakeCycleClient.call(client, operation, request)
        if operation == "lookup":
            response["payload"]["requestedTtl"] = "TTL_UNSPECIFIED"
        return response

    client.call = wrong_ttl
    with _coordinator(client) as (coordinator, _):
        request, _operation = _admit(coordinator)
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["reason"] == "invalid_lookup_snapshot"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["lookup_projection"] is None


def test_clock_outcome_inside_receipt_is_unknown_not_definite_expired():
    client = FakeCycleClient()
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        client.commit_outcome = "CLOCK_UNAVAILABLE"
        client.receipt_logical = False
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] != "EXPIRED"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["commit_projection"]["logical_commit_applied"] is False
        assert envelope["commit_projection"]["envelope_valid"] is False
