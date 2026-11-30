"""Independent adapter M1–M6 and review-should S1/S2/S3/S6 regressions."""

import copy
import multiprocessing
from pathlib import Path
import shutil
import tempfile
import threading
import types
from types import SimpleNamespace
import time
from unittest.mock import MagicMock

import pytest

from dfkv_vllm.cyclestore_shadow import (
    CycleShadowCoordinator, build_operation, forward_prefill_executed,
    validate_publication)
from test_cyclestore_shadow import (
    FakeCycleClient, LAYOUT, _admit, _coordinator, _ready, _request,
    _settings, _stats)


def _with_actual_companion_hook(multi):
    """Mark native support or inject the exact, already-reviewed forwarder.

    The second branch is a test-only optional compatible wrapper, not an
    upstream-feature assertion: 09accb543's hook is a three-line fan-out over
    existing ``_connectors`` children. Its presence and injection source are
    made explicit in the case metadata/checks rather than hidden by a mock core.
    """
    if getattr(multi, "on_prefill_executed", None) is not None:
        return "native-companion-hook"
    def forward(self, request, prefill_stats):
        for connector in self._connectors:
            connector.on_prefill_executed(request, prefill_stats)
    multi.on_prefill_executed = types.MethodType(forward, multi)
    return "test-injected-companion-09accb543"


def test_m1_multi_forwards_prefill_to_nonpreferred_dfkv_without_save():
    from dfkv_vllm.connector import DfkvStoreConnector
    from dfkv_vllm.scheduler import DfkvStoreScheduler
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

    client = FakeCycleClient()
    client.commit_outcome = "RENEWED"
    with _coordinator(client) as (coordinator, _):
        scheduler = object.__new__(DfkvStoreScheduler)
        scheduler.kv_role = "kv_both"
        scheduler._failed_load_req_ids = set()
        scheduler.load_specs = {}
        scheduler._retention = {}
        scheduler._partial_hash_hits = False
        scheduler._manager_groups = False
        scheduler._block_size = scheduler._hash_block_size = 64
        scheduler.lookup_async = scheduler.load_async = False
        scheduler.request_level_loads = False
        scheduler.cyclestore_shadow = coordinator
        scheduler.client = SimpleNamespace(
            lookup=lambda *args, **kwargs: (0, 0), discard=lambda _r: None)
        connector = object.__new__(DfkvStoreConnector)
        connector._shutdown_condition = threading.Condition()
        connector._inflight_calls = 0
        connector._shutdown = False
        connector.connector_scheduler = scheduler
        preferred = MagicMock()
        multi = object.__new__(MultiConnector)
        multi._connectors = [preferred, connector]
        request = _request()
        assert scheduler.get_num_new_matched_tokens(request, 64) in ((0, False), (None, False))
        assert coordinator.wait_for_idle()
        assert scheduler.get_num_new_matched_tokens(request, 64) == (0, False)
        assert scheduler.load_specs == {}
        assert preferred.on_prefill_executed.call_count == 0

        coordinator._wall_clock_ms = lambda: 299_500
        support_environment = _with_actual_companion_hook(multi)
        assert support_environment in (
            "native-companion-hook", "test-injected-companion-09accb543")
        assert forward_prefill_executed(multi, request, _stats()) is True
        preferred.on_prefill_executed.assert_called_once()
        op = coordinator._operations[coordinator._attempts[request.request_id]]
        scheduler.mark_cyclestore_evidence_ready(
            request.request_id, "worker:0", op.operation["complete_pages"],
            op.operation["complete_page_evidence_digest"],
            put_completed_tokens=0, committed_complete_pages=0)
        assert coordinator.wait_for_idle()
        assert len(client.commit_calls) == 1
        assert coordinator.request_finished(request.request_id)["result"] == "shadow_success"


def test_upstream_missing_multi_hook_is_explicitly_unsupported_not_commit(monkeypatch):
    from _cache_api import cache_group, full_attention_spec
    from dfkv_vllm import scheduler as scheduler_module
    import torch
    from vllm.config import CacheConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    # Exercise real DfkvStoreScheduler construction and admission, rather than
    # merely calling the guard helper directly. Legacy has no method; an explicit
    # None-valued override produces the same shape on a companion-equipped core.
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
    if getattr(MultiConnector, "on_prefill_executed", None) is not None:
        monkeypatch.setattr(MultiConnector, "on_prefill_executed", None)
    monkeypatch.setattr(
        scheduler_module, "LookupKeyClient",
        lambda _config: SimpleNamespace(
            lookup=lambda *args, **kwargs: (0, 0),
            discard=lambda _request_id: None,
        ),
    )
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=CacheConfig(
            block_size=64, prefix_caching_hash_algo="sha256"),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector", kv_role="kv_both",
            kv_connector_extra_config={"load_async": False},
        ),
        kv_events_config=None, num_hash_lookahead_tokens=0,
    )
    spec = full_attention_spec(
        block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    kv_cache_config = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[],
        kv_cache_groups=[cache_group(["layer"], spec)],
    )
    with _coordinator() as (coordinator, client):
        scheduler = scheduler_module.DfkvStoreScheduler(vllm_config, kv_cache_config)
        scheduler.cyclestore_shadow = coordinator
        request = _request()
        first = scheduler.get_num_new_matched_tokens(request, 64)
        assert first in ((0, False), (None, False))
        assert coordinator.wait_for_idle()
        if first[0] is None:
            assert scheduler.get_num_new_matched_tokens(request, 64) == (0, False)
        envelope = coordinator.request_finished(request.request_id)
        assert scheduler._prefill_hook_unavailable is True
        assert envelope["reason"] == "unsupported_prefill_hook"
        assert envelope["cycle_state"] == "unknown"
        assert client.commit_calls == []
        assert envelope["commit_projection"] is None


def _build_actual_multi_parent(monkeypatch):
    from _cache_api import cache_group, full_attention_spec
    from dfkv_vllm import scheduler as scheduler_module
    from dfkv_vllm.cyclestore_multi_connector import DfkvMultiConnector
    import torch
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
    from vllm.config import CacheConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    # Do not hand-set either parent or child method: use actual factory/wrapper
    # config. The dfkv child still receives its own connector name.
    monkeypatch.setattr(
        scheduler_module, "LookupKeyClient",
        lambda _config: SimpleNamespace(
            lookup=lambda *args, **kwargs: (0, 0),
            discard=lambda _request_id: None,
        ),
    )
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    nested = [{"kv_connector": "MockConnector", "kv_role": "kv_both"},
              {"kv_connector": "DfkvStoreConnector", "kv_role": "kv_both",
               "kv_connector_module_path": "dfkv_vllm.connector"}]
    outer_config = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"connectors": nested},
    }
    from vllm.config import KVTransferConfig
    outer = KVTransferConfig(**outer_config)
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from tests.v1.kv_connector.unit import test_multi_connector as mock_module
    del mock_module  # register built-in MockConnector through this import
    from dfkv_vllm.cyclestore_multi_connector import apply_prefill_hook_support
    del apply_prefill_hook_support
    from dfkv_vllm.connector import DfkvStoreConnector
    del DfkvStoreConnector
    config = SimpleNamespace(
        cache_config=CacheConfig(block_size=64, prefix_caching_hash_algo="sha256"),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        kv_transfer_config=outer, kv_events_config=None,
        num_hash_lookahead_tokens=0,
    )
    spec = full_attention_spec(
        block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    kv_cache_config = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[],
        kv_cache_groups=[cache_group(["layer"], spec)],
    )
    return DfkvMultiConnector(config, KVConnectorRole.SCHEDULER, kv_cache_config)


@pytest.mark.parametrize("missing", [True, False])
def test_actual_parent_wrapper_propagates_prefill_support(monkeypatch, missing):
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
    if missing:
        monkeypatch.setattr(MultiConnector, "on_prefill_executed", None,
                            raising=False)
    parent = _build_actual_multi_parent(monkeypatch)
    if not missing:
        # A documented, real forwarder—not an upstream presence assumption.
        support_environment = _with_actual_companion_hook(parent)
        from dfkv_vllm.cyclestore_multi_connector import apply_prefill_hook_support
        apply_prefill_hook_support(parent)
        assert support_environment in (
            "native-companion-hook", "test-injected-companion-09accb543")
    dfkv_child = parent._connectors[-1]
    assert dfkv_child._kv_transfer_config.kv_connector == "DfkvStoreConnector"
    scheduler = dfkv_child.connector_scheduler
    assert scheduler._prefill_hook_unavailable is missing
    coordinator = scheduler.cyclestore_shadow
    if missing:
        # No real class/socket/model: actual coordinator hook evidence only.
        with _coordinator() as (shadow, client):
            scheduler.cyclestore_shadow = shadow
            first = scheduler.get_num_new_matched_tokens(_request(), 64)
            assert first in ((0, False), (None, False))
            if first[0] is None:
                early = shadow.request_finished("attempt-1")
                assert early["reason"] == "unsupported_prefill_hook"
            assert shadow.wait_for_idle()
            if first[0] is None:
                assert scheduler.get_num_new_matched_tokens(_request(), 64) == (0, False)
            assert shadow.request_finished("attempt-1")["reason"] == "unsupported_prefill_hook"
            assert client.commit_calls == []
    else:
        assert coordinator is None


def test_direct_connector_prefill_hook_stays_noop_not_missing():
    class DirectNoop:
        calls = 0
        def on_prefill_executed(self, _request, _stats):
            self.calls += 1

    direct = DirectNoop()
    request = _request()
    assert forward_prefill_executed(direct, request, _stats()) is True
    assert direct.calls == 1


def test_legacy_absent_connector_name_preserves_existing_retain(monkeypatch):
    from _cache_api import cache_group, full_attention_spec
    from dfkv_vllm import scheduler as scheduler_module
    import torch
    from vllm.config import CacheConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    monkeypatch.setattr(
        scheduler_module, "LookupKeyClient",
        lambda _config: SimpleNamespace(
            lookup=lambda *args, **kwargs: (64, 300),
            discard=lambda _request_id: None,
        ),
    )
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        cache_config=CacheConfig(block_size=64, prefix_caching_hash_algo="sha256"),
        # Legacy fixtures carry roles and extras, not kv_connector by name.
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both", kv_connector_extra_config={"load_async": False}),
        kv_events_config=None, num_hash_lookahead_tokens=0,
    )
    spec = full_attention_spec(
        block_size=64, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    groups = [cache_group(["layer"], spec)]
    kv_cache_config = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[], kv_cache_groups=groups)
    with _coordinator() as (shadow, _):
        scheduler = scheduler_module.DfkvStoreScheduler(vllm_config, kv_cache_config)
        scheduler.cyclestore_shadow = shadow
        assert scheduler._prefill_hook_unavailable is False
        request = _request()
        first = scheduler.get_num_new_matched_tokens(request, 0)
        assert first in ((None, False), (64, False))
        assert shadow.wait_for_idle()
        if first[0] is None:
            assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
        assert scheduler._retention["attempt-1"] == (300, 300, 64)
        assert len(scheduler.load_specs) == 1


def test_m2_restart_id_reuse_rejects_before_rpc_and_same_operation_replays():
    with tempfile.TemporaryDirectory(prefix="cyclestore-m2-restart-") as root:
        root_path = Path(root)
        client = FakeCycleClient()
        coordinator = CycleShadowCoordinator(
            _settings(client, request_dir=root_path), LAYOUT, client=client)
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        expected = coordinator.request_finished(request.request_id)
        coordinator.close()

        other = _request(request.request_id, "different-operation")
        other_operation = build_operation(other, token_len=128, alignment_tokens=64, layout=LAYOUT)
        restarted_client = FakeCycleClient()
        restarted = CycleShadowCoordinator(
            _settings(restarted_client, request_dir=root_path), LAYOUT, client=restarted_client)
        try:
            assert restarted.begin_or_replay(request.request_id, other_operation) is True
            conflict = restarted.request_finished(request.request_id)
            assert conflict["reason"] == "journal_operation_identity_conflict"
            assert conflict["operation_id"] == "different-operation"
            assert conflict["operation_id"] != expected["operation_id"]
            assert restarted_client.lookup_calls == [] and restarted_client.commit_calls == []
        finally:
            restarted.close()

        same_client = FakeCycleClient()
        same = CycleShadowCoordinator(
            _settings(same_client, request_dir=root_path), LAYOUT, client=same_client)
        try:
            assert same.begin_or_replay(request.request_id, operation) is True
            assert same.request_finished(request.request_id) == expected
            assert same_client.lookup_calls == [] and same_client.commit_calls == []
        finally:
            same.close()


def test_m4_timeout_then_success_replays_original_and_freezes_degraded():
    client = FakeCycleClient()
    client.commit_transport_results = ["UNAVAILABLE", None]
    with _coordinator(client, retry_backoff_ms=50) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        while not client.commit_calls:
            time.sleep(0.001)
        frozen = coordinator.request_finished(request.request_id)
        assert frozen["result"] == "degraded"
        assert coordinator.wait_for_idle()
        assert len(client.commit_calls) == 2
        assert client.commit_calls[0] == client.commit_calls[1]
        assert coordinator.request_finished(request.request_id) == frozen
        assert coordinator.reconcile_snapshot(request.request_id)["late_applied"] is True


def test_m4_transport_retries_are_bounded_and_close_does_not_reopen():
    with tempfile.TemporaryDirectory(prefix="cyclestore-m4-close-") as root:
        client = FakeCycleClient()
        client.commit_transport_results = ["UNAVAILABLE", "UNAVAILABLE", "UNAVAILABLE", None]
        coordinator = CycleShadowCoordinator(
            _settings(client, request_dir=Path(root), retry_backoff_ms=5),
            LAYOUT, client=client)
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        assert len(client.commit_calls) == 3
        assert all(call == client.commit_calls[0] for call in client.commit_calls)
        coordinator.close()
        before = len(client.commit_calls)
        restarted = CycleShadowCoordinator(
            _settings(FakeCycleClient(), request_dir=Path(root)), LAYOUT,
            client=FakeCycleClient())
        try:
            time.sleep(0.05)
            assert len(client.commit_calls) == before
            assert restarted._operations == {}
        finally:
            restarted.close()


def test_m5_full_hit_zero_save_partial_put_and_failure_are_independent():
    client = FakeCycleClient()
    client.commit_outcome = "RENEWED"
    client.alive_depth = 1
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation, put_tokens=0)
        coordinator.on_prefill_executed(
            request.request_id, _stats(128, 128), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["physical"]["write_tokens"] == 0
        assert envelope["physical"]["committed_complete_pages"] == 0
        assert envelope["physical"]["computed_tokens"] == 0
        assert envelope["shadow_usage"]["cached_tokens"] == 128

    with _coordinator() as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation, put_tokens=64)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["physical"]["write_tokens"] == 64
        assert envelope["physical"]["committed_complete_pages"] == 1

    with _coordinator() as (coordinator, client):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation, put_tokens=64, put_failed_tokens=64)
        coordinator.on_prefill_executed(
            request.request_id, _stats(128, 0), prefill_completed_at_ms=299_500)
        assert client.commit_calls == []
        assert coordinator.request_finished(request.request_id)["reason"] == "physical_persistence_failure"


def test_m6_logical_cached_above_physical_is_rejected_not_clamped():
    client = FakeCycleClient()
    client.alive_depth = 1
    client.commit_outcome = "RENEWED"
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "logical_cached_exceeds_physical"
        assert envelope["shadow_usage"]["cached_tokens"] is None
        invalid = copy.deepcopy(envelope)
        invalid["shadow_usage"]["cached_tokens"] = 128
        invalid["shadow_usage"]["uncached_tokens"] = 0
        with pytest.raises(ValueError, match="exceeds physical cached"):
            validate_publication(invalid)


@pytest.mark.parametrize("outcome", ["E110", "E111", "E112", "110", "", "expired"])
def test_s1_non_allowlisted_outcomes_are_unknown(outcome):
    client = FakeCycleClient()
    client.commit_outcome = outcome
    client.receipt_logical = False
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["reason"] == "invalid_commit_envelope"
        assert envelope["cycle_state"] == "unknown"


def test_s2_positive_logical_false_is_not_applied():
    client = FakeCycleClient()
    client.receipt_logical = False
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] != "shadow_success"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["commit_projection"]["envelope_valid"] is False


def test_s6_deadline_freezes_without_another_admission_poll():
    client = FakeCycleClient(commit_gate=threading.Event())
    gate = client.commit_gate
    with _coordinator(client, publication_budget_ms=30) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        time.sleep(0.15)
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["reason"] == "publication_budget_exceeded"
        gate.set()
        assert coordinator.wait_for_idle()
        assert coordinator.request_finished(request.request_id) == envelope


def _producer(root, queue):
    client = FakeCycleClient()
    client.commit_outcome = "RENEWED"
    client.alive_depth = 1
    coordinator = CycleShadowCoordinator(
        _settings(client, request_dir=Path(root)), LAYOUT, client=client)
    request, operation = _admit(coordinator)
    _ready(coordinator, request, operation, put_tokens=0)
    coordinator.on_prefill_executed(request.request_id, _stats(128, 128), prefill_completed_at_ms=299_500)
    assert coordinator.wait_for_idle()
    queue.put(coordinator.request_finished(request.request_id))
    coordinator.close()


def _consumer(root, queue):
    from dfkv_vllm.scheduler import DfkvStoreScheduler

    coordinator = CycleShadowCoordinator(
        _settings(FakeCycleClient(), request_dir=Path(root)), LAYOUT,
        client=FakeCycleClient())
    scheduler = object.__new__(DfkvStoreScheduler)
    scheduler.kv_role = "kv_consumer"
    scheduler._retention = {}
    scheduler._request_trackers = {}
    scheduler._finished_lookahead_metas = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler._preempted_req_ids = set()
    scheduler._unfinished_requests = {}
    scheduler._unfinished_request_ids = set()
    scheduler._allocated_req_ids = set()
    scheduler._failed_load_req_ids = set()
    scheduler._block_size = 64
    scheduler.load_specs = {}
    scheduler._finished_lookahead_metas = {}
    scheduler.client = SimpleNamespace(discard=lambda _r: None)
    scheduler.cyclestore_shadow = coordinator
    request = _request()
    operation = coordinator.build_operation(request, 128, 64)
    coordinator.begin_or_replay(request.request_id, operation)
    scheduler.register_finished_lookahead_save(request, ([],))
    queue.put((multiprocessing.current_process().pid,
               scheduler.request_finished(request, ([],))))
    coordinator.close()


def test_s3_two_process_consumer_does_not_publish_second_degraded():
    root = tempfile.mkdtemp(prefix="cyclestore-pd-role-")
    try:
        context = multiprocessing.get_context("fork")
        queue = context.Queue()
        producer = context.Process(target=_producer, args=(root, queue))
        producer.start()
        published = queue.get(timeout=10)
        producer.join(10)
        assert producer.exitcode == 0 and published["result"] == "shadow_success"
        consumer = context.Process(target=_consumer, args=(root, queue))
        consumer.start()
        _pid, (_delay, params) = queue.get(timeout=10)
        consumer.join(10)
        assert consumer.exitcode == 0
        assert "dfkv_cyclestore_shadow" not in params
        reference = params["dfkv_cyclestore_shadow_reference"]
        assert reference["publication_emitted"] is False
        assert reference["publication_authority"] == "producer"
        assert reference["producer_publication_transported"] is False
    finally:
        shutil.rmtree(root)


@pytest.mark.parametrize("failure_sequence", [(64, 0), (0, 64)])
def test_m5_put_failure_is_conjunctive_across_contributors(failure_sequence):
    client = FakeCycleClient()
    with _coordinator(client, contributors=("tp:0", "tp:1")) as (coordinator, _):
        request, operation = _admit(coordinator)
        for contributor, failed in zip(("tp:0", "tp:1"), failure_sequence):
            coordinator.mark_evidence_ready(
                request.request_id, contributor, operation["complete_pages"],
                operation["complete_page_evidence_digest"],
                put_completed_tokens=64, committed_complete_pages=1,
                put_failed_tokens=failed)
        coordinator.on_prefill_executed(
            request.request_id, _stats(128, 0), prefill_completed_at_ms=299_500)
        assert client.commit_calls == []
        assert coordinator.request_finished(request.request_id)["reason"] == "physical_persistence_failure"


def test_m4_restore_cannot_reset_global_attempt_ceiling():
    with tempfile.TemporaryDirectory(prefix="cyclestore-retry-ceiling-") as root:
        client = FakeCycleClient()
        client.commit_transport_results = ["UNAVAILABLE"] * 4
        coordinator = CycleShadowCoordinator(
            _settings(client, request_dir=Path(root), retry_backoff_ms=5),
            LAYOUT, client=client)
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        coordinator.request_finished(request.request_id)
        assert len(client.commit_calls) == 3
        coordinator._closed = True  # crash-style quiescence without closed-state journal

        for _ in range(2):
            recovered_client = FakeCycleClient()
            recovered = CycleShadowCoordinator(
                _settings(recovered_client, request_dir=Path(root)), LAYOUT,
                client=recovered_client)
            try:
                op = recovered._operations[recovered._attempts[request.request_id]]
                assert op.commit_attempts == 3
                assert op.retry_due_monotonic is None
                assert len(recovered_client.commit_calls) == 0
            finally:
                # Crash recovery (not graceful close) must preserve exhausted
                # retry state; graceful close after that remains non-reopening.
                recovered._closed = True
        assert len(client.commit_calls) == 3


def test_operation_id_conflict_zero_digest_is_definite_negative_final():
    client = FakeCycleClient()
    client.commit_outcome = "OPERATION_ID_CONFLICT"
    client.receipt_logical = False
    real_call = client.call

    def zero_digest(operation, request):
        response = real_call(operation, request)
        if operation == "commit":
            response["receipt"]["pathDigest"] = ""
        return response

    client.call = zero_digest
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "OPERATION_ID_CONFLICT"
        assert envelope["cycle_state"] == "deterministic_negative"
        assert envelope["commit_projection"]["envelope_valid"] is True


@pytest.mark.parametrize(
    ("digest_field", "bad_value"),
    [
        ("canonicalPathDigest", None),
        ("canonicalPathDigest", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="),
        ("completePageEvidenceDigest", None),
        ("completePageEvidenceDigest", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="),
    ],
)
def test_live_lookup_rejects_absent_or_changed_operation_digests(digest_field, bad_value):
    client = FakeCycleClient()
    real_call = client.call

    def contradictory_lookup(operation_name, request):
        response = real_call(operation_name, request)
        if operation_name == "lookup":
            if bad_value is None:
                response["payload"].pop(digest_field)
            else:
                response["payload"][digest_field] = bad_value
        return response

    client.call = contradictory_lookup
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        expected_digest = operation["lookup_request"]["path"][digest_field]
        assert bad_value != expected_digest
        op = coordinator._operations[coordinator._attempts[request.request_id]]
        assert op.token is None and op.payload is None
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "invalid_lookup_snapshot"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["lookup_projection"] is None
        assert client.commit_calls == []


def test_full_evidence_fallback_with_original_digests_can_commit():
    client = FakeCycleClient()
    real_call = client.call
    fallback_paths = []

    def full_evidence_fallback(operation_name, request):
        if operation_name in ("lookup", "commit"):
            path = request["path"]
            assert path["pages"]
            fallback_paths.append(copy.deepcopy(path))
        response = real_call(operation_name, request)
        if operation_name == "lookup":
            assert (response["payload"]["canonicalPathDigest"] ==
                    request["path"]["canonicalPathDigest"])
            assert (response["payload"]["completePageEvidenceDigest"] ==
                    request["path"]["completePageEvidenceDigest"])
        return response

    client.call = full_evidence_fallback
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "shadow_success"
        assert envelope["evidence_mode"] == "full_evidence"
        assert envelope["lookup_projection"]["canonical_path_digest"] == (
            operation["lookup_request"]["path"]["canonicalPathDigest"])
        assert envelope["lookup_projection"]["complete_page_evidence_digest"] == (
            operation["lookup_request"]["path"]["completePageEvidenceDigest"])
        assert fallback_paths == [operation["lookup_request"]["path"]] * 2


def test_terminal_evidence_fallback_preserves_fault_identity_not_in_flight():
    client = FakeCycleClient()
    real_call = client.call
    commit_requests = []

    def terminal_fallback(operation_name, request):
        if operation_name == "commit":
            commit_requests.append(copy.deepcopy(request))
            return {"transportError": "INVALID_EVIDENCE",
                    "evidenceFallbackRequired": True,
                    "shadowOnly": True, "noReplication": False}
        return real_call(operation_name, request)

    client.call = terminal_fallback
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        op = coordinator._operations[coordinator._attempts[request.request_id]]
        assert op.commit_done is True and op.retry_due_monotonic is None
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "INVALID_EVIDENCE"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["commit_projection"]["transport_error"] == "INVALID_EVIDENCE"
        assert envelope["commit_projection"]["evidence_fallback_required"] is True
        assert envelope["commit_projection"]["envelope_valid"] is False
        assert len(commit_requests) == 1


def test_exhausted_transport_retry_publishes_terminal_error_not_in_flight():
    client = FakeCycleClient()
    client.commit_transport_results = ["UNAVAILABLE"] * 3
    with _coordinator(client, retry_backoff_ms=1) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        assert len(client.commit_calls) == 3
        op = coordinator._operations[coordinator._attempts[request.request_id]]
        assert op.commit_done is True and op.retry_due_monotonic is None
        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "UNAVAILABLE"
        assert envelope["reason"] != "commit_in_flight"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["commit_projection"]["transport_error"] == "UNAVAILABLE"
        assert envelope["commit_projection"]["evidence_fallback_required"] is False
        assert envelope["commit_projection"]["envelope_valid"] is False
        assert len(client.commit_calls) == 3


def test_receipt_before_prefill_is_terminal_invalid_not_transport_loss():
    client = FakeCycleClient()
    client.accepted_at = 299_499
    real_call = client.call
    commit_responses = []

    def record_commit_response(operation_name, request):
        response = real_call(operation_name, request)
        if operation_name == "commit":
            commit_responses.append(copy.deepcopy(response))
        return response

    client.call = record_commit_response
    with _coordinator(client) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        op = coordinator._operations[coordinator._attempts[request.request_id]]
        assert op.commit_done is True and op.retry_due_monotonic is None
        assert op.commit_attempts == 1
        assert op.commit_response == commit_responses[0]
        assert "clientError" not in op.commit_response

        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "invalid_commit_envelope"
        assert envelope["cycle_state"] == "unknown"
        assert envelope["shadow_usage"]["cache_write_tokens"] is None
        projection = envelope["commit_projection"]
        assert projection["outcome"] == "ROOT_CYCLE_CREATED"
        assert projection["accepted_at_ms"] == 299_499
        assert projection["transport_error"] == "RESULT_UNSPECIFIED"
        assert projection["receipt_digest"] == "cmVjZWlwdA=="
        assert projection["envelope_valid"] is False
        assert projection["logical_commit_applied"] is False
        assert projection["billing_eligible_for_new_cycle"] is False
        assert coordinator.request_finished(request.request_id) == envelope
        assert len(client.commit_calls) == 1
        validate_publication(envelope)

        # A genuinely authoritative projection still fails closed; only the
        # invalid raw response is retained as diagnostic degraded evidence.
        authoritative = copy.deepcopy(envelope)
        authoritative["commit_projection"]["envelope_valid"] = True
        with pytest.raises(ValueError, match="accepted_at precedes"):
            validate_publication(authoritative)


def test_authoritative_negative_before_prefill_is_definite_terminal():
    client = FakeCycleClient()
    client.commit_outcome = "INVALID_EVIDENCE"
    client.receipt_logical = False
    client.accepted_at = 299_499
    real_call = client.call
    commit_responses = []

    def record_negative_response(operation_name, request):
        response = real_call(operation_name, request)
        if operation_name == "commit":
            response["evidenceFallbackRequired"] = True
            commit_responses.append(copy.deepcopy(response))
        return response

    client.call = record_negative_response
    with _coordinator(client, retry_backoff_ms=1) as (coordinator, _):
        request, operation = _admit(coordinator)
        _ready(coordinator, request, operation)
        coordinator.on_prefill_executed(
            request.request_id, _stats(), prefill_completed_at_ms=299_500)
        assert coordinator.wait_for_idle()
        op = coordinator._operations[coordinator._attempts[request.request_id]]
        assert op.commit_done is True and op.retry_due_monotonic is None
        assert op.commit_attempts == 1
        assert op.commit_response == commit_responses[0]
        assert "clientError" not in op.commit_response

        envelope = coordinator.request_finished(request.request_id)
        assert envelope["result"] == "degraded"
        assert envelope["reason"] == "INVALID_EVIDENCE"
        assert envelope["cycle_state"] == "deterministic_negative"
        assert envelope["prefill_completed_at_ms"] == 299_500
        assert envelope["shadow_usage"]["cache_write_tokens"] is None
        projection = envelope["commit_projection"]
        assert projection["outcome"] == "INVALID_EVIDENCE"
        assert projection["accepted_at_ms"] == 299_499
        assert projection["transport_error"] == "RESULT_UNSPECIFIED"
        assert projection["receipt_digest"] == "cmVjZWlwdA=="
        assert projection["evidence_fallback_required"] is True
        assert projection["envelope_valid"] is True
        assert projection["logical_commit_applied"] is False
        assert projection["billing_eligible_for_new_cycle"] is False
        validate_publication(envelope)
        assert coordinator.request_finished(request.request_id) == envelope
        assert len(client.commit_calls) == len(commit_responses) == 1

        contradictory_negative = copy.deepcopy(envelope)
        contradictory_negative["commit_projection"]["logical_commit_applied"] = True
        with pytest.raises(ValueError, match="accepted_at precedes"):
            validate_publication(contradictory_negative)
