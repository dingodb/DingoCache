# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from vllm-project/vllm-ascend
# (vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/).
"""DfkvStoreConnector - KV cache connector using DfkvDistributedStore.

Unlike DfkvConnector which does direct P2P transfer, this connector
uses DfkvDistributedStore as a shared KV cache pool. Both producer
and consumer instances read/write KV to/from the store independently,
enabling prefix caching via hash-based deduplication.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
import threading
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_events import (
    BlockStored,
    KVCacheEvent,
    KVConnectorKVEvents,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)
from vllm.forward_context import ForwardContext
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from dfkv_common.config_check import validate_extra_config

try:
    from vllm.config.kv_transfer import KVCacheAccess
except ImportError:  # vLLM before #66605 lists RDMA connectors by name
    KVCacheAccess = None

from .data import (
    DfkvStoreConnectorMetadata,
    VLLM_RAW_LAYOUT,
    requires_request_level_loads,
)
from .metrics import DfkvStoreConnectorStats, DfkvStorePromMetrics
from .scheduler import DfkvStoreScheduler
from .transfer_protocol import (
    HAS_NATIVE_TRANSFER_RESULTS,
    LegacyReceiveFailures,
    TransferResults,
    install_legacy_failure_bridge,
)
from .worker import DfkvStoreWorker

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig

logger = init_logger(__name__)



# kv_connector_extra_config keys that select the stored bytes' identity (a
# near-miss of one fails startup) and keys read as integers.
EXTRA_CONFIG_IDENTITY_KEYS = (
    "model_revision", "require_model_revision", "share_across_dp_sizes",
    "tenant_id", "enable_cross_layers_blocks")
EXTRA_CONFIG_INTEGER_KEYS = (
    "batch_concurrency", "mds_poll_ms", "recv_workers", "load_window_keys",
    "lookup_cache_ttl_ms", "lookup_timeout_ms", "lookup_rpc_port")

class DfkvStoreKVEvents(KVConnectorKVEvents):
    """KV event aggregation for DfkvStoreConnector.

    A block event is common once every worker holding part of that block has
    reported it. Replicated groups are striped, so one report stands for
    ``group_tp_replication_factors[group_idx]`` workers.
    """

    def __init__(
        self,
        num_workers: int,
        group_tp_replication_factors: Sequence[int] = (),
    ) -> None:
        if num_workers <= 0:
            raise ValueError("num_workers must be greater than zero.")
        self._event_counter: Counter[KVCacheEvent] = Counter()
        self._num_workers = num_workers
        self._group_tp_replication_factors = tuple(group_tp_replication_factors)

    def _replication_factor(self, event: KVCacheEvent) -> int:
        if not isinstance(event, BlockStored) or event.group_idx is None:
            return 1
        return self._group_tp_replication_factors[event.group_idx]

    def add_events(self, events: list[KVCacheEvent]) -> None:
        self._event_counter.update(events)

    def aggregate(self) -> "DfkvStoreKVEvents":
        common_events = [
            event
            for event, count in self._event_counter.items()
            if count * self._replication_factor(event) >= self._num_workers
        ]
        self._event_counter = Counter(common_events)
        self._num_workers = 1
        return self

    def increment_workers(self, count: int = 1) -> None:
        self._num_workers += count

    def get_all_events(self) -> list[KVCacheEvent]:
        return list(self._event_counter.elements())

    def get_number_of_workers(self) -> int:
        return self._num_workers

    def clear_events(self) -> None:
        self._event_counter.clear()
        self._num_workers = 1

    def __repr__(self) -> str:
        return f"<DfkvStoreKVEvents events={self.get_all_events()}>"


class DfkvStoreConnector(KVConnectorBase_V1, SupportsHMA):
    """KV connector using DfkvDistributedStore as shared KV pool."""

    # Wire/storage schema, intentionally not operator-configurable.
    storage_layout_id = VLLM_RAW_LAYOUT

    @classmethod
    def supports_sleep_mode(cls, kv_transfer_config: "KVTransferConfig") -> bool:
        # KV pages are registered with the RDMA NIC (GPUDirect) at startup;
        # sleep/wake remaps them to new physical pages, leaving the memory
        # registrations stale.
        return False

    @classmethod
    def kv_cache_access(cls, kv_transfer_config: "KVTransferConfig") -> "KVCacheAccess":
        # The workers register the device KV cache with the RDMA NIC, so the
        # extensible KV cache must back each segment with one physical chunk.
        return KVCacheAccess.REGISTERS

    @property
    def prefer_cross_layer_blocks(self) -> bool:
        extra_config = self._kv_transfer_config.kv_connector_extra_config
        return (
            str(extra_config.get("enable_cross_layers_blocks", "False")).lower()
            == "true"
        )

    @staticmethod
    def _validate_kv_cache_config(
        vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
    ) -> None:
        from .cache_api import is_cross_attention

        unsupported: list[str] = []
        for g_idx, group in enumerate(kv_cache_config.kv_cache_groups):
            if is_cross_attention(group):
                unsupported.append(f"group {g_idx}: CrossAttention")
        # NOTE: multi-group (hybrid attention, e.g. GLM-5.2 DSA = MLA + sparse
        # indexer groups) together with PCP/DCP > 1 is now supported: each group
        # is normalized to scheduler_block_size in the worker and every rank
        # stores/loads only its own physical shard under its @pcp{r}@dcp{r} key,
        # so the per-group store/load masks stay correct regardless of how a
        # given group shards under CP. (Previously guarded off.)
        if unsupported:
            raise ValueError(
                "DfkvStoreConnector does not support: " + "; ".join(unsupported)
            )

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,  # type: ignore[arg-type]
        )
        assert vllm_config.kv_transfer_config is not None
        assert kv_cache_config is not None, "kv_cache_config is required"
        validate_extra_config(
            vllm_config.kv_transfer_config.kv_connector_extra_config or {},
            identity_keys=EXTRA_CONFIG_IDENTITY_KEYS,
            integer_keys=EXTRA_CONFIG_INTEGER_KEYS,
            label="kv_connector_extra_config")
        self._validate_kv_cache_config(vllm_config, kv_cache_config)
        self._kv_cache_config = kv_cache_config
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        self._kv_cache_events: DfkvStoreKVEvents | None = None
        self._shutdown_condition = threading.Condition()
        self._inflight_calls = 0
        self._shutdown = False
        self._shutdown_complete = False
        self._legacy_failed_recving: set[str] = set()

        self.connector_scheduler: DfkvStoreScheduler | None = None
        self.connector_worker: DfkvStoreWorker | None = None

        if role == KVConnectorRole.SCHEDULER:
            if (
                not HAS_NATIVE_TRANSFER_RESULTS
                and requires_request_level_loads(kv_cache_config)
            ):
                install_legacy_failure_bridge()
            self.connector_scheduler = DfkvStoreScheduler(
                vllm_config, kv_cache_config
            )
        else:
            self.connector_worker = DfkvStoreWorker(vllm_config, kv_cache_config)

    # ============================================================
    # Scheduler-side methods
    # ============================================================

    def may_load_async(self, request: Request) -> bool:
        """Match this connector's actual load admission, including HMA layouts."""
        scheduler = self.connector_scheduler
        return bool(
            scheduler and (scheduler.load_async or scheduler.request_level_loads)
        )

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        self._begin_call()
        try:
            assert self.connector_scheduler is not None
            return self.connector_scheduler.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        finally:
            self._finish_call()

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ):
        self._begin_call()
        try:
            assert self.connector_scheduler is not None
            return self.connector_scheduler.update_state_after_alloc(
                request, blocks, num_external_tokens
            )
        finally:
            self._finish_call()

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        self._begin_call()
        try:
            assert self.connector_scheduler is not None
            return self.connector_scheduler.build_connector_meta(scheduler_output)
        finally:
            self._finish_call()

    def on_prefill_executed(self, request: Request, prefill_stats: Any) -> None:
        """Companion vLLM core hook; not present in unpatched upstream cores."""
        self._begin_call()
        try:
            assert self.connector_scheduler is not None
            self.connector_scheduler.on_prefill_executed(request, prefill_stats)
        finally:
            self._finish_call()

    def mark_cyclestore_evidence_ready(
        self, request_id: str, contributor: str, complete_pages: int,
        physical_evidence_digest: bytes, put_completed_tokens: int | None = None,
        committed_complete_pages: int | None = None, put_failed_tokens: int = 0,
    ) -> None:
        """Ingress for the operation-level full-rank/PP/KDA evidence aggregator."""
        self._begin_call()
        try:
            assert self.connector_scheduler is not None
            self.connector_scheduler.mark_cyclestore_evidence_ready(
                request_id, contributor, complete_pages, physical_evidence_digest,
                put_completed_tokens, committed_complete_pages, put_failed_tokens)
        finally:
            self._finish_call()

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._begin_call()
        try:
            assert self.connector_scheduler is not None
            return self.connector_scheduler.request_finished(request, (block_ids,))
        finally:
            self._finish_call()

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._begin_call()
        try:
            assert self.connector_scheduler is not None
            return self.connector_scheduler.request_finished(request, block_ids)
        finally:
            self._finish_call()

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        self._begin_call()
        try:
            assert self.connector_scheduler is not None
            return self.connector_scheduler.register_finished_partial_tail(
                request, block_ids, partial_tail_offloads
            )
        finally:
            self._finish_call()

    def reset_cache(self) -> bool | None:
        """Reset the external Dfkv store on prefix-cache reset.

        Drains the worker send queue, then runs ``remove_all`` on the
        Dfkv master. Caller must first pause generation (e.g.
        ``pause_generation``) so no new puts are enqueued during drain.

        Returns True on ack, False on failure, None for the worker role.
        """
        self._begin_call()
        try:
            if self.role == KVConnectorRole.SCHEDULER:
                assert self.connector_scheduler is not None
                # Clear local references to keys we're about to wipe.
                self.connector_scheduler.load_specs.clear()
                self._kv_cache_events = None
                return self.connector_scheduler.reset_store()
            return None
        finally:
            self._finish_call()

    def update_connector_output(self, connector_output: KVConnectorOutput):
        assert self.connector_scheduler is not None
        self.connector_scheduler.update_connector_output(connector_output)
        kv_cache_events = connector_output.kv_cache_events
        if not kv_cache_events or not isinstance(
            kv_cache_events, DfkvStoreKVEvents
        ):
            return

        if self._kv_cache_events is None:
            self._kv_cache_events = kv_cache_events
        else:
            self._kv_cache_events.add_events(kv_cache_events.get_all_events())
            self._kv_cache_events.increment_workers(
                kv_cache_events.get_number_of_workers()
            )

    def take_events(self) -> Iterable[KVCacheEvent]:
        if self._kv_cache_events is not None:
            self._kv_cache_events.aggregate()
            yield from self._kv_cache_events.get_all_events()
            self._kv_cache_events.clear_events()
            self._kv_cache_events = None

    # ============================================================
    # Worker-side methods
    # ============================================================
    def _begin_call(self) -> None:
        """Admit one API call while connector state is fully available."""
        with self._shutdown_condition:
            if self._shutdown:
                raise RuntimeError("dfkv connector is shut down")
            self._inflight_calls += 1

    def _finish_call(self) -> None:
        with self._shutdown_condition:
            self._inflight_calls -= 1
            if self._inflight_calls == 0:
                self._shutdown_condition.notify_all()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        self._begin_call()
        try:
            assert self.connector_worker is not None
            self.connector_worker.register_kv_caches(kv_caches)
        finally:
            self._finish_call()

    def unregister_kv_caches(self) -> None:
        # vLLM releases the KV cache's physical memory next, and remaps it on
        # restore_kv_caches: the GPUDirect memory registrations, which cannot
        # be dropped, would then point at freed pages.
        raise RuntimeError(
            "DfkvStoreConnector cannot release the KV cache's memory "
            "(release_kv_cache_memory, or a weight update borrowing it): its "
            "RDMA memory registrations cannot follow the remap."
        )

    def register_cross_layers_kv_cache(
        self, kv_cache: torch.Tensor, attn_backend: type
    ):
        self._begin_call()
        try:
            assert self.connector_worker is not None
            assert (
                self._kv_cache_config is not None
                and len(self._kv_cache_config.kv_cache_groups) == 1
            ), "Cross-layer KV cache does not supported with hybrid models"
            self.connector_worker.register_cross_layers_kv_caches(kv_cache)
        finally:
            self._finish_call()

    def handle_preemptions(
        self, kv_connector_metadata: KVConnectorMetadata
    ) -> None:
        self._begin_call()
        try:
            assert self.connector_worker is not None
            assert isinstance(
                kv_connector_metadata, DfkvStoreConnectorMetadata
            )
            self.connector_worker.handle_preemptions(kv_connector_metadata)
        finally:
            self._finish_call()

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        self._begin_call()
        try:
            # Async loads are issued during result collection. Inline loads
            # fence prior kernels before touching destination blocks.
            assert self.connector_worker is not None
            metadata = self._get_connector_metadata()
            assert isinstance(metadata, DfkvStoreConnectorMetadata)
            self.connector_worker.start_load_kv(metadata)
        finally:
            self._finish_call()

    def wait_for_layer_load(self, layer_name: str) -> None:
        self._begin_call()
        try:
            # No layerwise support - no-op
            return
        finally:
            self._finish_call()

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        self._begin_call()
        try:
            # No layerwise support - no-op
            return
        finally:
            self._finish_call()

    def wait_for_save(self):
        self._begin_call()
        try:
            # Result collection submits stores and fences mutable/windowed sources.
            return
        finally:
            self._finish_call()

    def _collect_transfer_results(self, finished_req_ids: set[str]) -> TransferResults:
        assert self.connector_worker is not None
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, DfkvStoreConnectorMetadata)
        return self.connector_worker.get_transfer_results(finished_req_ids, metadata)

    def get_transfer_results(self, finished_req_ids: set[str]) -> TransferResults:
        """Return native outcomes without also publishing legacy metadata."""
        self._begin_call()
        try:
            return self._collect_transfer_results(finished_req_ids)
        finally:
            self._finish_call()

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str], set[str]]:
        """Adapt one outcome snapshot to the legacy completion/metadata hooks."""
        self._begin_call()
        try:
            results = self._collect_transfer_results(finished_req_ids)
            with self._shutdown_condition:
                self._legacy_failed_recving.update(results.failed_recving)
            return results.finished_sending, results.finished_recving
        finally:
            self._finish_call()

    def build_connector_worker_meta(self) -> LegacyReceiveFailures | None:
        self._begin_call()
        try:
            with self._shutdown_condition:
                failed_recving = self._legacy_failed_recving
                if not failed_recving:
                    return None
                self._legacy_failed_recving = set()
            return LegacyReceiveFailures(failed_recving=failed_recving)
        finally:
            self._finish_call()

    def get_block_ids_with_load_errors(self) -> set[int]:
        self._begin_call()
        try:
            assert self.connector_worker is not None
            return self.connector_worker.get_block_ids_with_load_errors()
        finally:
            self._finish_call()

    def get_kv_connector_kv_cache_events(
        self,
    ) -> DfkvStoreKVEvents | None:
        self._begin_call()
        try:
            assert self.connector_worker is not None
            worker = self.connector_worker
            if not worker.enable_kv_events or worker.kv_send_thread is None:
                return None
            # An empty container still counts this worker toward the quorum.
            kv_events = DfkvStoreKVEvents(
                num_workers=1,
                group_tp_replication_factors=worker.group_tp_replication_factors,
            )
            kv_events.add_events(worker.get_kv_events())
            return kv_events
        finally:
            self._finish_call()

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        self._begin_call()
        try:
            if self.connector_worker is None:
                return None
            return self.connector_worker.get_kv_connector_stats()
        finally:
            self._finish_call()

    def shutdown(self) -> None:
        """Drain admitted API calls, then release connector state exactly once."""
        with self._shutdown_condition:
            if self._shutdown:
                while not self._shutdown_complete:
                    self._shutdown_condition.wait()
                return
            self._shutdown = True
            self._shutdown_condition.notify_all()
            while self._inflight_calls:
                self._shutdown_condition.wait()

        errors: list[Exception] = []
        try:
            if self.connector_worker is not None:
                try:
                    self.connector_worker.close()
                except Exception as error:
                    errors.append(error)
            if self.connector_scheduler is not None:
                try:
                    self.connector_scheduler.close()
                except Exception as error:
                    errors.append(error)
        finally:
            with self._shutdown_condition:
                self._legacy_failed_recving.clear()
                self._shutdown_complete = True
                self._shutdown_condition.notify_all()

        if errors:
            raise RuntimeError(
                f"dfkv connector shutdown had {len(errors)} cleanup error(s)"
            ) from errors[0]

    @classmethod
    def build_kv_connector_stats(
        cls, data: dict[str, Any] | None = None
    ) -> KVConnectorStats | None:
        return (
            DfkvStoreConnectorStats(data=data)
            if data is not None
            else DfkvStoreConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> KVConnectorPromMetrics:
        return DfkvStorePromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )


# MultiConnector reconstructs cross-process statistics by class name rather
# than module path. Register the same external class for that supported route.
try:
    KVConnectorFactory.register_connector(
        "DfkvStoreConnector", __name__, "DfkvStoreConnector"
    )
except ValueError:
    if KVConnectorFactory.get_connector_class_by_name(
        "DfkvStoreConnector"
    ) is not DfkvStoreConnector:
        raise
