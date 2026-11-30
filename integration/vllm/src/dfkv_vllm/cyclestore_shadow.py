# SPDX-License-Identifier: Apache-2.0
"""Default-off CycleStore shadow admission, commit and publication sidecar.

The real transport is the S3 ``dfkv_cycle_controller`` protobuf-JSON client.
There is deliberately no second Python RPC wire implementation here.  All
semantic commit decisions remain in the replicated CycleStore service; this
module only fixes engine evidence, preserves the original token/time inputs,
and freezes the first shadow publication.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
import copy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import queue
import struct
import subprocess
import threading
import time
from typing import Any, Callable, Mapping


CYCLE_PARAM = "dfkv_cyclestore"
SHADOW_USAGE_PARAM = "dfkv_cyclestore_shadow"
SHADOW_REFERENCE_PARAM = "dfkv_cyclestore_shadow_reference"
POSITIVE_OUTCOMES = frozenset({
    "ROOT_CYCLE_CREATED", "PATH_COVERAGE_CREATED", "RENEWED",
})
NEGATIVE_OUTCOMES = frozenset({
    "CONFLICT", "EXPIRED", "STALE_LOOKUP_TOKEN", "OPERATION_ID_CONFLICT",
    "EVIDENCE_CONFLICT", "TTL_CONFLICT", "INVALID_EVIDENCE", "STALE_EPOCH_FENCE",
})
MAX_COMMIT_ATTEMPTS = 3
def _b64(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _lp(value: bytes) -> bytes:
    if len(value) > 0xFFFFFFFF:
        raise ValueError("CycleStore canonical field is too large")
    return struct.pack(">I", len(value)) + value


def _domain_digest(domain: str, body: bytes) -> bytes:
    return hashlib.sha256(_lp(domain.encode("utf-8")) + _lp(body)).digest()


def _path_bytes(pages: list[Mapping[str, Any]], complete: bool) -> bytes:
    encoded = bytearray(struct.pack(">I", len(pages)))
    for expected_depth, page in enumerate(pages):
        page_hash = page["hash"]
        physical_digest = page["physical_digest"]
        if not isinstance(page_hash, bytes) or not page_hash:
            raise ValueError("CycleStore page hash must be nonempty bytes")
        if page["depth"] != expected_depth:
            raise ValueError("CycleStore path depths must be contiguous")
        if not isinstance(physical_digest, bytes) or len(physical_digest) != 32:
            raise ValueError("physical page evidence must be a SHA-256 digest")
        encoded += _lp(page_hash) + struct.pack(">I", page["depth"])
        if complete:
            encoded += _lp(physical_digest)
    encoded.append(0)  # has_expected_tip=false in S2 record schema v1.
    return bytes(encoded)


def canonical_path_digests(pages: list[Mapping[str, Any]]) -> tuple[bytes, bytes]:
    """Match S2 ``EncodeCanonical/CompletePageEvidence`` byte for byte."""
    canonical = struct.pack(">I", 1) + _path_bytes(pages, False)
    complete = struct.pack(">I", 1) + _path_bytes(pages, True)
    return (
        _domain_digest("cyclestore.canonical_path.v1", canonical),
        _domain_digest("cyclestore.complete_page_evidence.v1", complete),
    )


def forward_prefill_executed(connector: Any, request: Any, prefill_stats: Any) -> bool:
    """Invoke an existing prefill hook, or explicitly reject unsupported Multi.

    Upstream vLLM ``MultiConnector`` inherits ``KVConnectorBase_V1`` but does not
    forward this optional hook. Absence is an explicit unsupported environment,
    not completed prefill evidence. Direct connectors retain their normal call.
    No token, operation, timing evidence or fallback commit is fabricated.
    """
    callback = getattr(connector, "on_prefill_executed", None)
    if callback is not None:
        callback(request, prefill_stats)
        return True
    for child in getattr(connector, "_connectors", ()):
        scheduler = getattr(child, "connector_scheduler", None)
        shadow = getattr(scheduler, "cyclestore_shadow", None)
        if shadow is not None:
            shadow.degrade_attempt(request.request_id, "unsupported_prefill_hook")
    return False


def _page_hash(value: Any) -> bytes:
    if not isinstance(value, bytes) or not value:
        raise ValueError("vLLM block hashes must be nonempty bytes")
    return value


def build_operation(
    request: Any,
    *,
    token_len: int,
    alignment_tokens: int,
    layout: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the immutable FamilyKey + operation + complete-page candidate."""
    params = getattr(request, "kv_transfer_params", None)
    cycle = params.get(CYCLE_PARAM) if isinstance(params, dict) else None
    if not isinstance(cycle, dict) or cycle.get("schema_version") != 1:
        raise ValueError("missing dfkv_cyclestore schema_version=1")
    operation_id = cycle.get("operation_id")
    scope_id = cycle.get("scope_id")
    domain_id = cycle.get("cache_domain_id")
    ttl = cycle.get("requested_ttl")
    for name, value in (("operation_id", operation_id), ("scope_id", scope_id),
                        ("cache_domain_id", domain_id)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"CycleStore {name} must be a nonempty string")
    if ttl not in ("TTL_5M", "TTL_1H"):
        raise ValueError("CycleStore requested_ttl must be TTL_5M or TTL_1H")
    if token_len <= 0 or token_len % alignment_tokens:
        raise ValueError("CycleStore candidate is not complete-page aligned")
    hashes = list(getattr(request, "block_hashes", ()))
    page_count = token_len // alignment_tokens
    if page_count == 0 or len(hashes) < page_count:
        raise ValueError("CycleStore candidate has no complete page evidence")
    layout_digest = layout.get("layout_digest")
    if not isinstance(layout_digest, str) or len(layout_digest) != 64:
        raise ValueError("CycleStore layout_digest must be 64 hexadecimal characters")
    try:
        layout_bytes = bytes.fromhex(layout_digest)
    except ValueError as error:
        raise ValueError("CycleStore layout_digest is not hexadecimal") from error
    pages = []
    for depth, value in enumerate(hashes[:page_count]):
        page_hash = _page_hash(value)
        physical = _domain_digest(
            "dfkv.cyclestore.engine_physical_page.v1",
            layout_bytes + struct.pack(">I", depth) + _lp(page_hash),
        )
        pages.append({"hash": page_hash, "depth": depth,
                      "physical_digest": physical})
    canonical, complete = canonical_path_digests(pages)
    path = {
        "pages": [
            {"pageHash": _b64(page["hash"]), "depth": page["depth"],
             "physicalEvidenceDigest": _b64(page["physical_digest"])}
            for page in pages
        ],
        "canonicalPathDigest": _b64(canonical),
        "completePageEvidenceDigest": _b64(complete),
    }
    return {
        "schema_version": 1,
        "operation_id": operation_id,
        "attempt_id": request.request_id,
        "scope_id": scope_id,
        "cache_domain_id": domain_id,
        "family_root_hash": pages[0]["hash"],
        "page_tokens": alignment_tokens,
        "complete_pages": len(pages),
        "lookup_request": {
            "family": {
                "scopeId": scope_id,
                "cacheDomainId": domain_id,
                "familyRootHash": _b64(pages[0]["hash"]),
            },
            "operationId": operation_id,
            "path": path,
            "requestedTtl": ttl,
        },
        "canonical_path_digest": canonical,
        "complete_page_evidence_digest": complete,
    }


def _journal_identity(operation: Mapping[str, Any], prefill_ms: int | None,
                      *, include_prefill: bool = True) -> dict[str, Any]:
    request = operation["lookup_request"]
    identity = {
        "operation_id": operation["operation_id"],
        "scope_id": operation["scope_id"],
        "cache_domain_id": operation["cache_domain_id"],
        "family_root_hash": _b64(operation["family_root_hash"]),
        "lookup_request_digest": hashlib.sha256(
            json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest(),
        "canonical_path_digest": request["path"]["canonicalPathDigest"],
        "complete_page_evidence_digest": request["path"]["completePageEvidenceDigest"],
    }
    if include_prefill:
        identity["prefill_completed_at_ms"] = prefill_ms
    return identity


def _journal_record_identity(record: Mapping[str, Any]) -> dict[str, Any] | None:
    identity = record.get("operation_identity")
    return identity if isinstance(identity, dict) else None


class SubprocessCycleStoreClient:
    """Reuse the actual S3 C++ CycleStore_Stub CLI; do not invent brpc bindings."""

    def __init__(self, settings: "CycleShadowSettings") -> None:
        self.settings = settings
        self._commit_calls = 0
        settings.request_dir.mkdir(parents=True, exist_ok=True)

    def call(self, operation: str, request: Mapping[str, Any]) -> dict[str, Any]:
        if operation not in ("lookup", "commit"):
            raise ValueError("unsupported CycleStore operation")
        serial = f"{time.time_ns()}-{threading.get_ident()}-{os.getpid()}"
        path = self.settings.request_dir / f"{operation}-{serial}.json"
        # Unique request/response files are audit evidence, not temporary wire
        # files to be silently discarded after a subprocess returns.
        path.write_text(json.dumps(request, sort_keys=True), encoding="utf-8")
        address = self.settings.address
        if operation == "commit" and self.settings.replica_addresses:
            addresses = self.settings.replica_addresses
            address = addresses[self._commit_calls % len(addresses)]
            self._commit_calls += 1
        command = [
            str(self.settings.controller_binary), f"--mode={operation}",
            f"--address={address}", f"--request_file={path}",
            f"--rpc_timeout_ms={self.settings.rpc_timeout_ms}",
        ]
        try:
            completed = subprocess.run(
                command, text=True, capture_output=True,
                timeout=self.settings.rpc_timeout_ms / 1000 + 2,
                env={**os.environ, "HISTFILE": "/dev/null"}, check=False,
            )
            if completed.returncode != 0:
                response = {"transportError": "UNAVAILABLE",
                            "clientReturncode": completed.returncode,
                            "clientStderr": completed.stderr}
            else:
                response = json.loads(completed.stdout)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
            response = {"transportError": "UNAVAILABLE",
                        "clientError": f"{type(error).__name__}: {error}"}
        try:
            path.with_suffix(".response.json").write_text(
                json.dumps(response, sort_keys=True), encoding="utf-8")
        except OSError as error:
            # Audit failure is independent evidence, never a new transport
            # outcome: the already-received RPC response remains authoritative.
            response = dict(response)
            response["auditError"] = f"{type(error).__name__}: {error}"
        return response


@dataclass(frozen=True)
class CycleShadowSettings:
    controller_binary: Path
    address: str
    request_dir: Path
    queue_capacity: int = 256
    rpc_timeout_ms: int = 15000
    required_contributors: frozenset[str] = frozenset({"worker:0"})
    publication_budget_ms: int | None = None
    retry_backoff_ms: int = 100
    replica_addresses: tuple[str, ...] = ()

    @classmethod
    def from_extra_config(cls, extra: Mapping[str, Any]) -> "CycleShadowSettings | None":
        raw = extra.get("cyclestore_shadow")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise ValueError("cyclestore_shadow must be an object")
        mode = raw.get("mode", "off")
        if mode == "off":
            return None
        if mode != "shadow":
            raise ValueError("cyclestore_shadow.mode must be off or shadow")
        for key in ("controller_binary", "address", "request_dir", "layout"):
            if key not in raw:
                raise ValueError(f"cyclestore_shadow.{key} is required in shadow mode")
        capacity = raw.get("queue_capacity", 256)
        timeout = raw.get("rpc_timeout_ms", 15000)
        budget = raw.get("publication_budget_ms")
        retry_backoff = raw.get("retry_backoff_ms", 100)
        replicas = raw.get("replica_addresses", [])
        if (isinstance(retry_backoff, bool) or not isinstance(retry_backoff, int) or
                retry_backoff <= 0):
            raise ValueError("cyclestore_shadow.retry_backoff_ms must be positive")
        if (not isinstance(replicas, list) or
                any(not isinstance(item, str) or not item for item in replicas)):
            raise ValueError("cyclestore_shadow.replica_addresses must be strings")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("cyclestore_shadow.queue_capacity must be positive")
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ValueError("cyclestore_shadow.rpc_timeout_ms must be positive")
        if budget is not None and (isinstance(budget, bool) or
                                   not isinstance(budget, int) or budget <= 0):
            raise ValueError("cyclestore_shadow.publication_budget_ms must be positive")
        contributors = raw.get("required_contributors", ["worker:0"])
        if (not isinstance(contributors, list) or not contributors or
                any(not isinstance(item, str) or not item for item in contributors)):
            raise ValueError("required_contributors must be nonempty strings")
        return cls(
            controller_binary=Path(raw["controller_binary"]),
            address=str(raw["address"]), request_dir=Path(raw["request_dir"]),
            queue_capacity=capacity, rpc_timeout_ms=timeout,
            required_contributors=frozenset(contributors),
            publication_budget_ms=budget, retry_backoff_ms=retry_backoff,
            replica_addresses=tuple(replicas),
        )


@dataclass
class _Operation:
    operation: dict[str, Any]
    attempts: set[str] = field(default_factory=set)
    lookup_started: bool = False
    admission_started_monotonic: float = 0.0
    lookup_done: bool = False
    lookup_response: dict[str, Any] | None = None
    token: dict[str, Any] | None = None
    payload: dict[str, Any] | None = None
    prefill_completed_at_ms: int | None = None
    physical_stats: dict[str, int] | None = None
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    evidence_ready: bool = False
    put_completed_tokens: int | None = None
    committed_complete_pages: int | None = None
    put_failed_tokens: int = 0
    commit_started: bool = False
    commit_done: bool = False
    commit_attempts: int = 0
    retry_due_monotonic: float | None = None
    pending_state: str = "none"
    commit_response: dict[str, Any] | None = None
    publication: dict[str, Any] | None = None
    reconciles: list[dict[str, Any]] = field(default_factory=list)
    late_applied: bool = False

    @property
    def dedupe_key(self) -> tuple[str, str, bytes, str]:
        operation = self.operation
        return (operation["scope_id"], operation["cache_domain_id"],
                operation["family_root_hash"], operation["operation_id"])


def _integer(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _authoritative_receipt(response: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Accept only a replicated, shadow response with one definite receipt."""
    if response.get("shadowOnly") is not True or response.get("noReplication") is not False:
        return None
    if response.get("transportError") not in (None, "", "RESULT_UNSPECIFIED"):
        return None
    receipt = response.get("receipt")
    if not isinstance(receipt, dict):
        return None
    outcome = receipt.get("outcome")
    if outcome not in POSITIVE_OUTCOMES and outcome not in NEGATIVE_OUTCOMES:
        return None
    if outcome in POSITIVE_OUTCOMES and receipt.get("logicalCommitApplied") is not True:
        return None
    if outcome in NEGATIVE_OUTCOMES and receipt.get("logicalCommitApplied") is not False:
        return None
    return receipt


def _allowlisted_final(response: Mapping[str, Any], operation: Mapping[str, Any],
                       prefill_completed_at_ms: int | None):
    def invalid(reason):
        return None, reason

    receipt = _authoritative_receipt(response)
    if receipt is None:
        return invalid("invalid_commit_envelope")
    outcome = receipt["outcome"]
    if outcome in POSITIVE_OUTCOMES:
        accepted = _integer(receipt.get("acceptedAtMs"))
        if accepted is None:
            return invalid("invalid_commit_envelope")
        if (prefill_completed_at_ms is not None and
                accepted < prefill_completed_at_ms):
            # The RPC completed: contradictory evidence is a terminal invalid
            # envelope, not a transport unknown to hide behind another Commit.
            return invalid("invalid_commit_envelope")
        if (_integer(receipt.get("applyIndex")) is None or
                receipt.get("lockedTtl") not in ("TTL_5M", "TTL_1H")):
            return invalid("invalid_commit_envelope")
    if not isinstance(receipt.get("receiptDigest"), str) or not receipt["receiptDigest"]:
        return invalid("invalid_commit_envelope")
    if (outcome == "OPERATION_ID_CONFLICT" and receipt.get("pathDigest") in (
            None, "", "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")):
        return receipt, None
    if receipt.get("pathDigest") != operation["lookup_request"]["path"]["canonicalPathDigest"]:
        return invalid("commit_path_identity_conflict")
    return receipt, None


def validate_publication(envelope: Mapping[str, Any],
                         baseline: Mapping[str, Any] | None = None) -> None:
    """Fail closed on mixed pages/tokens/time or negative arithmetic."""
    required_identity = ("schema_version", "operation_id", "attempt_id")
    if baseline is not None:
        required_identity += ("scope_id", "cache_domain_id", "family_root_hash")
    for key in required_identity:
        if envelope.get(key) is None:
            raise ValueError(f"shadow publication missing {key}")
        if baseline is not None and envelope.get(key) != baseline.get(key):
            raise ValueError(f"shadow publication changed immutable {key}")
    physical = envelope.get("physical")
    if not isinstance(physical, dict):
        raise ValueError("shadow publication lacks physical arithmetic")
    for key in ("prompt_tokens", "cached_tokens", "computed_tokens"):
        value = physical.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid physical.{key}")
    if physical["cached_tokens"] > physical["prompt_tokens"]:
        raise ValueError("physical cached tokens exceed prompt tokens")
    if physical["cached_tokens"] + physical["computed_tokens"] != physical["prompt_tokens"]:
        raise ValueError("physical P != C + computed_tokens")
    shadow = envelope.get("shadow_usage")
    if not isinstance(shadow, dict):
        raise ValueError("shadow publication lacks logical arithmetic")
    cached = _integer(shadow.get("cached_tokens"))
    uncached = _integer(shadow.get("uncached_tokens"))
    if (cached is None) != (uncached is None):
        raise ValueError("logical cached/uncached must be jointly known or null")
    if cached is not None:
        if cached < 0 or uncached < 0 or cached > physical["prompt_tokens"]:
            raise ValueError("invalid logical cache token arithmetic")
        if cached > physical["cached_tokens"]:
            raise ValueError("logical cached exceeds physical cached")
        if cached + uncached != physical["prompt_tokens"]:
            raise ValueError("logical P != C' + U'")
    for key in ("cache_write_tokens", "effective_ttl_ms"):
        value = _integer(shadow.get(key))
        if value is not None and value < 0:
            raise ValueError(f"negative shadow_usage.{key}")
    if baseline is not None and envelope.get("physical") != baseline.get("physical"):
        raise ValueError("physical evidence changed within one operation")
    if envelope.get("commit_projection") is not None:
        commit = envelope["commit_projection"]
        accepted = _integer(commit.get("accepted_at_ms"))
        prefill = _integer(envelope.get("prefill_completed_at_ms"))
        negative_final = (commit.get("outcome") in NEGATIVE_OUTCOMES and
                          commit.get("logical_commit_applied") is False)
        if (commit.get("envelope_valid") is True and accepted is not None and
                prefill is not None and accepted < prefill and not negative_final):
            raise ValueError("replicated accepted_at precedes engine prefill completion")


class CycleShadowCoordinator:
    """Single-writer executor plus immutable first-publication records."""

    def __init__(self, settings: CycleShadowSettings, layout: Mapping[str, Any],
                 *, client: Any | None = None,
                 wall_clock_ms: Callable[[], int] | None = None) -> None:
        self.settings = settings
        self.layout = copy.deepcopy(dict(layout))
        self.client = client or SubprocessCycleStoreClient(settings)
        self._wall_clock_ms = wall_clock_ms or (lambda: time.time_ns() // 1_000_000)
        self._operations: dict[tuple[str, str, bytes, str], _Operation] = {}
        self._attempts: dict[str, tuple[str, str, bytes, str]] = {}
        self._orphan_publications: dict[str, dict[str, Any]] = {}
        self._finished: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._finished_attempts: set[str] = set()
        self._journal_conflicts: set[str] = set()
        self._replayed_attempts: set[str] = set()
        self._finished_durable_failures: set[str] = set()
        self._journal_errors: set[str] = set()
        self._finished_cache_capacity = max(16, settings.queue_capacity * 2)
        self._publication_dir = settings.request_dir / "publications"
        self._publication_dir.mkdir(parents=True, exist_ok=True)
        self._queue: queue.Queue[tuple[str, Any] | None] = queue.Queue(
            maxsize=settings.queue_capacity)
        self._condition = threading.Condition()
        self._closed = False
        self._restore_pending_operations()
        self._worker = threading.Thread(target=self._run, name="cyclestore-shadow",
                                        daemon=True)
        self._publication_worker = threading.Thread(
            target=self._publication_deadline_loop,
            name="cyclestore-publication-deadline", daemon=True)
        self._worker.start()
        self._publication_worker.start()

    @property
    def layout_config(self) -> Mapping[str, Any]:
        return self.layout

    def build_operation(self, request: Any, token_len: int,
                        alignment_tokens: int) -> dict[str, Any]:
        return build_operation(request, token_len=token_len,
                               alignment_tokens=alignment_tokens, layout=self.layout)

    def begin_or_replay(self, attempt_id: str,
                        operation: dict[str, Any]) -> bool:
        """Return ready once the original token or degraded admission is fixed."""
        with self._condition:
            self._reject_closed()
            existing_key = self._attempts.get(attempt_id)
            candidate = _Operation(operation=copy.deepcopy(operation),
                                   attempts={attempt_id})
            key = candidate.dedupe_key
            if existing_key is not None and existing_key != key:
                raise ValueError("one attempt cannot change CycleStore family/operation")
            finished = self._finished_record_locked(attempt_id)
            if finished is not None:
                journal_identity = _journal_identity(
                    operation,
                    finished["operation_identity"].get("prefill_completed_at_ms"))
                if finished["operation_identity"] != journal_identity:
                    self._journal_conflicts.add(attempt_id)
                    envelope = self._orphan_envelope(
                        attempt_id, "journal_operation_identity_conflict")
                    envelope.update({
                        "operation_id": operation["operation_id"],
                        "scope_id": operation["scope_id"],
                        "cache_domain_id": operation["cache_domain_id"],
                        "family_root_hash": _b64(operation["family_root_hash"]),
                        "lookup_projection": {
                            "canonical_path_digest": operation["lookup_request"]["path"]["canonicalPathDigest"],
                            "complete_page_evidence_digest": operation["lookup_request"]["path"]["completePageEvidenceDigest"],
                        },
                    })
                    self._orphan_publications[attempt_id] = envelope
                    return True  # Do not let old evidence or new RPC escape.
                self._replayed_attempts.add(attempt_id)
                return True
            op = self._operations.get(key)
            if op is None:
                op = candidate
                op.admission_started_monotonic = time.monotonic()
                self._operations[key] = op
            else:
                if op.operation["lookup_request"] != operation["lookup_request"]:
                    raise ValueError("same family/operation cannot change candidate path")
                op.attempts.add(attempt_id)
            self._attempts[attempt_id] = key
            if not op.lookup_started:
                op.lookup_started = True
                self._enqueue_locked("lookup", op)
            budget = self.settings.publication_budget_ms
            if (budget is not None and op.publication is None and
                    (time.monotonic() - op.admission_started_monotonic) * 1000 >= budget):
                self._publish_locked(op, "degraded", "publication_budget_exceeded")
            return self._admission_ready_locked(op)

    def degrade_attempt(self, attempt_id: str, reason: str,
                        operation: dict[str, Any] | None = None) -> None:
        with self._condition:
            key = self._attempts.get(attempt_id)
            op = self._operations.get(key)
            if op is None and operation is not None:
                candidate = _Operation(operation=copy.deepcopy(operation),
                                       attempts={attempt_id})
                key = candidate.dedupe_key
                op = self._operations.setdefault(key, candidate)
                self._attempts[attempt_id] = key
            if op is not None:
                self._publish_locked(op, "degraded", reason)
            elif attempt_id not in self._orphan_publications:
                self._orphan_publications[attempt_id] = self._orphan_envelope(
                    attempt_id, reason)

    @staticmethod
    def _admission_ready_locked(op: _Operation) -> bool:
        if op.token is not None or op.publication is not None:
            return True
        response = op.lookup_response or {}
        return bool(op.lookup_done and response.get("result") != "OK")

    def on_prefill_executed(self, attempt_id: str, stats: Any,
                            prefill_completed_at_ms: int | None = None) -> None:
        prompt = _integer(getattr(stats, "num_prompt_tokens", None))
        cached = _integer(getattr(stats, "num_cached_tokens", None))
        computed = _integer(getattr(stats, "num_computed_tokens", None))
        if (prompt is None or cached is None or computed is None or
                min(prompt, cached, computed) < 0 or cached + computed != prompt):
            raise ValueError("invalid core PrefillStats P/C/computed evidence")
        with self._condition:
            op = self._operation_for_attempt_locked(attempt_id)
            now = self._wall_clock_ms() if prefill_completed_at_ms is None else prefill_completed_at_ms
            if isinstance(now, bool) or not isinstance(now, int) or now < 0:
                raise ValueError("prefill_completed_at_ms must be nonnegative integer time")
            if op.prefill_completed_at_ms is not None:
                if op.physical_stats == {"prompt_tokens": prompt, "cached_tokens": cached,
                                         "computed_tokens": computed}:
                    # The first engine timestamp is authoritative for retry;
                    # a repeated hook must not sample a new local wall time.
                    return
                raise ValueError("one operation cannot rewrite original prefill evidence")
            op.prefill_completed_at_ms = now
            op.physical_stats = {"prompt_tokens": prompt, "cached_tokens": cached,
                                 "computed_tokens": computed}
            self._maybe_commit_locked(op)
            self._condition.notify_all()

    def mark_evidence_ready(self, attempt_id: str, contributor: str,
                            complete_pages: int,
                            physical_evidence_digest: bytes,
                            put_completed_tokens: int | None = None,
                            committed_complete_pages: int | None = None,
                            put_failed_tokens: int = 0) -> None:
        with self._condition:
            op = self._operation_for_attempt_locked(attempt_id)
            for name, value in (("put_completed_tokens", put_completed_tokens),
                                ("committed_complete_pages", committed_complete_pages)):
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"missing/invalid physical {name}")
            if (put_completed_tokens % op.operation["page_tokens"] or
                    committed_complete_pages !=
                    put_completed_tokens // op.operation["page_tokens"] or
                    committed_complete_pages > complete_pages):
                raise ValueError("physical completion is not complete-page aligned")
            if op.physical_stats is not None and put_completed_tokens > op.physical_stats["computed_tokens"]:
                raise ValueError("physical PUT completion exceeds actual computed tokens")
            if isinstance(put_failed_tokens, bool) or not isinstance(put_failed_tokens, int) or put_failed_tokens < 0:
                raise ValueError("invalid physical failed PUT count")
            evidence = {
                "complete_pages": complete_pages,
                "physical_evidence_digest": _b64(physical_evidence_digest),
                "put_completed_tokens": put_completed_tokens,
                "committed_complete_pages": committed_complete_pages,
                "put_failed_tokens": put_failed_tokens,
            }
            if contributor in op.evidence:
                if op.evidence[contributor] == evidence:
                    return
                raise ValueError("conflicting duplicate Cycle evidence contributor")
            if op.commit_started:
                raise ValueError("Cycle evidence is frozen once Commit starts")
            if complete_pages != op.operation["complete_pages"]:
                raise ValueError("Cycle evidence does not cover every candidate page")
            if physical_evidence_digest != op.operation["complete_page_evidence_digest"]:
                raise ValueError("Cycle evidence digest changed candidate path")
            if any(existing["put_completed_tokens"] != put_completed_tokens or
                   existing["committed_complete_pages"] != committed_complete_pages
                   for existing in op.evidence.values()):
                raise ValueError("rank/PP evidence disagrees on physical completion")
            op.evidence[contributor] = evidence
            op.put_completed_tokens = put_completed_tokens
            op.committed_complete_pages = committed_complete_pages
            op.put_failed_tokens = max(op.put_failed_tokens, put_failed_tokens)
            op.evidence_ready = self.settings.required_contributors.issubset(op.evidence)
            self._maybe_commit_locked(op)
            self._condition.notify_all()

    def _maybe_commit_locked(self, op: _Operation) -> None:
        if (op.commit_started or op.publication is not None or
                not op.evidence_ready or op.token is None):
            return
        if op.prefill_completed_at_ms is None or op.physical_stats is None:
            return
        if op.put_failed_tokens:
            self._publish_locked(op, "degraded", "physical_persistence_failure")
            return
        if (op.put_completed_tokens is None or
                op.put_completed_tokens > op.physical_stats["computed_tokens"]):
            self._publish_locked(op, "degraded", "physical_evidence_conflict")
            return
        payload = op.payload or {}
        issued = _integer(payload.get("issuedAtMs"))
        prefill_deadline = _integer(payload.get("prefillNotAfterMs"))
        if issued is None or issued > op.prefill_completed_at_ms:
            self._publish_locked(op, "degraded", "clock_unavailable")
            return
        if prefill_deadline is not None and op.prefill_completed_at_ms > prefill_deadline:
            self._publish_locked(op, "degraded", "expired_prefill_window")
            return
        op.commit_started = True
        self._enqueue_locked("commit", op)

    def _pending_path_for_operation(self, operation: Mapping[str, Any]) -> Path:
        identity = _journal_identity(operation, None, include_prefill=False)
        suffix = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        return self.settings.request_dir / "pending" / f"{suffix}.json"

    @staticmethod
    def _operation_for_json(operation: Mapping[str, Any]) -> dict[str, Any]:
        value = copy.deepcopy(dict(operation))
        for key in ("family_root_hash", "canonical_path_digest",
                    "complete_page_evidence_digest"):
            value[key] = _b64(value[key])
        return value

    @staticmethod
    def _operation_from_json(value: Mapping[str, Any]) -> dict[str, Any]:
        operation = copy.deepcopy(dict(value))
        for key in ("family_root_hash", "canonical_path_digest",
                    "complete_page_evidence_digest"):
            operation[key] = base64.b64decode(operation[key])
        return operation

    def _persist_pending(self, op: _Operation, state: str) -> None:
        if not op.commit_started:
            return
        op.pending_state = state
        payload = {
            "schema_version": 1, "pending_state": state,
            "operation": self._operation_for_json(op.operation),
            "operation_identity": _journal_identity(
                op.operation, op.prefill_completed_at_ms),
            "attempts": sorted(op.attempts), "lookup_response": op.lookup_response,
            "token": op.token, "payload": op.payload, "evidence": op.evidence,
            "physical_stats": op.physical_stats,
            "put_completed_tokens": op.put_completed_tokens,
            "committed_complete_pages": op.committed_complete_pages,
            "put_failed_tokens": op.put_failed_tokens,
            "commit_attempts": op.commit_attempts,
        }
        try:
            path = self._pending_path_for_operation(op.operation)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            os.replace(temporary, path)
        except OSError as error:
            # Active restart recovery may be unavailable, but never erase a
            # valid already-received response or turn it into transport failure.
            op.lookup_response = {**(op.lookup_response or {}),
                                  "recoveryAuditError": str(error)}

    def _restore_pending_operations(self) -> None:
        pending_dir = self.settings.request_dir / "pending"
        if not pending_dir.is_dir():
            return
        for path in sorted(pending_dir.glob("*.json")):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("pending_state") not in (
                        "pending", "retry_scheduled", "transport_unknown_exhausted"):
                    continue
                operation = self._operation_from_json(record["operation"])
                expected = _journal_identity(operation, record["physical_stats"] is not None and
                                             int(record["operation_identity"]["prefill_completed_at_ms"]))
                if record.get("operation_identity") != expected:
                    continue
                response = record["lookup_response"]
                payload = response.get("payload") if isinstance(response, dict) else None
                if (not isinstance(response, dict) or response.get("result") != "OK" or
                        response.get("transportError") not in (None, "", "RESULT_UNSPECIFIED") or
                        response.get("shadowOnly") is not True or
                        response.get("noReplication") is not False or
                        not isinstance(payload, dict) or
                        payload.get("requestedTtl") != operation["lookup_request"]["requestedTtl"] or
                        payload.get("issuedAtMs") != response.get("authoritativeNowMs") or
                        payload.get("canonicalPathDigest") !=
                        operation["lookup_request"]["path"]["canonicalPathDigest"] or
                        payload.get("completePageEvidenceDigest") !=
                        operation["lookup_request"]["path"]["completePageEvidenceDigest"]):
                    continue
                op = _Operation(operation=operation)
                op.attempts = set(record["attempts"])
                op.lookup_started = op.lookup_done = True
                op.lookup_response = response
                op.token = record["token"]
                op.payload = record["payload"]
                op.evidence = record["evidence"]
                op.evidence_ready = self.settings.required_contributors.issubset(op.evidence)
                op.physical_stats = record["physical_stats"]
                op.prefill_completed_at_ms = record["operation_identity"]["prefill_completed_at_ms"]
                op.put_completed_tokens = record["put_completed_tokens"]
                op.committed_complete_pages = record["committed_complete_pages"]
                op.put_failed_tokens = record["put_failed_tokens"]
                op.commit_started = op.commit_done = True
                attempts = int(record["commit_attempts"])
                if attempts < 1 or attempts > MAX_COMMIT_ATTEMPTS:
                    continue
                op.commit_attempts = attempts
                op.retry_due_monotonic = (
                    time.monotonic() if attempts < MAX_COMMIT_ATTEMPTS else None)
                op.pending_state = ("retry_scheduled" if op.retry_due_monotonic is not None
                                    else "transport_unknown_exhausted")
                key = op.dedupe_key
                if key in self._operations:
                    continue
                self._operations[key] = op
                for attempt_id in op.attempts:
                    self._attempts[attempt_id] = key
                    finished = self._finished_record_locked(attempt_id)
                    if finished is not None:
                        if finished.get("operation_identity") != expected:
                            self._journal_errors.add(attempt_id)
                            continue
                        op.publication = copy.deepcopy(finished["publication"])
                        op.reconciles = copy.deepcopy(finished["reconcile"]["reconciles"])
                        op.late_applied = finished["reconcile"]["late_applied"]
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def _publication_path(self, attempt_id: str) -> Path:
        # Request ids never become paths; a stable digest avoids traversal and
        # preserves the operation/attempt identity inside the JSON envelope.
        return self._publication_dir / (
            hashlib.sha256(attempt_id.encode("utf-8")).hexdigest() + ".json")

    def _cache_finished_locked(self, attempt_id: str,
                               record: dict[str, Any]) -> None:
        self._finished.pop(attempt_id, None)
        self._finished[attempt_id] = copy.deepcopy(record)
        while len(self._finished) > self._finished_cache_capacity:
            for oldest in self._finished:
                if oldest not in self._finished_durable_failures:
                    self._finished.pop(oldest)
                    break
            else:
                break  # Never evict the only immutable copy after an I/O failure.

    def _finished_record_locked(self, attempt_id: str) -> dict[str, Any] | None:
        cached = self._finished.get(attempt_id)
        if cached is not None:
            self._finished.move_to_end(attempt_id)
            return copy.deepcopy(cached)
        path = self._publication_path(attempt_id)
        try:
            if not path.is_file():
                return None
            record = json.loads(path.read_text(encoding="utf-8"))
            publication = record["publication"]
            if (record.get("schema_version") != 1 or
                    record.get("attempt_id") != attempt_id or
                    not isinstance(record.get("reconcile"), dict)):
                raise ValueError("durable shadow publication identity mismatch")
            identity = record["operation_identity"]
            request = record["lookup_request"]
            encoded_request = json.dumps(request, sort_keys=True).encode("utf-8")
            if (identity.get("lookup_request_digest") !=
                    hashlib.sha256(encoded_request).hexdigest()):
                raise ValueError("journal operation request digest mismatch")
            if (publication.get("operation_id") != identity.get("operation_id") or
                    publication.get("scope_id") != identity.get("scope_id") or
                    publication.get("cache_domain_id") != identity.get("cache_domain_id") or
                    publication.get("family_root_hash") != identity.get("family_root_hash") or
                    publication.get("prefill_completed_at_ms") !=
                    identity.get("prefill_completed_at_ms")):
                raise ValueError("journal publication identity mismatch")
            projection = publication.get("lookup_projection")
            if (projection is not None and
                    (projection.get("canonical_path_digest") !=
                     identity.get("canonical_path_digest") or
                     projection.get("complete_page_evidence_digest") !=
                     identity.get("complete_page_evidence_digest"))):
                raise ValueError("journal candidate evidence identity mismatch")
            physical = publication.get("physical")
            if isinstance(physical, dict) and all(
                    physical.get(key) is not None for key in
                    ("prompt_tokens", "cached_tokens", "computed_tokens")):
                validate_publication(publication, publication)
            self._cache_finished_locked(attempt_id, record)
            return copy.deepcopy(record)
        except (OSError, ValueError, KeyError, TypeError):
            # A damaged audit sidecar must not throw into inference or rewrite a
            # valid Commit as transport failure. The owning op is not reclaimed.
            self._journal_errors.add(attempt_id)
            return None

    def _write_finished_record_locked(
        self, attempt_id: str, publication: dict[str, Any],
        reconcile: dict[str, Any], operation_identity: dict[str, Any] | None = None,
        lookup_request: dict[str, Any] | None = None,
    ) -> None:
        if operation_identity is None or lookup_request is None:
            existing = self._finished_record_locked(attempt_id)
            if existing is None:
                raise ValueError("finished publication lacks immutable operation identity")
            operation_identity = existing["operation_identity"]
            lookup_request = existing["lookup_request"]
        record = {"schema_version": 1, "attempt_id": attempt_id,
                  "operation_identity": copy.deepcopy(operation_identity),
                  "lookup_request": copy.deepcopy(lookup_request),
                  "publication": copy.deepcopy(publication),
                  "reconcile": copy.deepcopy(reconcile)}
        path = self._publication_path(attempt_id)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        self._cache_finished_locked(attempt_id, record)
        try:
            temporary.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
            os.replace(temporary, path)
            self._finished_durable_failures.discard(attempt_id)
        except OSError:
            # Publication remains frozen in memory even when its audit journal
            # is unavailable; never surface an I/O error into physical inference.
            self._finished_durable_failures.add(attempt_id)
            self._cache_finished_locked(attempt_id, record)

    def _finish_attempt_locked(
        self, attempt_id: str, publication: dict[str, Any],
        reconcile: dict[str, Any] | None = None,
        operation: dict[str, Any] | None = None,
    ) -> None:
        if operation is not None:
            identity = _journal_identity(operation, publication["prefill_completed_at_ms"])
            lookup_request = operation["lookup_request"]
        else:
            projection = publication.get("lookup_projection") or {}
            lookup_request = {
                "adapterOnly": True,
                "operationId": publication["operation_id"],
                "attemptId": attempt_id,
            }
            identity = {
                "operation_id": publication["operation_id"],
                "scope_id": publication.get("scope_id"),
                "cache_domain_id": publication.get("cache_domain_id"),
                "family_root_hash": publication.get("family_root_hash"),
                "lookup_request_digest": hashlib.sha256(
                    json.dumps(lookup_request, sort_keys=True).encode("utf-8")).hexdigest(),
                "canonical_path_digest": projection.get("canonical_path_digest"),
                "complete_page_evidence_digest": projection.get("complete_page_evidence_digest"),
                "prefill_completed_at_ms": publication.get("prefill_completed_at_ms"),
            }
        existing = self._finished_record_locked(attempt_id)
        if existing is not None and existing["operation_identity"] != identity:
            self._journal_errors.add(attempt_id)
            return
        if existing is not None and existing["publication"] != publication:
            self._journal_errors.add(attempt_id)
            return
        reconcile = (existing["reconcile"] if existing is not None else
                     copy.deepcopy(reconcile) if reconcile is not None else
                     {"late_applied": False, "reconciles": []})
        if attempt_id in self._journal_errors:
            self._finished_durable_failures.add(attempt_id)
            self._cache_finished_locked(attempt_id, {
                "schema_version": 1, "attempt_id": attempt_id,
                "operation_identity": identity, "lookup_request": lookup_request,
                "publication": publication, "reconcile": reconcile,
            })
        else:
            self._write_finished_record_locked(
                attempt_id, publication, reconcile, identity, lookup_request)
        self._finished_attempts.add(attempt_id)
        self._orphan_publications.pop(attempt_id, None)

    def _reclaim_quiescent_locked(self) -> None:
        # Large token/path/evidence records have a bounded process lifetime;
        # only compact, bounded-memory + durable publication records remain.
        for key, op in list(self._operations.items()):
            if not op.attempts.issubset(self._finished_attempts):
                continue
            if op.attempts.intersection(self._journal_errors):
                continue
            if (not op.lookup_done or
                    (op.commit_started and
                     (not op.commit_done or op.retry_due_monotonic is not None))):
                continue
            for attempt_id in op.attempts:
                self._attempts.pop(attempt_id, None)
                self._finished_attempts.discard(attempt_id)
            del self._operations[key]

    def consumer_reference(self, attempt_id: str) -> dict[str, Any]:
        """Consumer output is explicitly not an independent publication."""
        with self._condition:
            op = self._operations.get(self._attempts.get(attempt_id))
            return {
                "schema_version": 1, "operation_id": (
                    op.operation["operation_id"] if op is not None else None),
                "attempt_id": attempt_id,
                "role": "kv_consumer", "publication_emitted": False,
                "publication_authority": "producer",
                "producer_publication_transported": False,
                "shadow_only": True,
            }

    def request_finished(self, attempt_id: str) -> dict[str, Any]:
        """Read/freeze publication only; never substitutes for prefill completion."""
        with self._condition:
            if attempt_id in self._journal_conflicts:
                return copy.deepcopy(self._orphan_publications[attempt_id])
            finished = self._finished_record_locked(attempt_id)
            op = self._operations.get(self._attempts.get(attempt_id))
            if op is not None and finished is not None:
                expected_identity = _journal_identity(
                    op.operation, op.prefill_completed_at_ms)
                if finished["operation_identity"] != expected_identity:
                    self._journal_conflicts.add(attempt_id)
                    return copy.deepcopy(self._orphan_publications.setdefault(
                        attempt_id, self._orphan_envelope(
                            attempt_id, "journal_prefill_identity_conflict")))
            if finished is not None:
                return copy.deepcopy(finished["publication"])
            if op is None:
                publication = self._orphan_publications.setdefault(
                    attempt_id, self._orphan_envelope(attempt_id, "operation_not_admitted"))
            else:
                if op.publication is None:
                    response = op.commit_response or {}
                    receipt, invalid_reason = _allowlisted_final(
                        response, op.operation, op.prefill_completed_at_ms)
                    if receipt and receipt.get("outcome") in POSITIVE_OUTCOMES:
                        self._publish_locked(op, "shadow_success", "replicated_receipt")
                    elif response.get("receipt") is not None:
                        reason = (str(receipt.get("outcome")) if receipt is not None
                                  else invalid_reason)
                        self._publish_locked(op, "degraded", reason)
                    else:
                        terminal = (op.commit_response is not None and op.commit_done and
                                    op.retry_due_monotonic is None)
                        transport_error = response.get("transportError")
                        if terminal and response.get("evidenceFallbackRequired") is True:
                            reason = str(transport_error or "evidence_fallback_required")
                        elif terminal and transport_error not in (
                                None, "", "RESULT_UNSPECIFIED"):
                            reason = str(transport_error)
                        elif terminal:
                            reason = invalid_reason
                        else:
                            reason = ("commit_in_flight" if op.commit_started else
                                      "lookup_in_flight" if not op.lookup_done else
                                      "commit_pending_or_unavailable")
                        self._publish_locked(op, "degraded", reason)
                publication = op.publication
            self._finish_attempt_locked(
                attempt_id, publication,
                {"late_applied": op.late_applied,
                 "reconciles": copy.deepcopy(op.reconciles)} if op is not None else None,
                op.operation if op is not None else None)
            self._reclaim_quiescent_locked()
            return copy.deepcopy(publication)

    def reconcile_snapshot(self, attempt_id: str) -> dict[str, Any] | None:
        with self._condition:
            finished = self._finished_record_locked(attempt_id)
            if finished is not None:
                return copy.deepcopy(finished["reconcile"])
            op = self._operations.get(self._attempts.get(attempt_id))
            if op is None:
                return None
            return {"late_applied": op.late_applied,
                    "reconciles": copy.deepcopy(op.reconciles)}

    def wait_for_idle(self, timeout: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._condition:
            while time.monotonic() < deadline:
                if all((op.lookup_done or op.publication is not None) and
                       (not op.commit_started or
                        (op.commit_done and op.retry_due_monotonic is None))
                       for op in self._operations.values()):
                    return True
                self._condition.wait(deadline - time.monotonic())
        return False

    def _publication_deadline_loop(self) -> None:
        budget_ms = self.settings.publication_budget_ms
        if budget_ms is None:
            return
        with self._condition:
            while not self._closed:
                now = time.monotonic()
                deadlines = []
                for op in self._operations.values():
                    if op.publication is not None:
                        continue
                    deadline = op.admission_started_monotonic + budget_ms / 1000
                    if deadline <= now:
                        self._publish_locked(op, "degraded", "publication_budget_exceeded")
                    else:
                        deadlines.append(deadline)
                self._condition.notify_all()
                next_deadline = min(deadlines, default=now + 0.05)
                self._condition.wait(timeout=max(0.001, min(0.05, next_deadline - now)))

    def _operation_for_attempt_locked(self, attempt_id: str) -> _Operation:
        key = self._attempts.get(attempt_id)
        op = self._operations.get(key)
        if op is None:
            raise ValueError("CycleStore Lookup admission is required before prefill evidence")
        return op

    def _enqueue_locked(self, kind: str, op: _Operation) -> None:
        try:
            self._queue.put_nowait((kind, op.dedupe_key))
        except queue.Full:
            op.lookup_done = True
            op.commit_done = op.commit_started
            self._publish_locked(op, "degraded", "queue_full")

    def _schedule_retry_locked(self, op: _Operation) -> None:
        if self._closed or op.commit_attempts >= MAX_COMMIT_ATTEMPTS:
            op.retry_due_monotonic = None
            self._persist_pending(op, "closed" if self._closed
                                  else "transport_unknown_exhausted")
            return
        delay = self.settings.retry_backoff_ms * (2 ** max(0, op.commit_attempts - 1)) / 1000
        op.retry_due_monotonic = time.monotonic() + delay
        self._persist_pending(op, "retry_scheduled")
        self._condition.notify_all()

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.025)
            except queue.Empty:
                with self._condition:
                    if self._closed:
                        continue
                    now = time.monotonic()
                    for key, op in list(self._operations.items()):
                        if (op.retry_due_monotonic is not None and
                                op.retry_due_monotonic <= now):
                            try:
                                self._queue.put_nowait(("commit_retry", key))
                                op.retry_due_monotonic = None
                            except queue.Full:
                                op.retry_due_monotonic = now + 0.01
                continue
            try:
                if item is None:
                    return
                kind, key = item
                with self._condition:
                    op = self._operations[key]
                    if self._closed:
                        continue
                    request = (op.operation["lookup_request"] if kind == "lookup" else {
                        "token": op.token, "path": op.operation["lookup_request"]["path"],
                        "prefillCompletedAtMs": str(op.prefill_completed_at_ms),
                    })
                    if kind != "lookup":
                        op.commit_attempts += 1
                        op.commit_done = False
                        self._persist_pending(op, "retry_scheduled")
                response = self.client.call(
                    "lookup" if kind == "lookup" else "commit", copy.deepcopy(request))
                with self._condition:
                    op = self._operations[key]
                    if kind == "lookup":
                        self._store_lookup_locked(op, response)
                    else:
                        self._store_commit_locked(op, response)
                    self._condition.notify_all()
            except Exception as error:
                with self._condition:
                    if item is not None:
                        kind, key = item
                        op = self._operations.get(key)
                        if op is not None:
                            if kind == "lookup":
                                self._store_lookup_locked(op, {"result": "UNAVAILABLE",
                                                               "clientError": str(error)})
                            else:
                                self._store_commit_locked(op, {"transportError": "UNAVAILABLE",
                                                               "clientError": str(error)})
                            self._condition.notify_all()
            finally:
                self._queue.task_done()

    def _store_lookup_locked(self, op: _Operation,
                             response: dict[str, Any]) -> None:
        op.lookup_done = True
        op.lookup_response = copy.deepcopy(response)
        if response.get("result") != "OK":
            reason = str(response.get("result") or "UNAVAILABLE")
            self._publish_locked(op, "degraded", reason)
            self._reclaim_quiescent_locked()
            return
        if response.get("transportError") not in (None, "", "RESULT_UNSPECIFIED"):
            self._publish_locked(op, "degraded", "invalid_lookup_envelope")
            self._reclaim_quiescent_locked()
            return
        if response.get("shadowOnly") is not True or response.get("noReplication") is not False:
            self._publish_locked(op, "degraded", "invalid_replication_evidence")
            self._reclaim_quiescent_locked()
            return
        token = response.get("token")
        payload = response.get("payload")
        issued = _integer((payload or {}).get("issuedAtMs"))
        authoritative = _integer(response.get("authoritativeNowMs"))
        if (not isinstance(token, dict) or not isinstance(payload, dict) or
                payload.get("requestedTtl") != op.operation["lookup_request"]["requestedTtl"] or
                payload.get("canonicalPathDigest") !=
                op.operation["lookup_request"]["path"]["canonicalPathDigest"] or
                payload.get("completePageEvidenceDigest") !=
                op.operation["lookup_request"]["path"]["completePageEvidenceDigest"] or
                issued is None or authoritative != issued):
            self._publish_locked(op, "degraded", "invalid_lookup_snapshot")
            self._reclaim_quiescent_locked()
            return
        op.token = copy.deepcopy(token)
        op.payload = copy.deepcopy(payload)
        self._maybe_commit_locked(op)
        self._reclaim_quiescent_locked()

    def _store_commit_locked(self, op: _Operation,
                             response: dict[str, Any]) -> None:
        op.commit_done = True
        op.commit_response = copy.deepcopy(response)
        raw_receipt = response.get("receipt")
        receipt = _allowlisted_final(
            response, op.operation, op.prefill_completed_at_ms)[0]
        if op.publication is not None and raw_receipt is not None:
            logical_applied = bool(receipt and receipt.get("logicalCommitApplied"))
            op.late_applied = logical_applied
            op.reconciles.append({
                "logical_commit_applied": logical_applied,
                "accepted_at_ms": _integer(receipt.get("acceptedAtMs")) if receipt else None,
                "apply_index": _integer(receipt.get("applyIndex")) if receipt else None,
                "receipt_digest": receipt.get("receiptDigest") if receipt else None,
                "envelope_valid": receipt is not None,
            })
            reconcile = {"late_applied": op.late_applied,
                         "reconciles": copy.deepcopy(op.reconciles)}
            for attempt_id in op.attempts:
                finished = self._finished_record_locked(attempt_id)
                if finished is not None:
                    self._write_finished_record_locked(
                        attempt_id, finished["publication"], reconcile)
        elif raw_receipt is not None and receipt is None:
            self._publish_locked(op, "degraded", "invalid_commit_envelope")
        elif receipt and receipt.get("outcome") in POSITIVE_OUTCOMES:
            self._publish_locked(op, "shadow_success", "replicated_receipt")
        elif receipt:
            self._publish_locked(op, "degraded", str(receipt.get("outcome")))
        # Transport-unavailable deliberately remains unpublished/unknown until
        # request_finished or another explicit first-publication point.
        if raw_receipt is None and response.get("transportError") in (
                "UNAVAILABLE", "CLOCK_UNAVAILABLE"):
            self._schedule_retry_locked(op)
        else:
            op.retry_due_monotonic = None
            self._persist_pending(op, "final_receipt" if receipt is not None
                                  else "invalid_commit_envelope")
        self._reclaim_quiescent_locked()

    def _orphan_envelope(self, attempt_id: str, reason: str) -> dict[str, Any]:
        return {
            "schema_version": 1, "operation_id": None, "attempt_id": attempt_id,
            "result": "degraded", "reason": reason, "cycle_state": "unknown",
            "published_at_ms": self._wall_clock_ms(),
            "publication_source": "adapter",
            "physical": None, "shadow_usage": {
                "cached_tokens": None, "cache_write_tokens": None,
                "uncached_tokens": None, "effective_ttl_ms": None,
                "bucket_5m": None, "bucket_1h": None,
            },
            "lookup_projection": None, "commit_projection": None,
            "prefill_completed_at_ms": None,
            "shadow_only": True, "no_replication": None,
        }

    def _publish_locked(self, op: _Operation, result: str, reason: str) -> None:
        if op.publication is not None:
            return  # First publication is one-way frozen, including late success.
        operation = op.operation
        payload = op.payload or {}
        response = op.commit_response or {}
        receipt = response.get("receipt") or {}
        authoritative_receipt = (
            _allowlisted_final(response, operation, op.prefill_completed_at_ms)[0]
            if response else None)
        physical = copy.deepcopy(op.physical_stats) if op.physical_stats is not None else {
            "prompt_tokens": None, "cached_tokens": None, "computed_tokens": None,
        }
        physical.update({
            "write_tokens": op.put_completed_tokens,
            "complete_pages": op.operation["complete_pages"],
            "committed_complete_pages": op.committed_complete_pages,
        })
        alive_depth = _integer(payload.get("aliveDepth"))
        cached = (min(physical["prompt_tokens"], (alive_depth + 1) * op.operation["page_tokens"])
                  if alive_depth is not None and alive_depth >= -1 and
                  physical["prompt_tokens"] is not None else None)
        new_nodes = _integer(receipt.get("newNodeCount"))
        accepted = _integer(receipt.get("acceptedAtMs"))
        lease_expire = _integer(receipt.get("leaseExpireAtMs"))
        locked_ttl = receipt.get("lockedTtl")
        success = result == "shadow_success"
        cache_write = (new_nodes * op.operation["page_tokens"]
                       if success and new_nodes is not None else None)
        envelope = {
            "schema_version": 1,
            "operation_id": operation["operation_id"],
            "attempt_id": operation["attempt_id"],
            "scope_id": operation["scope_id"],
            "cache_domain_id": operation["cache_domain_id"],
            "family_root_hash": _b64(operation["family_root_hash"]),
            "result": result, "reason": reason,
            "cycle_state": ("applied" if success else
                            "deterministic_negative" if authoritative_receipt else "unknown"),
            "published_at_ms": self._wall_clock_ms(),
            "publication_source": "replicated_receipt" if success else "adapter",
            "physical": physical,
            "shadow_usage": {
                "cached_tokens": cached,
                "cache_write_tokens": cache_write,
                "uncached_tokens": (physical["prompt_tokens"] - cached
                                    if cached is not None else None),
                "effective_ttl_ms": (max(0, lease_expire - accepted)
                                     if accepted is not None and lease_expire is not None else None),
                "bucket_5m": locked_ttl == "TTL_5M" if locked_ttl else None,
                "bucket_1h": locked_ttl == "TTL_1H" if locked_ttl else None,
            },
            "lookup_projection": ({
                "read_at_ms": _integer(payload.get("issuedAtMs")),
                "authoritative_now_ms": _integer((op.lookup_response or {}).get("authoritativeNowMs")),
                "read_apply_index": _integer(payload.get("readApplyIndex")),
                "generation": _integer(payload.get("readRootGeneration")),
                "family_incarnation": _integer(payload.get("familyIncarnation")),
                "data_epoch": _integer(payload.get("dataEpoch")),
                "intent": payload.get("intent"),
                "requested_ttl": payload.get("requestedTtl"),
                "alive_depth": alive_depth,
                "prefill_not_after_ms": _integer(payload.get("prefillNotAfterMs")),
                "commit_not_after_ms": _integer(payload.get("commitNotAfterMs")),
                "canonical_path_digest": _b64(operation["canonical_path_digest"]),
                "complete_page_evidence_digest": _b64(operation["complete_page_evidence_digest"]),
            } if op.payload is not None else None),
            "prefill_completed_at_ms": op.prefill_completed_at_ms,
            "commit_projection": ({
                "outcome": receipt.get("outcome"),
                "transport_error": response.get("transportError"),
                "evidence_fallback_required": bool(response.get("evidenceFallbackRequired")),
                "accepted_at_ms": accepted,
                "apply_index": _integer(receipt.get("applyIndex")),
                "root_generation": _integer(receipt.get("rootGeneration")),
                "observed_current_generation": _integer(receipt.get("observedCurrentGeneration")),
                "locked_ttl": locked_ttl,
                "lease_expire_at_ms": lease_expire,
                "new_node_count": new_nodes,
                "logical_commit_applied": bool(
                    authoritative_receipt and receipt.get("logicalCommitApplied")),
                "billing_eligible_for_new_cycle": bool(
                    authoritative_receipt and receipt.get("billingEligibleForNewCycle")),
                "receipt_replayed": bool(response.get("receiptReplayed")),
                "envelope_valid": authoritative_receipt is not None,
                "receipt_digest": receipt.get("receiptDigest"),
            } if op.commit_response is not None else None),
            "shadow_only": True,
            "evidence_mode": "full_evidence",
            "no_replication": (op.commit_response if op.commit_response is not None
                               else op.lookup_response or {}).get("noReplication"),
        }
        if (cached is not None and physical["cached_tokens"] is not None and
                cached > physical["cached_tokens"]):
            # Never hide an impossible logical prefix behind min(C', C).
            if success:
                envelope["result"] = "degraded"
                envelope["reason"] = "logical_cached_exceeds_physical"
            envelope["cycle_state"] = "physical_evidence_conflict"
            for key in ("cached_tokens", "uncached_tokens", "cache_write_tokens"):
                envelope["shadow_usage"][key] = None
        # Before core stats exist, the envelope is explicitly partial and does
        # not pass the arithmetic gate; it is still truthful degraded metadata.
        if all(physical.get(key) is not None
               for key in ("prompt_tokens", "cached_tokens", "computed_tokens")):
            validate_publication(envelope)
        op.publication = copy.deepcopy(envelope)

    def _reject_closed(self) -> None:
        if self._closed:
            raise RuntimeError("CycleStore shadow coordinator is closed")

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            for op in self._operations.values():
                if op.commit_started:
                    self._persist_pending(op, "closed")
            self._condition.notify_all()
        # Do not leave a daemon worker unsignalled when capacity is exhausted.
        # _run skips queued work after _closed; one owned CLI call is bounded by
        # rpc_timeout_ms plus the client's two-second subprocess allowance.
        self._queue.put(None)
        self._worker.join(timeout=self.settings.rpc_timeout_ms / 1000 + 4)
        self._publication_worker.join(timeout=1.0)
        if self._worker.is_alive() or self._publication_worker.is_alive():
            raise RuntimeError("CycleStore shadow executor exceeded RPC shutdown bound")
