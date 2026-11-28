"""Executable S0 reference model for the reviewed CycleStore semantics.

This is deliberately simple and independent of the production cache. Coverage is
computed by scanning leases, not by an LCT, so the same model can later serve as
an oracle for optimized indexes. All times are integer seconds supplied by the
caller; no wall clock, service, or persistent state is involved.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Iterable

ROOT = ("root",)
TTL_5M = 300
TTL_1H = 3600
PREFILL_WINDOW = 60
COMMIT_WINDOW = 120
RETRY_WINDOW = 300


@dataclass(frozen=True)
class Node:
    path: tuple[str, ...]
    parent: tuple[str, ...] | None
    incarnation: int


@dataclass(frozen=True)
class Lease:
    lease_id: int
    tip: tuple[str, ...]
    root_generation: int
    locked_ttl: int
    expire_at: int
    accepted_at: int


@dataclass(frozen=True)
class LookupToken:
    operation_id: str
    path: tuple[str, ...]
    requested_ttl: int
    intent: str
    root_generation: int
    root_expire_at: int
    root_locked_ttl: int
    alive_depth: int
    issued_at: int
    prefill_not_after: int
    commit_not_after: int
    anchor: tuple[str, ...]
    anchor_incarnation: int
    tip_incarnation: int | None
    data_epoch: int
    family_incarnation: int
    read_apply_index: int


@dataclass(frozen=True)
class LookupResult:
    status: str
    alive_depth: int | None = None
    token: LookupToken | None = None


@dataclass(frozen=True)
class Decision:
    outcome: str
    logical_commit_applied: bool = False
    billing_eligible_for_new_cycle: bool = False
    root_generation: int = 0
    accepted_at: int = 0
    apply_index: int = 0


@dataclass(frozen=True)
class JournalEvent:
    kind: str
    payload: dict[str, Any]


@dataclass(frozen=True)
class Publication:
    """The first outward result is immutable; internal commit facts may arrive later."""

    published_result: str
    logical_commit_applied: bool | None
    late_applied_side_effect: bool = False


class CycleStoreOracle:
    """One scope/domain/family. Full input paths are trusted test evidence."""

    def __init__(self) -> None:
        self.data_epoch = 1
        self.family_incarnation = 1
        self.root_generation = 0
        self.highest_generation = 0
        self.root_locked_ttl = 0
        self.root_expire_at_highwater = 0
        self.last_accepted_at = 0
        self.apply_index = 0
        self.prune_barrier = 0
        self.clock_healthy = True
        self.nodes: dict[tuple[str, ...], Node] = {}
        self.leases: dict[int, Lease] = {}
        self.tokens: dict[str, LookupToken] = {}
        self.receipts: dict[str, tuple[LookupToken, Decision]] = {}
        self.next_node_incarnation = 1
        self.next_lease_id = 1
        self.journal: list[JournalEvent] = []
        self._make_node(ROOT)

    # ---------- read-side semantics ----------

    def root_expire_at(self) -> int:
        return self.root_expire_at_highwater

    def cover_expire_at(self, path: tuple[str, ...]) -> int:
        candidates = [
            lease.expire_at
            for lease in self.leases.values()
            if lease.tip[: len(path)] == path
        ]
        return max(candidates, default=0)

    def alive_depth(self, path: tuple[str, ...], now: int) -> int:
        deepest = -1
        for depth in range(len(path)):
            prefix = path[: depth + 1]
            if prefix not in self.nodes or self.cover_expire_at(prefix) <= now:
                break
            deepest = depth
        return deepest

    def lookup(
        self,
        operation_id: str,
        path: tuple[str, ...],
        now: int,
        requested_ttl: int = TTL_5M,
        *,
        linearizable: bool = True,
        leader_known: bool = True,
    ) -> LookupResult:
        if not self.clock_healthy or now < self.last_accepted_at:
            return LookupResult("clock_unavailable")
        if not linearizable or not leader_known:
            # A read_apply_index attached to an ordinary stale follower read is
            # not proof of linearizability. Do not turn it into expired evidence.
            return LookupResult("unavailable")
        if requested_ttl not in (TTL_5M, TTL_1H) or not path or path[:1] != ROOT:
            return LookupResult("invalid_evidence")
        existing = self.tokens.get(operation_id)
        if existing is not None:
            if existing.path != path or existing.requested_ttl != requested_ttl:
                return LookupResult("operation_id_conflict")
            # Retrying a lookup cannot extend either deadline.
            return LookupResult("ok", existing.alive_depth, existing)
        if self.root_locked_ttl and self.root_expire_at() > now:
            if requested_ttl != self.root_locked_ttl:
                # The cross-tier product rule is deliberately not guessed.
                return LookupResult("ttl_conflict")

        depth = self.alive_depth(path, now)
        anchor = ROOT
        for index in range(len(path), 0, -1):
            candidate = path[:index]
            if candidate in self.nodes:
                anchor = candidate
                break
        tip_incarnation = self.nodes[path].incarnation if path in self.nodes else None
        intent = (
            "create_next_root"
            if self.root_expire_at() <= now
            else "renew"
        )
        token = LookupToken(
            operation_id=operation_id,
            path=path,
            requested_ttl=requested_ttl,
            intent=intent,
            root_generation=self.root_generation,
            root_expire_at=self.root_expire_at(),
            root_locked_ttl=self.root_locked_ttl,
            alive_depth=depth,
            issued_at=now,
            prefill_not_after=now + PREFILL_WINDOW,
            commit_not_after=now + COMMIT_WINDOW,
            anchor=anchor,
            anchor_incarnation=self.nodes[anchor].incarnation,
            tip_incarnation=tip_incarnation,
            data_epoch=self.data_epoch,
            family_incarnation=self.family_incarnation,
            read_apply_index=self.apply_index + 1,
        )
        self.tokens[operation_id] = token
        self.prune_barrier = max(
            self.prune_barrier, token.commit_not_after + RETRY_WINDOW
        )
        self._record(
            "lookup",
            {
                "operation_id": operation_id,
                "path": path,
                "now": now,
                "requested_ttl": requested_ttl,
                "linearizable": linearizable,
                "leader_known": leader_known,
            },
        )
        return LookupResult("ok", depth, token)

    # ---------- commit-side semantics ----------

    def commit(
        self,
        token: LookupToken,
        prefill_completed_at: int,
        accepted_at: int,
        path: tuple[str, ...] | None = None,
    ) -> Decision:
        path = token.path if path is None else path
        original = self.receipts.get(token.operation_id)
        if original is not None:
            original_token, decision = original
            if original_token != token or original_token.path != path:
                return Decision("operation_id_conflict", root_generation=self.root_generation)
            # Only an identical canonical input may replay the original result.
            return decision
        if not self.clock_healthy or accepted_at < self.last_accepted_at:
            return Decision("clock_unavailable", root_generation=self.root_generation)
        if accepted_at < prefill_completed_at:
            return Decision("invalid_evidence", root_generation=self.root_generation)
        known = self.tokens.get(token.operation_id)
        if known != token:
            return self._decide(token, path, accepted_at, prefill_completed_at, "stale_lookup_token")
        if path != token.path:
            return self._decide(token, path, accepted_at, prefill_completed_at, "evidence_conflict")
        if prefill_completed_at > token.prefill_not_after or accepted_at > token.commit_not_after:
            return self._decide(token, path, accepted_at, prefill_completed_at, "expired")
        if (
            token.data_epoch != self.data_epoch
            or token.family_incarnation != self.family_incarnation
        ):
            return self._decide(token, path, accepted_at, prefill_completed_at, "stale_lookup_token")
        anchor = self.nodes.get(token.anchor)
        if anchor is None or anchor.incarnation != token.anchor_incarnation:
            return self._decide(token, path, accepted_at, prefill_completed_at, "stale_lookup_token")
        current_tip = self.nodes.get(path)
        if token.tip_incarnation is not None and (
            current_tip is None or current_tip.incarnation != token.tip_incarnation
        ):
            return self._decide(token, path, accepted_at, prefill_completed_at, "stale_lookup_token")

        if token.intent == "create_next_root":
            # Root generation alone is insufficient: another valid late renewal
            # may have revived this same generation since the dead-root lookup.
            if token.root_generation != self.root_generation or self.root_expire_at() > accepted_at:
                return self._decide(token, path, accepted_at, prefill_completed_at, "conflict")
            generation = self.root_generation + 1
            ttl = token.requested_ttl
            outcome = "root_cycle_created"

            def apply() -> None:
                self.root_generation = generation
                self.highest_generation = max(self.highest_generation, generation)
                self.root_locked_ttl = ttl

        else:
            if token.root_generation != self.root_generation:
                return self._decide(token, path, accepted_at, prefill_completed_at, "conflict")
            generation = self.root_generation
            ttl = self.root_locked_ttl
            outcome = "renewed" if token.alive_depth == len(path) - 1 else "path_coverage_created"

            def apply() -> None:
                pass

        created_tip = self._ensure_path(path)
        if created_tip is None:
            return self._decide(token, path, accepted_at, prefill_completed_at, "stale_lookup_token")
        apply()
        lease = Lease(
            lease_id=self.next_lease_id,
            tip=path,
            root_generation=generation,
            locked_ttl=ttl,
            expire_at=accepted_at + ttl,
            accepted_at=accepted_at,
        )
        self.next_lease_id += 1
        self.leases[lease.lease_id] = lease
        self.root_expire_at_highwater = max(
            self.root_expire_at_highwater, lease.expire_at
        )
        return self._decide(
            token,
            path,
            accepted_at,
            prefill_completed_at,
            outcome,
            applied=True,
            billing=outcome != "renewed",
            generation=generation,
        )

    def _decide(
        self,
        token: LookupToken,
        path: tuple[str, ...],
        accepted_at: int,
        prefill_completed_at: int,
        outcome: str,
        *,
        applied: bool = False,
        billing: bool = False,
        generation: int | None = None,
    ) -> Decision:
        decision = Decision(
            outcome=outcome,
            logical_commit_applied=applied,
            billing_eligible_for_new_cycle=billing,
            root_generation=self.root_generation if generation is None else generation,
            accepted_at=accepted_at,
            apply_index=self.apply_index + 1,
        )
        self.receipts[token.operation_id] = (token, decision)
        self._record(
            "commit",
            {
                "token": token,
                "prefill_completed_at": prefill_completed_at,
                "accepted_at": accepted_at,
                "path": path,
            },
        )
        return decision

    # ---------- recovery and GC ----------

    def advance_data_epoch(self, now: int, *, expected_epoch: int | None = None) -> str:
        if not self.clock_healthy or now < self.last_accepted_at:
            return "clock_unavailable"
        if expected_epoch is not None and expected_epoch != self.data_epoch:
            return "stale_epoch_fence"
        previous = self.data_epoch
        self.data_epoch += 1
        self._record("epoch", {"now": now, "expected_epoch": previous})
        return "epoch_advanced"

    def collect(self, now: int, *, drop_fence: bool = False) -> str:
        if not self.clock_healthy or now < self.last_accepted_at:
            return "clock_unavailable"
        if now <= self.prune_barrier:
            self._record("gc", {"now": now, "drop_fence": drop_fence})
            return "barrier_held"
        for lease_id, lease in list(self.leases.items()):
            if lease.expire_at + RETRY_WINDOW < now:
                del self.leases[lease_id]
        for operation_id, token in list(self.tokens.items()):
            if token.commit_not_after + RETRY_WINDOW < now:
                del self.tokens[operation_id]
        for operation_id, (_, decision) in list(self.receipts.items()):
            if decision.accepted_at + RETRY_WINDOW < now:
                del self.receipts[operation_id]

        # Root and fence are never implicitly removed with a local leaf. Missing
        # a live anchor while a token is valid indicates a bug, never a new write.
        for path in sorted(self.nodes, key=len, reverse=True):
            if path == ROOT or any(
                node.parent == path for node in self.nodes.values()
            ):
                continue
            if self.cover_expire_at(path) > now:
                continue
            del self.nodes[path]

        dropped = False
        if drop_fence and self._safe_to_drop_fence(now):
            self.family_incarnation += 1
            self.nodes = {}
            self.root_generation = 0
            self.root_locked_ttl = 0
            self.root_expire_at_highwater = 0
            self.prune_barrier = 0
            self._make_node(ROOT)
            dropped = True
        self._record("gc", {"now": now, "drop_fence": drop_fence})
        return "fence_dropped" if dropped else "collected"

    def _safe_to_drop_fence(self, now: int) -> bool:
        return (
            self.root_expire_at() <= now
            and now > self.prune_barrier
            and not self.leases
            and not self.tokens
            and not self.receipts
            and set(self.nodes) == {ROOT}
        )

    def checkpoint(self) -> "CycleStoreOracle":
        # The S0 checkpoint is an independent semantic state copy. Journal replay
        # below separately checks the ordered recovery path.
        return copy.deepcopy(self)

    def canonical_state(self) -> dict[str, Any]:
        return {
            "data_epoch": self.data_epoch,
            "family_incarnation": self.family_incarnation,
            "root_generation": self.root_generation,
            "highest_generation": self.highest_generation,
            "root_locked_ttl": self.root_locked_ttl,
            "root_expire_at_highwater": self.root_expire_at_highwater,
            "last_accepted_at": self.last_accepted_at,
            "apply_index": self.apply_index,
            "prune_barrier": self.prune_barrier,
            "clock_healthy": self.clock_healthy,
            "nodes": sorted(self.nodes.values(), key=lambda node: node.path),
            "leases": sorted(self.leases.values(), key=lambda lease: lease.lease_id),
            "tokens": sorted(self.tokens.values(), key=lambda token: token.operation_id),
            "receipts": sorted(self.receipts.items()),
            "next_node_incarnation": self.next_node_incarnation,
            "next_lease_id": self.next_lease_id,
        }

    @classmethod
    def replay(cls, events: Iterable[JournalEvent]) -> "CycleStoreOracle":
        restored = cls()
        for event in events:
            payload = copy.deepcopy(event.payload)
            if event.kind == "lookup":
                restored.lookup(**payload)
            elif event.kind == "commit":
                restored.commit(**payload)
            elif event.kind == "gc":
                restored.collect(**payload)
            elif event.kind == "epoch":
                restored.advance_data_epoch(**payload)
            else:
                raise ValueError(f"unknown journal event: {event.kind}")
        return restored

    # ---------- internal deterministic primitives ----------

    def _make_node(self, path: tuple[str, ...]) -> Node:
        node = Node(path=path, parent=path[:-1] if path != ROOT else None,
                    incarnation=self.next_node_incarnation)
        self.next_node_incarnation += 1
        self.nodes[path] = node
        return node

    def _ensure_path(self, path: tuple[str, ...]) -> Node | None:
        for depth in range(1, len(path) + 1):
            prefix = path[:depth]
            if prefix in self.nodes:
                continue
            if path[: depth - 1] not in self.nodes:
                return None
            self._make_node(prefix)
        return self.nodes[path]

    def _record(self, kind: str, payload: dict[str, Any]) -> None:
        self.last_accepted_at = (
            payload.get("accepted_at", payload.get("now", self.last_accepted_at))
        )
        self.apply_index += 1
        self.journal.append(JournalEvent(kind, copy.deepcopy(payload)))


class PublicationBook:
    """Adapter-side publication state, deliberately separate from CycleStore."""

    def __init__(self) -> None:
        self.publications: dict[str, Publication] = {}

    def publish(self, operation_id: str, decision: Decision | None) -> Publication:
        if operation_id in self.publications:
            return self.publications[operation_id]
        applied = None if decision is None else decision.logical_commit_applied
        result = decision.outcome if decision is not None and applied else "degraded"
        publication = Publication(published_result=result, logical_commit_applied=applied)
        self.publications[operation_id] = publication
        return publication

    def reconcile(self, operation_id: str, decision: Decision) -> Publication:
        publication = self.publish(operation_id, decision)
        if decision.logical_commit_applied and publication.published_result == "degraded":
            publication = Publication(
                published_result="degraded",
                logical_commit_applied=True,
                late_applied_side_effect=True,
            )
            self.publications[operation_id] = publication
        return publication

    @staticmethod
    def outward_fields(publication: Publication) -> dict[str, str]:
        return {
            "msh_header": publication.published_result,
            "stream_usage": publication.published_result,
            "settlement": publication.published_result,
        }
