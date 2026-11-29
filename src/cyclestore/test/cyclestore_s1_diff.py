#!/usr/bin/env python3
"""Differential S1 index projection against the actual S0 CycleStoreOracle.

S0 owns lookup/commit/generation/token/GC decisions. Successful leases and actual
S0 node removals are projected to the C++ index. Every expected index query is
computed independently from S0's lease scan. The C++ process additionally checks
its optimized treap against its own full-subtree naive scanner.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from cycle_store_oracle import TTL_1H, TTL_5M, CycleStoreOracle

ROOT = ("root",)
A = ("root", "a")
A2 = ("root", "a", "a2")
B = ("root", "b")
B2 = ("root", "b", "b2")


def milliseconds(seconds: int) -> int:
    return seconds * 1000


def seconds(milliseconds_value: int) -> int:
    assert milliseconds_value % 1000 == 0
    return milliseconds_value // 1000


def path_pool() -> list[tuple[str, ...]]:
    paths = [ROOT]
    previous = [ROOT]
    for depth in range(1, 5):
        current = []
        for parent in previous:
            for branch in range(3):
                current.append(parent + (f"d{depth}b{branch}",))
        paths.extend(current)
        previous = current
    return paths


class Projection:
    def __init__(self, case: str, seed: int) -> None:
        self.case = case
        self.seed = seed
        self.store = CycleStoreOracle()
        self.events: list[dict] = [
            {
                "format": "cyclestore-semantic-v1",
                "case": case,
                "seed": seed,
                "time_unit": "ms",
                "read_apply_index": "S0 token apply_index+1; recorded but excluded from S1 comparisons",
            }
        ]
        self.commands = ["V cyclestore-s1-projection-v1"]
        self.expected: list[tuple] = []
        self.tokens = {}
        self.known = {ROOT}
        self.serials = {ROOT: 0}
        self.node_ids = {ROOT: 0}
        self.next_node_id = 1
        self.operation_leases = {}
        self.event_seq = 0
        self.projection_seq = 0
        self.comparisons = 0
        self.oracle_token_read_apply_indices: list[int] = []

    def serial(self, path: tuple[str, ...]) -> int:
        if path not in self.serials:
            self.serials[path] = len(self.serials)
        return self.serials[path]

    def emit(self, command: str, expected: tuple) -> None:
        self.projection_seq += 1
        self.commands.append(f"{command}")
        self.expected.append((command.split()[0], self.projection_seq, *expected))

    def lookup(
        self,
        operation_id: str,
        path: tuple[str, ...],
        now_ms: int,
        requested_ttl_ms: int = milliseconds(TTL_5M),
        linearizable: bool = True,
        leader_known: bool = True,
        compare: bool = True,
    ):
        self.event_seq += 1
        self.events.append(
            {
                "seq": self.event_seq,
                "op": "lookup",
                "operation_id": operation_id,
                "path": list(path),
                "now_ms": now_ms,
                "requested_ttl_ms": requested_ttl_ms,
                "linearizable": linearizable,
                "leader_known": leader_known,
            }
        )
        result = self.store.lookup(
            operation_id,
            path,
            seconds(now_ms),
            seconds(requested_ttl_ms),
            linearizable=linearizable,
            leader_known=leader_known,
        )
        self.events[-1]["result"] = {
            "status": result.status,
            "alive_depth": result.alive_depth,
            "read_apply_index": (
                result.token.read_apply_index if result.token is not None else None
            ),
        }
        if result.token is not None:
            self.tokens[operation_id] = result.token
            self.oracle_token_read_apply_indices.append(result.token.read_apply_index)
        if compare and result.status == "ok":
            self.compare_path(path, now_ms)
        return result

    def commit(
        self,
        token_ref: str,
        accepted_at_ms: int,
        prefill_completed_at_ms: int | None = None,
        path: tuple[str, ...] | None = None,
        compare: bool = True,
    ):
        token = self.tokens[token_ref]
        path = token.path if path is None else path
        prefill_completed_at_ms = (
            accepted_at_ms if prefill_completed_at_ms is None else prefill_completed_at_ms
        )
        self.event_seq += 1
        self.events.append(
            {
                "seq": self.event_seq,
                "op": "commit",
                "token_ref": token_ref,
                "path": list(path),
                "prefill_completed_at_ms": prefill_completed_at_ms,
                "accepted_at_ms": accepted_at_ms,
            }
        )
        had_receipt = token.operation_id in self.store.receipts
        lease_ids_before = set(self.store.leases)
        nodes_before = dict(self.store.nodes)
        decision = self.store.commit(
            token,
            seconds(prefill_completed_at_ms),
            seconds(accepted_at_ms),
            path,
        )
        self.events[-1]["result"] = asdict(decision)
        self.events[-1]["receipt_replay"] = had_receipt
        new_lease_ids = set(self.store.leases) - lease_ids_before
        if decision.logical_commit_applied:
            if had_receipt:
                # A successful frozen receipt is authoritative: no new lease,
                # graph mutation, deadline extension, or accidental latest-tip M.
                assert not new_lease_ids
                assert self.store.nodes == nodes_before
                assert token.operation_id in self.operation_leases
                self.events[-1]["projection"] = "original_receipt_no_side_effect"
            else:
                assert len(new_lease_ids) == 1
                new_paths = sorted(
                    set(self.store.nodes) - self.known, key=lambda p: (len(p), p)
                )
                for new_path in new_paths:
                    parent = new_path[:-1]
                    self.serial(new_path)
                    node = self.store.nodes[new_path]
                    self.last_incarnations[new_path] = node.incarnation
                    node_id = self.next_node_id
                    self.next_node_id += 1
                    self.emit(
                        f"L {self.projection_seq + 1} {self.serial(new_path)} "
                        f"{self.serial(parent)} {node.incarnation}",
                        (self.serial(new_path), node.incarnation, node_id),
                    )
                    self.known.add(new_path)
                    self.node_ids[new_path] = node_id
                lease_id = next(iter(new_lease_ids))
                self.operation_leases[token.operation_id] = lease_id
                lease = self.store.leases[lease_id]
                self.emit(
                    f"M {self.projection_seq + 1} {self.serial(lease.tip)} "
                    f"{milliseconds(lease.expire_at)} {lease.root_generation} {lease.lease_id}",
                    (self.serial(lease.tip), 1),
                )
        else:
            assert not new_lease_ids
        if compare:
            self.compare_path(path, max(accepted_at_ms, prefill_completed_at_ms))
        return decision

    def collect(self, now_ms: int, drop_fence: bool = False) -> str:
        self.event_seq += 1
        self.events.append(
            {
                "seq": self.event_seq,
                "op": "collect",
                "now_ms": now_ms,
                "drop_fence": drop_fence,
            }
        )
        before_nodes = dict(self.store.nodes)
        result = self.store.collect(seconds(now_ms), drop_fence=drop_fence)
        self.events[-1]["result"] = result
        removed = sorted(
            set(before_nodes) - set(self.store.nodes), key=lambda p: (-len(p), p)
        )
        for path in removed:
            incarnation = self.last_incarnations[path]
            self.emit(
                f"R {self.projection_seq + 1} {self.serial(path)} {incarnation}",
                (self.serial(path), 1),
            )
            self.known.remove(path)
            del self.node_ids[path]
        if result == "fence_dropped":
            assert self.known == {ROOT}
            old_root_incarnation = before_nodes[ROOT].incarnation
            new_root_incarnation = self.store.nodes[ROOT].incarnation
            assert new_root_incarnation != old_root_incarnation
            self.emit(
                f"F {self.projection_seq + 1} {old_root_incarnation} "
                f"{new_root_incarnation}",
                (1, new_root_incarnation),
            )
            self.last_incarnations[ROOT] = new_root_incarnation
        self.full_check(now_ms)
        return result

    @property
    def last_incarnations(self):
        # S0 incarnation values equal creation order; recover them without
        # consulting C++ IDs by replaying the small Link history in this driver.
        if not hasattr(self, "_incarnations"):
            self._incarnations = {ROOT: 1}
        for path in self.store.nodes:
            if path not in self._incarnations:
                self._incarnations[path] = self.store.nodes[path].incarnation
        return self._incarnations

    def epoch(self, now_ms: int, expected_epoch: int) -> str:
        self.event_seq += 1
        self.events.append(
            {
                "seq": self.event_seq,
                "op": "epoch",
                "now_ms": now_ms,
                "expected_epoch": expected_epoch,
            }
        )
        result = self.store.advance_data_epoch(
            seconds(now_ms), expected_epoch=expected_epoch
        )
        self.events[-1]["result"] = result
        return result

    def replay_lease(self, lease_id: int, now_ms: int) -> None:
        lease = self.store.leases[lease_id]
        self.event_seq += 1
        self.events.append(
            {
                "seq": self.event_seq,
                "op": "index_replay_lease",
                "lease_id": lease_id,
                "expire_at_ms": milliseconds(lease.expire_at),
                "root_generation": lease.root_generation,
            }
        )
        self.emit(
            f"M {self.projection_seq + 1} {self.serial(lease.tip)} "
            f"{milliseconds(lease.expire_at)} {lease.root_generation} {lease.lease_id}",
            (self.serial(lease.tip), 1 if lease.tip in self.known else 0),
        )
        self.compare_path(lease.tip, now_ms)

    def compare_path(self, requested_path: tuple[str, ...], now_ms: int) -> None:
        if not requested_path:
            return
        anchor = ROOT
        for length in range(len(requested_path), 0, -1):
            candidate = requested_path[:length]
            if candidate in self.known:
                anchor = candidate
                break
        serial = self.serial(anchor)
        alive = [lease for lease in self.store.leases.values() if lease.tip[: len(anchor)] == anchor]
        if alive:
            witness = max(
                alive, key=lambda lease: (lease.expire_at, lease.lease_id, lease.root_generation)
            )
            if witness.expire_at > seconds(now_ms):
                point = (
                    milliseconds(witness.expire_at),
                    witness.root_generation,
                    witness.lease_id,
                )
            else:
                point = (0, 0, 0)
        else:
            point = (0, 0, 0)
        self.emit(
            f"P {self.projection_seq + 1} {serial} {now_ms}", (serial, *point)
        )
        depth = self.store.alive_depth(requested_path, seconds(now_ms)) + 1
        self.emit(f"A {self.projection_seq + 1} {serial} {now_ms}", (serial, depth))
        self.comparisons += 2

    def full_check(self, now_ms: int) -> None:
        for path in sorted(self.known):
            node = self.store.nodes[path]
            parent_id = self.node_ids[path[:-1]] if path != ROOT else 2**32 - 1
            child_count = sum(
                candidate.parent == path for candidate in self.store.nodes.values()
            )
            serial = self.serial(path)
            self.emit(
                f"I {self.projection_seq + 1} {serial}",
                (
                    serial,
                    node.incarnation,
                    parent_id,
                    len(path) - 1,
                    child_count,
                ),
            )
            self.comparisons += 4
            self.compare_path(path, now_ms)
        self.emit(f"C {self.projection_seq + 1} {now_ms}", (1, len(self.known)))

    def finish(self) -> None:
        self.commands.append(f"Q {self.projection_seq + 1} 0")
        self.projection_seq += 1


def deterministic_cases() -> list[tuple[str, int, object]]:
    def sidebranch(p: Projection) -> None:
        p.lookup("a", A, 0)
        assert p.commit("a", 0).outcome == "root_cycle_created"
        p.lookup("b", B, milliseconds(10))
        assert p.commit("b", milliseconds(10)).outcome == "path_coverage_created"
        p.lookup("late-a", A, milliseconds(301))
        assert p.commit("late-a", milliseconds(302)).root_generation == 1
        p.lookup("a2", A2, milliseconds(303))
        p.commit("a2", milliseconds(304))
        p.full_check(milliseconds(304))

    def late_and_generation(p: Projection) -> None:
        p.lookup("bootstrap", A, 0)
        p.commit("bootstrap", 0)
        p.lookup("old", A, milliseconds(299))
        p.lookup("dead", B, milliseconds(301))
        assert p.commit("old", milliseconds(320)).outcome == "renewed"
        assert p.commit("dead", milliseconds(321)).outcome == "conflict"
        p.replay_lease(1, milliseconds(321))  # Older expiry cannot regress the tip max.
        p.lookup("new-root", B, milliseconds(621), milliseconds(TTL_1H))
        assert p.commit("new-root", milliseconds(621)).outcome == "root_cycle_created"
        p.full_check(milliseconds(621))

    def non_creation_preorder(p: Projection) -> None:
        p.lookup("a", A, 0)
        p.commit("a", 0)
        p.lookup("b", B, milliseconds(1))
        p.commit("b", milliseconds(1))
        p.lookup("a2", A2, milliseconds(2))
        p.commit("a2", milliseconds(2))
        p.full_check(milliseconds(2))

    def prune_recreate(p: Projection) -> None:
        p.lookup("old-a", A, 0)
        p.commit("old-a", 0)
        assert p.collect(milliseconds(1000)) == "collected"
        p.lookup("new-a", A, milliseconds(1001))
        assert p.commit("new-a", milliseconds(1001)).outcome == "root_cycle_created"
        p.full_check(milliseconds(1001))

    def creators(p: Projection) -> None:
        p.lookup("a0", A, 0)
        p.commit("a0", 0)
        p.lookup("create-a", A2, milliseconds(301))
        p.lookup("create-b", B2, milliseconds(301))
        assert p.commit("create-a", milliseconds(301)).logical_commit_applied
        assert p.commit("create-b", milliseconds(302)).outcome == "conflict"
        p.full_check(milliseconds(302))

    def expired_token(p: Projection) -> None:
        p.lookup("a0", A, 0)
        p.commit("a0", 0)
        p.lookup("late", A, milliseconds(250))
        assert p.commit("late", milliseconds(381), milliseconds(380)).outcome == "expired"
        p.lookup("new", B, milliseconds(381))
        p.commit("new", milliseconds(381))
        p.full_check(milliseconds(381))

    def barrier(p: Projection) -> None:
        p.lookup("a0", A, 0)
        p.commit("a0", 0)
        p.lookup("before-prune", A, milliseconds(299))
        assert p.collect(milliseconds(301)) == "barrier_held"
        assert p.commit("before-prune", milliseconds(301)).outcome == "renewed"
        assert p.collect(milliseconds(1000)) == "collected"
        p.full_check(milliseconds(1000))

    def strict_boundary(p: Projection) -> None:
        p.lookup("a0", A, 0)
        p.commit("a0", 0)
        p.compare_path(A, milliseconds(299))
        p.compare_path(A, milliseconds(300))
        p.lookup("next", B, milliseconds(300))
        p.commit("next", milliseconds(300))
        p.full_check(milliseconds(300))

    def receipt_replay(p: Projection) -> None:
        p.lookup("a-original", A, 0)
        p.commit("a-original", 0)
        p.lookup("b-latest", B, milliseconds(10))
        p.commit("b-latest", milliseconds(10))
        leases_before = dict(p.store.leases)
        root_expire_before = p.store.root_expire_at()
        command_count_before = len(p.commands)
        replayed = p.commit("a-original", milliseconds(11))
        assert replayed.outcome == "root_cycle_created"
        assert replayed.logical_commit_applied
        assert replayed.accepted_at == 0
        assert p.store.leases == leases_before
        assert p.store.root_expire_at() == root_expire_before
        assert p.store.cover_expire_at(ROOT) == 310
        assert p.store.cover_expire_at(A) == 300
        assert p.store.cover_expire_at(B) == 310
        new_commands = p.commands[command_count_before:]
        assert new_commands
        assert all(not command.startswith(("L ", "M ")) for command in new_commands)
        p.full_check(milliseconds(11))

    def fence_drop(p: Projection) -> None:
        p.lookup("old-root-operation", A, 0)
        p.commit("old-root-operation", 0)
        old_root_incarnation = p.store.nodes[ROOT].incarnation
        assert p.collect(milliseconds(1000), drop_fence=True) == "fence_dropped"
        assert p.store.nodes[ROOT].incarnation != old_root_incarnation
        assert p.commit("old-root-operation", milliseconds(1001)).outcome == "stale_lookup_token"
        p.lookup("new-root-operation", A, milliseconds(1002))
        assert p.commit("new-root-operation", milliseconds(1002)).outcome == "root_cycle_created"
        p.full_check(milliseconds(1002))

    return [
        ("receipt-replay-zero-side-effect", 109, receipt_replay),
        ("fence-drop-new-root-incarnation", 110, fence_drop),
        ("sidebranch-shallow-renewal", 101, sidebranch),
        ("late-renew-generation-and-old-mark", 102, late_and_generation),
        ("non-creation-preorder", 103, non_creation_preorder),
        ("prune-recreate-incarnation", 104, prune_recreate),
        ("two-creators-one-winner", 105, creators),
        ("expired-token-no-index-update", 106, expired_token),
        ("prune-barrier", 107, barrier),
        ("strict-expiry-boundary", 108, strict_boundary),
    ]


def run_random(p: Projection, operations: int) -> None:
    rng = random.Random(p.seed)
    paths = path_pool()
    p.lookup("bootstrap", A, 0)
    assert p.commit("bootstrap", 0, compare=False).logical_commit_applied
    now_ms = 0
    token_counter = 0
    epoch = 1
    for step in range(operations):
        if rng.random() < 0.08:
            now_ms += milliseconds(rng.randrange(301, 900))
        else:
            now_ms += milliseconds(rng.randrange(0, 6))
        choice = rng.random()
        if choice < 0.58:
            path = rng.choice(paths)
            requested = (
                milliseconds(p.store.root_locked_ttl)
                if p.store.root_locked_ttl and p.store.root_expire_at() > seconds(now_ms)
                else milliseconds(rng.choice((TTL_5M, TTL_1H)))
            )
            token_counter += 1
            operation = f"op-{token_counter}"
            result = p.lookup(operation, path, now_ms, requested, compare=False)
            if result.status == "ok" and rng.random() < 0.85:
                accepted = now_ms + milliseconds(rng.randrange(0, 5))
                p.commit(operation, accepted, compare=False)
                now_ms = accepted
            compare = step % 16 == 0
        elif choice < 0.72:
            if p.known:
                p.compare_path(rng.choice(sorted(p.known)), now_ms)
            compare = False
        elif choice < 0.83:
            p.collect(now_ms, drop_fence=rng.random() < 0.05)
            compare = False
        elif choice < 0.90 and p.store.leases:
            p.replay_lease(rng.choice(sorted(p.store.leases)), now_ms)
            compare = False
        elif choice < 0.94 and p.tokens:
            token_ref = rng.choice(sorted(p.tokens))
            p.commit(token_ref, now_ms, compare=False)
            compare = step % 16 == 0
        else:
            expected = epoch
            if p.epoch(now_ms, expected) == "epoch_advanced":
                epoch += 1
            compare = False
        if compare:
            p.compare_path(rng.choice(sorted(p.known)), now_ms)
        if step % 64 == 0:
            p.full_check(now_ms)


def respond(lines: list[str], prefix: str) -> list[list[str]]:
    return [line.split() for line in lines if line.startswith(prefix + " ")]


def execute_case(binary: Path, artifacts: Path, case: str, seed: int,
                 driver, operations: int) -> dict:
    projection = Projection(case, seed)
    driver(projection) if operations == 0 else run_random(projection, operations)
    projection.finish()
    safe_case = case.replace("/", "-")
    trace_path = artifacts / f"{safe_case}-seed-{seed}.jsonl"
    commands_path = artifacts / f"{safe_case}-seed-{seed}.projection"
    trace_path.write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in projection.events),
        encoding="utf-8",
    )
    commands_path.write_text("\n".join(projection.commands) + "\n", encoding="utf-8")
    completed = subprocess.run(
        [str(binary)],
        input="\n".join(projection.commands) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    output_path = artifacts / f"{safe_case}-seed-{seed}.output"
    output_path.write_text(completed.stdout, encoding="utf-8")
    if completed.stderr:
        output_path.with_suffix(".stderr").write_text(completed.stderr, encoding="utf-8")
    actual_lines = completed.stdout.splitlines()
    if completed.returncode != 0:
        raise AssertionError(
            f"{case}/{seed}: runner rc={completed.returncode}\n"
            f"stderr={completed.stderr[-4000:]}\nstdout={completed.stdout[-1000:]}\n"
            f"trace={trace_path}"
        )
    q = respond(actual_lines, "Q")
    if len(q) != 1 or int(q[0][3]) != 0:
        raise AssertionError(f"{case}/{seed}: invalid terminal receipt: {q}")
    terminal_index = actual_lines.index(next(line for line in actual_lines if line.startswith("Q ")))
    responses = [line.split() for line in actual_lines[:terminal_index] if not line.startswith("V ")]
    mismatches = []
    if len(responses) != len(projection.expected):
        mismatches.append(
            f"response count {len(responses)} != expected {len(projection.expected)}"
        )
    for actual, expected in zip(responses, projection.expected):
        op, seq, *values = expected
        numbers = [str(value) for value in values]
        wanted = [op, str(seq), *numbers]
        if actual != wanted:
            mismatches.append(f"actual={actual} expected={wanted}")
            if len(mismatches) >= 20:
                break
    if mismatches:
        raise AssertionError(
            f"{case}/{seed}: {len(mismatches)} mismatches\n"
            + "\n".join(mismatches)
            + f"\ntrace={trace_path}\nprojection={commands_path}"
        )
    return {
        "case": case,
        "seed": seed,
        "semantic_events": projection.event_seq,
        "projection_commands": len(responses),
        "comparisons": projection.comparisons,
        "oracle_token_values": len(projection.oracle_token_read_apply_indices),
        "inconsistencies": 0,
        "trace": str(trace_path),
        "projection": str(commands_path),
        "output": str(output_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--operations", type=int, default=2000)
    parser.add_argument("--first-seed", type=int, default=20261129)
    args = parser.parse_args()
    if args.seeds < 1 or args.operations < 1:
        parser.error("seeds and operations must be positive")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    results = []
    for case, seed, driver in deterministic_cases():
        results.append(execute_case(args.binary, args.artifacts, case, seed, driver, 0))
    for offset in range(args.seeds):
        seed = args.first_seed + offset
        results.append(
            execute_case(args.binary, args.artifacts, "random", seed, None, args.operations)
        )
    summary = {
        "format": "cyclestore-s1-diff-result-v1",
        "deterministic_cases": len(deterministic_cases()),
        "random_seeds": args.seeds,
        "operations_per_seed": args.operations,
        "first_seed": args.first_seed,
        "last_seed": args.first_seed + args.seeds - 1,
        "total_cases": len(results),
        "semantic_events": sum(result["semantic_events"] for result in results),
        "projection_commands": sum(result["projection_commands"] for result in results),
        "comparisons": sum(result["comparisons"] for result in results),
        "inconsistencies": sum(result["inconsistencies"] for result in results),
        "read_apply_index_handling": (
            "S0 lookup token values use its apply_index+1 convention and were recorded "
            "but excluded from this index-only projection; no production ReadIndex claim"
        ),
        "cases": results,
    }
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "cases"}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"DIFFERENTIAL_FAIL: {error}", file=sys.stderr)
        raise
