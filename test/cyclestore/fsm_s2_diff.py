#!/usr/bin/env python3
"""Full S0↔C++ CycleStateMachine differential harness.

Normalization is explicit: S0 token read_apply_index is the pre-journal
apply_index+1; C++ records the already-applied command index at issuance.
Original-receipt replays and operation-id conflicts may advance only the C++
storage apply position because S0 returns before journaling. The conceptual root
is eager in S0 but materialized only with the first positive C++ lease. Wrong-path
idempotence follows Blueprint §12: after evidence_conflict both replacing the
path and repeating the bad path return operation_id_conflict. These are model
projections, not changes to production behavior.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path as FsPath
import random
import subprocess
import sys
from dataclasses import replace

sys.path.insert(0, str(FsPath(__file__).resolve().parents[2] / "src/cyclestore/test/python"))
from cycle_store_oracle import CycleStoreOracle, PublicationBook, Decision, TTL_5M, TTL_1H

ROOT = ("root",)
A = ("root", "a")
A2 = ("root", "a", "a2")
B = ("root", "b")
B2 = ("root", "b", "b2")
C = ("root", "c")


def path_text(path):
    return "/".join(path)


def ms(seconds):
    return seconds * 1000


def token_intent(token):
    return token.intent


class Difference(RuntimeError):
    pass


class Case:
    def __init__(self, runner, name, artifacts):
        self.name = name
        self.artifacts = artifacts
        self.model = CycleStoreOracle()
        self.token_views = {}
        self.commit_inputs = {}
        self.pruned_lease_ids = set()
        self.previous_model_nodes = set(self.model.nodes)
        self.commands = []
        self.events = 0
        self.comparisons = 0
        self.process = subprocess.Popen(
            [runner], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        self.actual = self.command_raw(f"CASE {name}", "case")

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
        stderr = self.process.stderr.read()
        self.process.wait()
        if self.process.returncode != 0:
            raise Difference(f"{self.name}: runner exit={self.process.returncode}: {stderr}")

    def command_raw(self, line, expected_result=None):
        self.commands.append(line)
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()
        text = self.process.stdout.readline()
        if not text:
            raise Difference(f"{self.name}: no runner response after {line}: {self.process.stderr.read()}")
        actual = json.loads(text)
        if expected_result is not None:
            self.equal("result", expected_result, actual["result"])
        return actual

    def equal(self, field, expected, actual):
        self.comparisons += 1
        if expected != actual:
            raise Difference(f"{self.name}: {field}: expected={expected!r} actual={actual!r}\n"
                             f"trace={json.dumps(self.commands)}")

    def fresh(self):
        # Some S0 methods deliberately use independent stores at the same time
        # values; each fresh CASE is a new DB in the same runner process.
        self.model = CycleStoreOracle()
        self.token_views.clear()
        self.commit_inputs.clear()
        self.pruned_lease_ids.clear()
        self.previous_model_nodes = set(self.model.nodes)
        actual = self.command_raw(f"CASE {self.name}-phase-{self.events}", "case")
        self.compare_state(actual["state"])
        self.events += 1

    def lookup(self, operation, path, now, ttl=TTL_5M, *, duplicate=False,
               linearizable=True, leader_known=True):
        before = self.model.apply_index
        result = self.model.lookup(operation, path, now, ttl, linearizable=linearizable,
                                   leader_known=leader_known)
        actual = self.command_raw(
            f"LOOKUP {operation} {path_text(path)} {ms(ttl)} {ms(now)} "
            f"{int(linearizable)} {int(leader_known)} {int(duplicate)}", result.status)
        self.equal("lookup alive_depth", result.alive_depth if result.alive_depth is not None else -2,
                   actual["alive_depth"])
        if result.token is not None:
            self.token_views[operation] = result.token
            state_token = next((item for item in actual["state"]["operations"]
                                if item["operation_id"] == operation), None)
            self.equal("issued token exists", True, state_token is not None)
            if not duplicate:
                # §10.3: S0 precomputes the next journal index; C++ records the
                # same index after its token-plus-barrier command is applied.
                self.equal("S0 read_apply_index = pre-journal apply+1", before + 1,
                           result.token.read_apply_index)
                self.equal("C++ read_apply_index = applied snapshot", actual["state"]["apply_index"],
                           state_token["read_apply_index"])
        self.compare_state(actual["state"])
        self.events += 1
        return result

    def commit(self, operation, path, prefill, accepted, *, expected_outcome=None):
        token = self.token_views[operation]
        had_final = operation in self.model.receipts
        decision = self.model.commit(token, prefill, accepted, path)
        expected = expected_outcome or decision.outcome
        previous_input = self.commit_inputs.get(operation)
        if had_final and previous_input is not None:
            previous_path, previous_prefill, _ = previous_input
            if previous_path != path or previous_prefill != prefill:
                # §3.3/§12 canonical identity includes commit evidence. S0's
                # receipt does not retain enough input to express this mismatch.
                expected = "operation_id_conflict"
        actual = self.command_raw(
            f"COMMIT {operation} {path_text(path)} {ms(prefill)} {ms(accepted)}", expected)
        production_conflict = expected == "operation_id_conflict"
        self.equal("commit logical", False if production_conflict else decision.logical_commit_applied,
                   actual["receipt"]["logical_commit_applied"])
        self.equal("commit billing", False if production_conflict else decision.billing_eligible_for_new_cycle,
                   actual["receipt"]["billing"])
        self.equal("commit root_generation",
                   self.model.root_generation if production_conflict else decision.root_generation,
                   actual["receipt"]["root_generation"])
        self.equal("commit accepted_at", 0 if production_conflict else ms(decision.accepted_at),
                   actual["receipt"]["accepted_at_ms"])
        self.compare_state(actual["state"])
        if not had_final and operation in self.model.receipts:
            self.commit_inputs[operation] = (path, prefill, accepted)
        self.events += 1
        return decision

    def collect(self, now, drop_fence=False):
        expected = self.model.collect(now, drop_fence=drop_fence)
        actual = self.command_raw(f"COLLECT {ms(now)} {int(drop_fence)}", expected)
        self.compare_state(actual["state"])
        self.events += 1
        return expected

    def epoch(self, now, expected_epoch):
        expected = self.model.advance_data_epoch(now, expected_epoch=expected_epoch)
        actual = self.command_raw(f"EPOCH {expected_epoch} {ms(now)}", expected)
        self.compare_state(actual["state"])
        self.events += 1
        return expected

    def recover(self):
        self.model = CycleStoreOracle.replay(self.model.journal)
        actual = self.command_raw("RECOVER", "recovered")
        self.compare_state(actual["state"])
        self.events += 1

    def checkpoint(self):
        copied = self.model.checkpoint()
        self.equal("oracle checkpoint canonical", self.model.canonical_state(), copied.canonical_state())
        actual = self.command_raw("CHECKPOINT", "checkpoint")
        self.compare_state(actual["state"], copied)
        self.events += 1

    def corrupt(self, path):
        # Explicit injection, not a new business operation. Both sides delete
        # exactly the live node; apply-index-only fields are normalized.
        if path not in self.model.nodes:
            raise Difference(f"{self.name}: corrupt target missing in model")
        del self.model.nodes[path]
        actual = self.command_raw(f"CORRUPT {path_text(path)}", "corrupted")
        self.compare_state(actual["state"])
        self.events += 1

    def clock(self, healthy):
        self.model.clock_healthy = healthy
        actual = self.command_raw(f"CLOCK {int(healthy)}", "clock_changed")
        self.compare_state(actual["state"])
        self.events += 1

    def mutate(self, operation, field):
        token = self.token_views[operation]
        if field == "read_root_generation":
            replacement = replace(token, root_generation=token.root_generation + 1)
        elif field == "requested_ttl":
            replacement = replace(token, requested_ttl=TTL_1H if token.requested_ttl == TTL_5M else TTL_5M)
        else:
            raise Difference(f"unknown token mutation {field}")
        self.token_views[operation] = replacement
        actual = self.command_raw(f"MUTATE {operation} {field}", "mutated")
        self.compare_state(actual["state"])
        self.events += 1

    def compare_state(self, actual, model=None):
        m = model or self.model
        current_nodes = set(m.nodes)
        deleted_nodes = self.previous_model_nodes - current_nodes
        for lease in m.leases.values():
            if lease.tip in deleted_nodes or lease.tip not in current_nodes:
                self.pruned_lease_ids.add(lease.lease_id)
        self.previous_model_nodes = current_nodes
        expected = {
            "clock_healthy": m.clock_healthy,
            "root_generation": m.root_generation,
            "highest_generation": m.highest_generation,
            "root_expire_at_ms": ms(m.root_expire_at_highwater),
            "locked_ttl_ms": ms(m.root_locked_ttl),
            "family_incarnation": m.family_incarnation,
            "data_epoch": m.data_epoch,
            "last_accepted_at_ms": ms(m.last_accepted_at),
            "prune_barrier_ms": ms(m.prune_barrier),
            "nodes": sorted(path_text(path) for path in m.nodes),
            "leases": sorted([
                {"tip": "<pruned>" if lease.lease_id in self.pruned_lease_ids else path_text(lease.tip),
                 "root_generation": lease.root_generation,
                 "locked_ttl_ms": ms(lease.locked_ttl), "expire_at_ms": ms(lease.expire_at),
                 "accepted_at_ms": ms(lease.accepted_at)}
                for lease in m.leases.values()],
                key=lambda lease: json.dumps(lease, sort_keys=True),
            ),
        }
        actual_nodes = sorted(actual["nodes"])
        self.equal("clock_healthy", expected["clock_healthy"], actual["clock_healthy"])
        for key in ("root_generation", "highest_generation", "root_expire_at_ms", "locked_ttl_ms",
                    "family_incarnation", "data_epoch", "last_accepted_at_ms", "prune_barrier_ms"):
            self.equal(key, expected[key], actual[key])
        self.equal("nodes", expected["nodes"], actual_nodes)
        actual_leases = sorted(actual["leases"], key=lambda lease: json.dumps(lease, sort_keys=True))
        self.equal("leases", expected["leases"], actual_leases)
        self.equal("token count", len(m.tokens),
                   sum(1 for operation in actual["operations"] if operation["has_issued_token"]))
        self.equal("receipt count", len(m.receipts),
                   sum(1 for operation in actual["operations"] if operation["final"]))
        expected_operations = []
        for operation in sorted(set(m.tokens) | set(m.receipts)):
            token = m.tokens[operation] if operation in m.tokens else m.receipts[operation][0]
            decision = m.receipts.get(operation, (None, None))[1]
            expected_operations.append({
                "operation_id": operation,
                "has_issued_token": operation in m.tokens,
                "final": decision is not None,
                "requested_ttl_ms": ms(token.requested_ttl),
                "read_root_generation": token.root_generation,
                "read_root_expire_at_ms": ms(token.root_expire_at),
                "read_root_locked_ttl_ms": ms(token.root_locked_ttl),
                "intent": token_intent(token),
                "alive_depth": token.alive_depth,
                "issued_at_ms": ms(token.issued_at),
                "prefill_not_after_ms": ms(token.prefill_not_after),
                "commit_not_after_ms": ms(token.commit_not_after),
                "has_expected_tip": token.tip_incarnation is not None,
            })
        actual_operations = [{
            key: operation[key] for key in (
                "operation_id", "has_issued_token", "final", "requested_ttl_ms", "read_root_generation",
                "read_root_expire_at_ms", "read_root_locked_ttl_ms", "intent",
                "alive_depth", "issued_at_ms", "prefill_not_after_ms",
                "commit_not_after_ms", "has_expected_tip")
        } for operation in actual["operations"]]
        actual_operations.sort(key=lambda operation: operation["operation_id"])
        self.equal("operations", expected_operations, actual_operations)

    def replay_commit(self, operation):
        path, prefill, accepted = self.commit_inputs[operation]
        return self.commit(operation, path, prefill, accepted)


def bootstrap(case, operation="bootstrap", path=A, ttl=TTL_5M, now=0):
    case.lookup(operation, path, now, ttl)
    return case.commit(operation, path, now, now)


def run_deterministic(case, scenario):
    if scenario == "RootAliveDoesNotMakeSiblingAlive":
        bootstrap(case)
        case.lookup("branch-b", B, 10)
        case.commit("branch-b", B, 10, 10)
        case.lookup("late-a", A, 301)
        case.lookup("late-a-2", A2, 301)
        case.lookup("late-b", B, 301)
        case.lookup("late-a-commit", A, 302)
        case.commit("late-a-commit", A, 302, 302)
    elif scenario == "Read299Commit320":
        bootstrap(case)
        case.lookup("late-valid", A, 299)
        case.commit("late-valid", A, 320, 320)
    elif scenario == "NewRootRejectsOldGeneration":
        bootstrap(case)
        case.lookup("old-valid", A, 299)
        case.lookup("new-root", B, 301)
        case.commit("new-root", B, 301, 301)
        case.commit("old-valid", A, 320, 320)
        case.replay_commit("old-valid")
    elif scenario == "DeadRootSnapshotLateRevival":
        bootstrap(case)
        case.lookup("old-renew", A, 299)
        case.lookup("dead-create", B, 301)
        case.commit("old-renew", A, 320, 320)
        case.commit("dead-create", B, 321, 321)
    elif scenario == "TwoCreatorsOneWinner":
        bootstrap(case)
        case.lookup("create-a", A2, 301)
        case.lookup("create-b", B2, 301)
        case.commit("create-a", A2, 301, 301)
        case.commit("create-b", B2, 302, 302)
        case.commit("create-b", B2, 302, 302)
    elif scenario == "ExpiredTokenNoRevival":
        bootstrap(case)
        case.lookup("too-late", A, 250)
        case.commit("too-late", A, 380, 381)
        case.lookup("new-after-deadline", B, 381)
        case.commit("new-after-deadline", B, 381, 381)
    elif scenario == "DistinctPrefillAndCommitDeadlines":
        case.lookup("late-prefill", A, 0)
        case.commit("late-prefill", A, 61, 62)
        case.fresh()
        case.lookup("boundary", A, 0)
        case.commit("boundary", A, 60, 60)
        case.fresh()
        case.lookup("past-commit", A, 0)
        case.commit("past-commit", A, 60, 121)
    elif scenario == "DeadlineReplayIdentical":
        case.lookup("replicated-late", A, 10)
        case.commit("replicated-late", A, 50, 131)
        case.recover()
        case.replay_commit("replicated-late")
    elif scenario == "StaleFollowerAndEpoch":
        bootstrap(case)
        case.lookup("same-generation-continuation", B, 1)
        case.commit("same-generation-continuation", B, 1, 1)
        case.lookup("follower", A, 2, linearizable=False)
        case.lookup("unknown-leader", A, 2, leader_known=False)
        case.lookup("old-epoch", A, 2)
        case.epoch(2, 1)
        case.commit("old-epoch", A, 2, 2)
        case.recover()
        case.commit("old-epoch", A, 2, 2)
        case.mutate("old-epoch", "requested_ttl")
        case.commit("old-epoch", A, 2, 2)
    elif scenario == "ReceiptPrecedesGenerationAndDigest":
        bootstrap(case)
        case.lookup("another-root", B, 301)
        case.commit("another-root", B, 301, 301)
        case.replay_commit("bootstrap")
        before = case.comparisons
        case.replay_commit("another-root")
        case.lookup("bad-evidence", A2, 500)
        case.commit("bad-evidence", B, 500, 500)
        case.commit("bad-evidence", A2, 500, 500, expected_outcome="operation_id_conflict")
    elif scenario == "RejectsNonPathMutation":
        bootstrap(case)
        case.mutate("bootstrap", "read_root_generation")
        case.commit("bootstrap", A, 0, 1, expected_outcome="operation_id_conflict")
    elif scenario == "DuplicateLookupNoExtension":
        bootstrap(case)
        case.lookup("retry", A, 10)
        case.lookup("retry", A, 50, duplicate=True)
    elif scenario == "LockedTtl":
        bootstrap(case)
        case.lookup("switch-early", B, 100, TTL_1H)
        case.lookup("switch-after-dead", B, 301, TTL_1H)
        case.commit("switch-after-dead", B, 301, 301)
    elif scenario == "PruneBarrierAndGcNoGenerationSwitch":
        bootstrap(case)
        case.lookup("before-prune", A, 299)
        case.collect(301)
        case.commit("before-prune", A, 301, 301)
        case.collect(902)
        case.lookup("post-fence", A, 903)
        case.commit("post-fence", A, 903, 903)
    elif scenario == "AnchorCorruptionAndHashRecreation":
        bootstrap(case)
        case.lookup("old-incarnation", A, 0)
        case.corrupt(A)
        case.commit("old-incarnation", A, 1, 1)
        case.lookup("new-incarnation", A, 1)
        case.commit("new-incarnation", A, 1, 1)
        case.replay_commit("old-incarnation")
    elif scenario == "FamilyDropWaitsTokensReceipts":
        bootstrap(case)
        case.lookup("historical-token", A, 0)
        case.collect(299, True)
        if case.model.family_incarnation != 1:
            raise Difference("family drop ignored receipt/token barriers")
        case.collect(1000, True)
        case.commit("historical-token", A, 1000, 1000)
        case.lookup("post-reset", A, 1000)
        case.commit("post-reset", A, 1000, 1000)
    elif scenario == "ClockRegressionBlocks":
        bootstrap(case)
        case.lookup("clock-old", A, 1)
        case.commit("clock-old", A, 0, 0)
        case.clock(False)
        case.lookup("clock-read", A, 2)
        case.collect(1000)
        case.clock(True)
        case.lookup("clock-recovered", B, 2)
    elif scenario == "DegradedPublicationFrozen":
        bootstrap(case)
        case.lookup("publication", A, 0)
        book = PublicationBook()
        initial = book.publish("publication", None)
        decision = case.model.commit(case.token_views["publication"], 1, 1, A)
        applied = case.command_raw(f"COMMIT publication {path_text(A)} 1000 1000", decision.outcome)
        case.equal("late logical applied", True, applied["receipt"]["logical_commit_applied"])
        case.compare_state(applied["state"])
        reconciled = book.reconcile("publication", decision)
        case.equal("degraded frozen", "degraded", reconciled.published_result)
        case.equal("late side effect", True, reconciled.late_applied_side_effect)
        case.events += 1
    elif scenario == "CheckpointAndReplay":
        bootstrap(case)
        case.lookup("expired-branch", A2, 10)
        case.commit("expired-branch", A2, 100, 100)
        case.lookup("branch", B, 110)
        case.commit("branch", B, 110, 120)
        case.lookup("new-generation", C, 421)
        case.commit("new-generation", C, 421, 422)
        case.replay_commit("bootstrap")
        case.checkpoint()
        case.recover()
        case.collect(2000)
        case.recover()
    elif scenario in ("CreateRenewOrderRenewFirst", "CreateRenewOrderCreateFirst"):
        bootstrap(case)
        renew_first = scenario.endswith("RenewFirst")
        case.lookup("renew", A, 299)
        case.lookup("create", B, 301)
        if renew_first:
            case.commit("renew", A, 320, 320)
            case.commit("create", B, 321, 321)
        else:
            case.commit("create", B, 321, 321)
            case.commit("renew", A, 322, 322)
    elif scenario == "WrongPathCannotFirstWrite":
        case.lookup("wrong-path", A, 0)
        case.commit("wrong-path", B, 0, 0)
        case.commit("wrong-path", A, 0, 0, expected_outcome="operation_id_conflict")
        case.commit("wrong-path", B, 0, 0, expected_outcome="operation_id_conflict")
        case.lookup("wrong-path-new-op", A, 1)
        case.commit("wrong-path-new-op", A, 1, 1)
    else:
        raise Difference(f"unknown scenario {scenario}")


SCENARIOS = [
    "RootAliveDoesNotMakeSiblingAlive", "Read299Commit320", "NewRootRejectsOldGeneration",
    "DeadRootSnapshotLateRevival", "TwoCreatorsOneWinner", "ExpiredTokenNoRevival",
    "DistinctPrefillAndCommitDeadlines", "DeadlineReplayIdentical", "StaleFollowerAndEpoch",
    "ReceiptPrecedesGenerationAndDigest", "RejectsNonPathMutation", "DuplicateLookupNoExtension",
    "LockedTtl", "PruneBarrierAndGcNoGenerationSwitch", "AnchorCorruptionAndHashRecreation",
    "FamilyDropWaitsTokensReceipts", "ClockRegressionBlocks", "DegradedPublicationFrozen",
    "CheckpointAndReplay", "CreateRenewOrderRenewFirst", "CreateRenewOrderCreateFirst",
    "WrongPathCannotFirstWrite",
]


def run_random(case, seed, operations):
    rng = random.Random(seed)
    pool = [A, A2, B, B2, C]
    now = 0
    serial = 0
    for index in range(operations):
        choice = rng.random()
        if choice < 0.50:
            serial += 1
            operation = f"lookup-{serial}"
            case.lookup(operation, rng.choice(pool), now,
                        TTL_1H if rng.random() < 0.12 else TTL_5M)
        elif choice < 0.72 and case.token_views:
            operation = rng.choice(list(case.token_views))
            token = case.token_views[operation]
            if rng.random() < 0.45 and operation in case.commit_inputs:
                case.replay_commit(operation)
            else:
                case.commit(operation, token.path, min(now, token.prefill_not_after), now)
        elif choice < 0.83 and case.model.tokens:
            operation = rng.choice(list(case.model.tokens))
            token = case.model.tokens[operation]
            case.lookup(operation, token.path, now, token.requested_ttl, duplicate=True)
        elif choice < 0.87:
            case.epoch(now, case.model.data_epoch)
        elif choice < 0.94:
            case.collect(now, drop_fence=rng.random() < 0.12)
        else:
            case.recover()
        if (index + 1) % 37 == 0:
            case.checkpoint()
        now += rng.choice([1, 3, 7, 19, 61, 127])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=FsPath)
    parser.add_argument("--artifacts", required=True, type=FsPath)
    parser.add_argument("--seeds", type=int, default=64)
    parser.add_argument("--ops", type=int, default=128)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    failures = []
    total_events = total_comparisons = completed_cases = 0

    def execute(name, action):
        nonlocal total_events, total_comparisons, completed_cases
        case = Case(str(args.binary), name, args.artifacts)
        try:
            action(case)
            case.close()
            print(f"[PASS] {name} events={case.events} comparisons={case.comparisons}")
            total_events += case.events
            total_comparisons += case.comparisons
            completed_cases += 1
        except Exception as error:
            failures.append((name, str(error)))
            (args.artifacts / f"{name}.trace.json").write_text(json.dumps(case.commands, indent=2))
            (args.artifacts / f"{name}.error.txt").write_text(str(error))
            print(f"[FAIL] {name}: {error}", file=sys.stderr)
            try:
                case.process.kill()
            except ProcessLookupError:
                pass

    if not args.only or args.only == "deterministic":
        for scenario in SCENARIOS:
            execute(scenario, lambda case, scenario=scenario: run_deterministic(case, scenario))
    for seed in range(args.seeds) if args.only != "deterministic" else []:
        execute(f"random-seed-{seed:04d}", lambda case, seed=seed: run_random(case, seed, args.ops))
    summary = {
        "deterministic_cases": len(SCENARIOS) if not args.only or args.only == "deterministic" else 0,
        "random_seeds": args.seeds if args.only != "deterministic" else 0,
        "random_ops_per_seed": args.ops if args.only != "deterministic" else 0,
        "cases_passed": completed_cases,
        "events_compared": total_events,
        "field_comparisons": total_comparisons,
        "mismatches": len(failures),
    }
    (args.artifacts / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print("FSM_DIFF_SUMMARY " + json.dumps(summary, sort_keys=True))
    if failures:
        print("FSM_DIFF_SUMMARY_FAILURES=" + str(len(failures)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
