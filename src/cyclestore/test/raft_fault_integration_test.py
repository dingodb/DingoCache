#!/usr/bin/env python3
"""Actual Store-fault fatal/restart matrix over a real three-process raft group."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

from raft_business_integration_test import BusinessCluster, RESULT, b64
from raft_integration_test import integer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    binary = str(args.binary.resolve())
    root = args.root.resolve()
    if root.exists():
        print(f"FAIL: evidence root already exists: {root}")
        return 2
    root.parent.mkdir(parents=True, exist_ok=True)
    cluster = BusinessCluster(binary, root)
    passed = 0
    failed = 0
    try:
        family = {"scopeId": "s3-test", "cacheDomainId": "s3-test-domain",
                  "familyRootHash": b64(b"root-hash")}
        path = {"pages": [
            {"pageHash": b64(b"root-hash"), "depth": 0,
             "physicalEvidenceDigest": b64(b"physical-root")},
            {"pageHash": b64(b"child-page-hash"), "depth": 1,
             "physicalEvidenceDigest": b64(b"physical-child")}]}
        now = 1000000

        def lookup(operation_id, request_path=None):
            return {"family": family, "operationId": operation_id,
                    "path": copy.deepcopy(path if request_path is None else request_path),
                    "requestedTtl": "TTL_5M"}

        def lookup_ok(leader, operation_id, filename=None, request_path=None):
            response = cluster.business(
                leader, "lookup", lookup(operation_id, request_path),
                filename or operation_id)
            assert response["result"] == RESULT["ok"], response
            return response

        def lookup_commit(leader, operation_id, lookup_response, when, request_path=None):
            response = cluster.business(leader, "commit", {
                "token": copy.deepcopy(lookup_response["token"]),
                "path": copy.deepcopy(path if request_path is None else request_path),
                "prefillCompletedAtMs": str(when)},
                operation_id + "-commit")
            assert response["receipt"]["logicalCommitApplied"] is True, response
            assert "receipt" in response and response["transportError"] == "RESULT_UNSPECIFIED"
            return response

        def check(operation_id, require_final=True):
            deadline = time.monotonic() + 30
            states = None
            while time.monotonic() < deadline:
                states = cluster.wait_debug(operation_id)
                digests = {state["canonical_state_digest"] for state in states.values()}
                final_ok = all(state["receipt"].get("found") and
                               state["receipt"].get("logical_commit_applied") is True
                               for state in states.values())
                if (len(digests) == 1 and
                        all(state["canonical_state_ok"] for state in states.values()) and
                        (final_ok or not require_final)):
                    assert len({json.dumps(state["fence"], sort_keys=True)
                                for state in states.values()}) == 1
                    return next(iter(digests))
                time.sleep(0.05)
            raise AssertionError(
                "three replicas did not converge after fault recovery", operation_id,
                {i: {"meta": state["meta"], "receipt": state["receipt"],
                     "digest": state["canonical_state_digest"]}
                 for i, state in states.items()})

        def prepare_fault(case, victim, fault_kind, expected_detail, baseline_operation):
            assert victim != leader
            baseline_digest = check(baseline_operation)
            before = cluster.status(leader)
            assert before["nodeState"] == "LEADER"
            expected_index = integer(before["lastIndex"]) + 1
            start_index = cluster.start_counts[victim]
            log = root / "logs" / f"replica-{victim}-start-{start_index}.log"
            text = log.read_text(errors="replace") if log.exists() else ""
            assert "CYCLE_BUSINESS_RAFT_ERROR" not in text, (case, log)
            fault = {"case": case, "victim": victim, "fault_kind": fault_kind,
                     "expected_detail": expected_detail,
                     "baseline_operation": baseline_operation,
                     "baseline_digest": baseline_digest,
                     "baseline_receipt": cluster.debug(
                         leader, baseline_operation)["receipt"],
                     "pre_last_index": integer(before["lastIndex"]),
                     "expected_index": expected_index, "start_index": start_index,
                     "log": log, "armed_unix_ns": 0}
            cluster.observe("store_fault_pre_final", case=case,
                            baseline_operation=baseline_operation,
                            baseline_digest=baseline_digest,
                            baseline_apply_index=fault["baseline_receipt"]["apply_index"],
                            victim=victim, fault_kind=fault_kind, start_index=start_index,
                            pre_last_index=fault["pre_last_index"],
                            expected_on_apply_index=expected_index, log=log)
            fault["armed_unix_ns"] = time.time_ns()
            injected = cluster.admin(victim, "fault", fault_kind)
            assert injected["ok"], injected
            return fault

        def check_baseline(fault):
            digest = check(fault["baseline_operation"])
            states = {index: cluster.debug(index, fault["baseline_operation"])
                      for index in range(3)}
            assert all(state["receipt"] == fault["baseline_receipt"]
                       for state in states.values()), (fault, states)
            return digest

        def recover(fault):
            victim = fault["victim"]
            assert cluster.start_counts[victim] == fault["start_index"]
            fatal_at_unix_ns = fault["armed_unix_ns"]
            deadline = time.monotonic() + 20
            observed = None
            while time.monotonic() < deadline:
                for line_number, line in enumerate(
                        fault["log"].read_text(errors="replace").splitlines(), 1):
                    marker = f"since index={fault['expected_index']}, {fault['expected_detail']}"
                    if ("CYCLE_BUSINESS_RAFT_ERROR {type=StateMachineError, error_code=10002"
                            in line and marker in line):
                        observed = (line_number, line)
                        fatal_at_unix_ns = time.time_ns()
                        break
                if observed is not None:
                    break
                time.sleep(0.05)
            assert observed is not None, (
                "missing new, case-specific fatal before restart", fault,
                fault["log"].read_text(errors="replace"))
            assert fatal_at_unix_ns > fault["armed_unix_ns"]
            fault["fatal_log_line"] = observed[0]
            old_pid = cluster.processes[victim].pid
            cluster.observe("store_fault_observed", case=fault["case"], victim=victim,
                            fault_kind=fault["fault_kind"],
                            expected_on_apply_index=fault["expected_index"],
                            fatal_type="StateMachineError", start_index=fault["start_index"],
                            log=fault["log"], log_line=observed[0],
                            observed_unix_ns=fatal_at_unix_ns, raw_line=observed[1])
            cluster.kill(victim)
            assert cluster.processes[victim].returncode == -9
            cluster.start(victim)
            new_index = cluster.start_counts[victim]
            new_log = root / "logs" / f"replica-{victim}-start-{new_index}.log"
            assert new_index == fault["start_index"] + 1
            cluster.observe("store_fault_restarted", case=fault["case"], victim=victim,
                            old_pid=old_pid, old_returncode=-9,
                            old_start=fault["start_index"], new_start=new_index,
                            new_pid=cluster.processes[victim].pid, new_log=new_log,
                            fatal_log=fault["log"], fatal_log_line=observed[0])
            return observed

        def replay_commit(case, operation_id, lookup_response, when,
                          original, request_path=None):
            replay = lookup_commit(leader, operation_id, lookup_response, when,
                                   request_path=request_path)
            assert replay["receipt"] == original["receipt"], (case, original, replay)
            assert replay["receiptReplayed"] is True, (case, replay)
            cluster.observe("store_fault_same_receipt_replayed", case=case,
                            operation=operation_id,
                            apply_index=replay["receipt"]["applyIndex"],
                            lease_id=replay["receipt"]["leaseId"],
                            receipt_digest=replay["receipt"]["receiptDigest"])
            return replay

        def pass_case(fault, digest, next_command):
            cluster.observe("PASS", case=fault["case"], victim=fault["victim"],
                            fault_kind=fault["fault_kind"],
                            expected_on_apply_index=fault["expected_index"],
                            fatal_type="StateMachineError", log=fault["log"],
                            fatal_log_line=fault["fatal_log_line"],
                            next_command=next_command, all_replica_digest=digest)

        leader, _ = cluster.start_all()
        cluster.set_clocks(now)
        followers = [index for index in range(3) if index != leader]
        first = lookup_ok(leader, "first-write")
        lookup_commit(leader, "first-write", first, now)
        first_receipt = check("first-write")
        cluster.observe("CHECK", case="baseline_final_receipt", digest=first_receipt)

        victim = followers[0]
        write_fault = prepare_fault(
            "storage_write_error_fatal_then_replay", victim, "write",
            "lookup storage failure: injected Store fault: RocksDB Write failed",
            "first-write")
        failing_lookup = lookup_ok(leader, "write-failure")
        recover(write_fault)
        replayed_write = lookup_ok(
            leader, "write-failure", "write-failure-same-token-after-restart")
        assert replayed_write["token"] == failing_lookup["token"]
        assert replayed_write["payload"] == failing_lookup["payload"]
        check_baseline(write_fault)
        write_digest = check("write-failure", require_final=False)
        pass_case(write_fault, write_digest, "same_lookup_token_replayed")
        passed += 1

        victim = followers[1]
        read_fault = prepare_fault(
            "post_write_readmeta_error_recovers_without_reissue", victim, "read_meta",
            "read business applied identity: injected Store fault: ReadMeta after successful Write",
            "first-write")
        failing_read = lookup_ok(leader, "read-meta-after-write")
        recover(read_fault)
        replayed_read = lookup_ok(
            leader, "read-meta-after-write", "read-meta-same-token-after-restart")
        assert replayed_read["token"] == failing_read["token"]
        first_read_receipt = lookup_commit(
            leader, "read-meta-after-write", replayed_read, now)
        replay_commit(read_fault["case"], "read-meta-after-write", replayed_read,
                      now, first_read_receipt)
        check_baseline(read_fault)
        read_digest = check("read-meta-after-write")
        pass_case(read_fault, read_digest, "same_commit_receipt_replayed")
        passed += 1

        derive_path = copy.deepcopy(path)
        derive_path["pages"][1]["pageHash"] = b64(b"post-persist-derived-leaf")
        derived_lookup = lookup_ok(leader, "derived-link", request_path=derive_path)
        victim = followers[0]
        link_fault = prepare_fault(
            "post_persist_link_failure_rollback_then_replay", victim, "derive_link",
            "commit storage failure: injected post-persist derived Link failure",
            "first-write")
        derived_receipt = lookup_commit(
            leader, "derived-link", derived_lookup, now, request_path=derive_path)
        assert integer(derived_receipt["receipt"]["applyIndex"]) == link_fault["expected_index"]
        recover(link_fault)
        replay_commit(link_fault["case"], "derived-link", derived_lookup, now,
                      derived_receipt, request_path=derive_path)
        check_baseline(link_fault)
        derived_link_digest = check("derived-link")
        pass_case(link_fault, derived_link_digest, "same_commit_receipt_replayed")
        passed += 1

        gc_time = now + 1500000
        cluster.set_clocks(gc_time)
        victim = followers[0]
        gc_fault = prepare_fault(
            "gc_storage_error_fatal_then_replay", victim, "write",
            "GC storage failure: injected Store fault: RocksDB Write failed",
            "derived-link")
        gc = cluster.admin(leader, "gc", now_ms=gc_time, drop_fence=False)
        assert gc["ok"], gc
        recover(gc_fault)
        replayed_gc = cluster.admin(
            leader, "gc", operation_id="derived-link",
            now_ms=gc_time, drop_fence=False)
        assert replayed_gc["responsePayload"] == gc["responsePayload"]
        lookup_ok(leader, "next-after-gc-recovery", request_path=derive_path)
        gc_digest = check("next-after-gc-recovery", require_final=False)
        pass_case(gc_fault, gc_digest, gc["responsePayload"])
        passed += 1

        prune_lookup = lookup_ok(leader, "derive-prune", request_path=derive_path)
        lookup_commit(leader, "derive-prune", prune_lookup, gc_time,
                      request_path=derive_path)
        prune_time = gc_time + 900000
        cluster.set_clocks(prune_time)
        prune_fault = prepare_fault(
            "post_persist_prune_failure_rollback_then_replay", victim, "derive_prune",
            "GC storage failure: injected post-persist derived PruneLeaf failure",
            "derive-prune")
        gc_derived = cluster.admin(leader, "gc", now_ms=prune_time,
                                   drop_fence=False)
        assert gc_derived["ok"], gc_derived
        recover(prune_fault)
        replayed_prune_gc = cluster.admin(
            leader, "gc", operation_id="derive-prune",
            now_ms=prune_time, drop_fence=False)
        assert replayed_prune_gc["responsePayload"] == gc_derived["responsePayload"]
        lookup_ok(leader, "next-after-derived-prune", request_path=derive_path)
        prune_digest = check("next-after-derived-prune", require_final=False)
        pass_case(prune_fault, prune_digest, gc_derived["responsePayload"])
        passed += 1
    except Exception:
        failed += 1
        traceback.print_exc()
    finally:
        cluster.cleanup()
    print(f"SUMMARY PASS={passed} SKIP=0 FAIL={failed} TOTAL=5")
    print(f"EVIDENCE_ROOT={root}")
    return 0 if failed == 0 and passed == 5 else 1


if __name__ == "__main__":
    sys.exit(main())
