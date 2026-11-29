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

        def wait_fault(index):
            deadline = time.monotonic() + 20
            log = root / "logs" / f"replica-{index}-start-1.log"
            while time.monotonic() < deadline:
                text = log.read_text(errors="replace")
                if "CYCLE_BUSINESS_RAFT_ERROR" in text:
                    cluster.observe("store_fault_observed", replica=index, log=log)
                    return text
                time.sleep(0.05)
            raise AssertionError(f"expected fatal state on follower {index}")

        def recover(index):
            wait_fault(index)
            cluster.kill(index)
            cluster.start(index)

        def check(operation_id):
            states = cluster.wait_debug(operation_id)
            digests = {state["canonical_state_digest"] for state in states.values()}
            assert len(digests) == 1, {i: s["canonical_state_digest"]
                                        for i, s in states.items()}
            assert all(state["canonical_state_ok"] for state in states.values())
            assert len({json.dumps(state["fence"], sort_keys=True)
                        for state in states.values()}) == 1
            return next(iter(digests))

        leader, _ = cluster.start_all()
        cluster.set_clocks(now)
        followers = [index for index in range(3) if index != leader]
        first = lookup_ok(leader, "first-write")
        lookup_commit(leader, "first-write", first, now)
        first_receipt = check("first-write")
        cluster.observe("CHECK", case="baseline_final_receipt", digest=first_receipt)

        victim = followers[0]
        injected = cluster.admin(victim, "fault", "write")
        assert injected["ok"], injected
        failing_lookup = lookup_ok(leader, "write-failure")
        recover(victim)
        after_write = lookup_ok(leader, "next-after-write-failure")
        write_receipt = lookup_commit(leader, "next-after-write-failure", after_write, now)
        assert integer(write_receipt["receipt"]["applyIndex"]) > 0
        write_digest = check("next-after-write-failure")
        assert failing_lookup["result"] == RESULT["ok"]
        victim_state = cluster.debug(victim, "write-failure")
        assert victim_state["token"]["found"] is True
        cluster.observe("PASS", case="storage_write_error_fatal_then_replay",
                        victim=victim, next_command=RESULT["ok"],
                        all_replica_digest=write_digest)
        passed += 1

        victim = followers[1]
        injected = cluster.admin(victim, "fault", "read_meta")
        assert injected["ok"], injected
        lookup_ok(leader, "read-meta-after-write")
        recover(victim)
        lookup_ok(leader, "next-after-read-meta-failure")
        read_digest = check("next-after-read-meta-failure")
        cluster.observe("PASS", case="post_write_readmeta_error_recovers_without_reissue",
                        victim=victim, next_command=RESULT["ok"],
                        all_replica_digest=read_digest)
        passed += 1

        derive_path = copy.deepcopy(path)
        derive_path["pages"][1]["pageHash"] = b64(b"post-persist-derived-leaf")
        derived_lookup = lookup_ok(leader, "derived-link", request_path=derive_path)
        victim = followers[0]
        injected = cluster.admin(victim, "fault", "derive_link")
        assert injected["ok"], injected
        derived_receipt = lookup_commit(
            leader, "derived-link", derived_lookup, now, request_path=derive_path)
        assert derived_receipt["receipt"]["logicalCommitApplied"] is True
        recover(victim)
        lookup_ok(leader, "next-after-derived-link", request_path=derive_path)
        derived_link_digest = check("next-after-derived-link")
        cluster.observe("PASS", case="post_persist_link_failure_rollback_then_replay",
                        victim=victim, next_command=RESULT["ok"],
                        all_replica_digest=derived_link_digest)
        passed += 1

        gc_time = now + 1500000
        cluster.set_clocks(gc_time)
        victim = followers[0]
        injected = cluster.admin(victim, "fault", "write")
        assert injected["ok"], injected
        gc = cluster.admin(leader, "gc", now_ms=gc_time, drop_fence=False)
        assert gc["ok"], gc
        recover(victim)
        lookup_ok(leader, "next-after-gc-recovery")
        gc_digest = check("next-after-gc-recovery")
        cluster.observe("PASS", case="gc_storage_error_fatal_then_replay",
                        victim=victim, gc=gc["responsePayload"],
                        all_replica_digest=gc_digest)
        passed += 1

        prune_lookup = lookup_ok(leader, "derive-prune", request_path=derive_path)
        lookup_commit(leader, "derive-prune", prune_lookup, gc_time,
                      request_path=derive_path)
        prune_time = gc_time + 900000
        cluster.set_clocks(prune_time)
        injected = cluster.admin(victim, "fault", "derive_prune")
        assert injected["ok"], injected
        gc_derived = cluster.admin(leader, "gc", now_ms=prune_time,
                                   drop_fence=False)
        assert gc_derived["ok"], gc_derived
        recover(victim)
        lookup_ok(leader, "next-after-derived-prune", request_path=derive_path)
        prune_digest = check("next-after-derived-prune")
        cluster.observe("PASS", case="post_persist_prune_failure_rollback_then_replay",
                        victim=victim, gc=gc_derived["responsePayload"],
                        all_replica_digest=prune_digest)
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
