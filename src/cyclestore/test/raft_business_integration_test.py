#!/usr/bin/env python3
"""Six real-process business scenarios against the generated CycleStore RPC."""

import base64
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from raft_integration_test import Cluster, integer


RESULT = {
    "create": "ROOT_CYCLE_CREATED",
    "renewed": "RENEWED",
    "ok": "OK",
    "unavailable": "UNAVAILABLE",
    "op_conflict": "OPERATION_ID_CONFLICT",
    "stale": "STALE_LOOKUP_TOKEN",
    "invalid": "INVALID_EVIDENCE",
}


def b64(value):
    return base64.b64encode(value).decode()


class BusinessCluster(Cluster):
    def __init__(self, binary, scenario, snapshot_evidence_binary=None):
        super().__init__(binary, scenario)
        self.snapshot_evidence_binary = (
            snapshot_evidence_binary or Path(self.binary).with_name("raft_snapshot_evidence"))

    def start(self, index):
        data = self.root / f"replica-{index}"
        data.mkdir(parents=True, exist_ok=True)
        self.start_counts[index] += 1
        log_path = (self.root / "logs" /
                    f"replica-{index}-start-{self.start_counts[index]}.log")
        log = log_path.open("ab", buffering=0)
        command = [
            "nice", "-n", "10", self.binary,
            "--mode=serve", "--business=true", f"--port={self.ports[index]}",
            f"--peer={self.peers[index]}", f"--conf={self.conf}",
            f"--data_path={data}", "--group=CycleStoreS3Business",
            "--enable_test_clock=true", "--initial_test_now_ms=1000000",
            "--election_timeout_ms=500", "--catchup_timeout_ms=3000",
        ]
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            env={**os.environ, "HISTFILE": "/dev/null"})
        self.processes[index] = process
        self.observe("business_process_start", replica=index, pid=process.pid,
                     log=log_path, command=command)

    def record_call(self, command, started, completed):
        record = {
            "time_unix_ms": int(started * 1000), "scenario": self.root.name,
            "command": command, "returncode": completed.returncode,
            "stdout": completed.stdout, "stderr": completed.stderr,
        }
        with self.command_log.open("a") as output:
            output.write(json.dumps(record, sort_keys=True) + "\n")
        if completed.returncode != 0:
            raise AssertionError(f"client command failed: {record}")
        try:
            return json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise AssertionError(f"invalid client JSON: {record}") from error

    def admin(self, index, operation, operation_id="", now_ms=0, drop_fence=False):
        command = [
            self.binary, "--mode=client", f"--address={self.addrs[index]}",
            f"--operation={operation}", f"--payload={operation_id}",
            f"--now_ms={now_ms}", f"--drop_fence={'true' if drop_fence else 'false'}",
            "--scope=s3-test", "--domain=s3-test-domain",
            "--family_root_hash=root-hash", "--timeout_ms=8000",
            "--rpc_timeout_ms=15000",
        ]
        if operation == "snapshot" and os.environ.get("CYCLESTORE_GDB_BACKTRACE") == "1":
            debug_log_path = (self.root / "logs" /
                              f"replica-{index}-snapshot-gdb.log")
            with debug_log_path.open("wb") as debug_log:
                debugger = subprocess.Popen(
                    ["gdb", "-q", "-batch", "-p", str(self.processes[index].pid),
                     "-ex", "continue", "-ex", "thread apply all bt 16"],
                    stdout=debug_log, stderr=debug_log)
                self.observe("snapshot_debugger_attached", replica=index,
                             debugger_pid=debugger.pid, log=debug_log_path)
        started = time.time()
        completed = subprocess.run(command, text=True, capture_output=True, timeout=20)
        response = self.record_call(command, started, completed)
        self.observe("business_admin", replica=index, operation=operation,
                     response=completed.stdout.strip())
        return response

    def debug(self, index, operation_id):
        response = self.admin(index, "debug", operation_id)
        if not response.get("ok"):
            raise AssertionError(response)
        return json.loads(response["debugState"])

    def business(self, index, operation, request, name):
        request_dir = self.root / "requests"
        request_dir.mkdir(exist_ok=True)
        request_path = request_dir / f"{name}.json"
        request_path.write_text(json.dumps(request, sort_keys=True))
        command = [
            self.binary, f"--mode={operation}", f"--address={self.addrs[index]}",
            f"--request_file={request_path}", "--rpc_timeout_ms=15000",
        ]
        started = time.time()
        completed = subprocess.run(command, text=True, capture_output=True, timeout=20)
        response = self.record_call(command, started, completed)
        self.observe("business_rpc", replica=index, operation=operation,
                     name=name, response=completed.stdout.strip())
        return response

    def verify_actual_snapshot_identity(self, index):
        snapshot_root = self.root / f"replica-{index}" / "snapshot"
        snapshots = sorted(snapshot_root.glob("snapshot_[0-9]*"))
        assert snapshots, f"no completed snapshot directory under {snapshot_root}"
        for snapshot in snapshots:
            command = [str(self.snapshot_evidence_binary), str(snapshot)]
            started = time.time()
            completed = subprocess.run(command, text=True, capture_output=True, timeout=20)
            with self.command_log.open("a") as output:
                output.write(json.dumps({
                    "time_unix_ms": int(started * 1000), "scenario": self.root.name,
                    "command": command, "returncode": completed.returncode,
                    "stdout": completed.stdout, "stderr": completed.stderr,
                }, sort_keys=True) + "\n")
            self.observe("actual_snapshot_identity", replica=index,
                         snapshot=snapshot, response=completed.stdout.strip())
            assert completed.returncode == 0, completed.stderr

    def set_clocks(self, now_ms, indexes=(0, 1, 2)):
        for index in indexes:
            if self.processes[index] is not None and self.processes[index].poll() is None:
                response = self.admin(index, "clock", now_ms=now_ms)
                assert response["ok"], response

    def wait_debug(self, operation_id, indexes=(0, 1, 2), timeout=30,
                   require_snapshot_load=None):
        deadline = time.monotonic() + timeout
        latest = None
        while time.monotonic() < deadline:
            try:
                latest = {index: self.debug(index, operation_id) for index in indexes}
                ok = True
                for state in latest.values():
                    if not state["invariants"] or not state["canonical_state_ok"]:
                        ok = False
                    if not state["token"].get("found", False):
                        ok = False
                if require_snapshot_load is not None:
                    if integer(latest[require_snapshot_load]["snapshot_loads"]) < 1:
                        ok = False
                if ok and len({json.dumps(state["token"], sort_keys=True)
                               for state in latest.values()}) == 1:
                    ok = len({json.dumps(state["receipt"], sort_keys=True)
                              for state in latest.values()}) == 1
                if ok and len({json.dumps(state["meta"], sort_keys=True)
                               for state in latest.values()}) == 1:
                    if len({json.dumps(state["fence"], sort_keys=True)
                            for state in latest.values()}) != 1:
                        ok = False
                if ok:
                    self.observe("business_debug_match", operation=operation_id,
                                 replicas=list(indexes))
                    return latest
            except (AssertionError, subprocess.TimeoutExpired):
                pass
            time.sleep(0.1)
        raise AssertionError(f"business debug mismatch {operation_id}: {latest}")

    def wait_not_leader(self, index, timeout=20):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.status(index).get("nodeState") != "LEADER":
                return
            time.sleep(0.1)
        raise AssertionError(f"peer {index} remained leader")


def main():
    import argparse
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
        leader, _ = cluster.start_all()
        t0 = 1000000
        cluster.set_clocks(t0)
        family = {"scopeId": "s3-test", "cacheDomainId": "s3-test-domain",
                  "familyRootHash": b64(b"root-hash")}
        path = {
            "pages": [
                {"pageHash": b64(b"root-hash"), "depth": 0,
                 "physicalEvidenceDigest": b64(b"physical-root-still-present")},
                {"pageHash": b64(b"child-page-hash"), "depth": 1,
                 "physicalEvidenceDigest": b64(b"physical-child-still-present")},
            ]
        }

        def lookup_request(operation_id):
            return {"family": family, "operationId": operation_id,
                    "path": copy.deepcopy(path), "requestedTtl": "TTL_5M"}

        def commit_request(lookup, now_ms, request_path=None):
            return {"token": copy.deepcopy(lookup["token"]),
                    "path": copy.deepcopy(path if request_path is None else request_path),
                    "prefillCompletedAtMs": str(now_ms)}

        # The committed first leader no-op must be sufficient for a real
        # business snapshot before any lookup or commit is proposed.
        snapshot_root = cluster.root / f"replica-{leader}" / "snapshot"
        first_noop_snapshot = None
        for _ in range(100):
            saved_noop = cluster.admin(leader, "snapshot", "first-noop")
            assert saved_noop["ok"], saved_noop
            snapshots = sorted(snapshot_root.glob("snapshot_[0-9]*"))
            if snapshots:
                first_noop_snapshot = snapshots[-1]
                break
            time.sleep(0.05)
        assert first_noop_snapshot is not None, "first no-op produced no snapshot"
        cluster.verify_actual_snapshot_identity(leader)
        cluster.observe("CHECK", case="first_noop_snapshot_before_business",
                        snapshot=str(first_noop_snapshot))

        missing_ttl_request = lookup_request("missing-ttl")
        missing_ttl_request.pop("requestedTtl")
        missing_ttl = cluster.business(
            leader, "lookup", missing_ttl_request, "missing-ttl-lookup")
        assert missing_ttl["result"] == RESULT["invalid"]
        assert not missing_ttl.get("token", {}).get("canonicalPayload")

        duplicate_request = lookup_request("duplicate-unique-key")
        duplicate_request["path"]["pages"].append({
            "pageHash": b64(b"child-page-hash"), "depth": 2,
            "physicalEvidenceDigest": b64(b"physical-child-still-present"),
        })
        duplicate = cluster.business(
            leader, "lookup", duplicate_request, "duplicate-unique-key-lookup")
        assert duplicate["result"] == RESULT["invalid"]
        assert not duplicate.get("token", {}).get("canonicalPayload")
        cluster.observe("PASS", case="business_invalid_lookup_command_boundaries",
                        first_noop_snapshot=True, missing_ttl=RESULT["invalid"],
                        duplicate_unique_key=RESULT["invalid"])
        passed += 1

        cold_lookup = cluster.business(leader, "lookup", lookup_request("cold"), "cold-lookup")
        assert cold_lookup["result"] == RESULT["ok"]
        assert cold_lookup["payload"]["requestedTtl"] == "TTL_5M"
        assert cold_lookup["payload"]["intent"] == "CREATE_NEXT_ROOT"
        assert integer(cold_lookup["payload"]["aliveDepth"], -1) == -1
        assert cold_lookup["payload"]["readRootGeneration"] == "0"
        assert cold_lookup["noReplication"] is False and cold_lookup["shadowOnly"] is True
        cold_commit = cluster.business(
            leader, "commit", commit_request(cold_lookup, t0), "cold-commit")
        cold_receipt = cold_commit["receipt"]
        assert cold_receipt["outcome"] == RESULT["create"]
        assert cold_receipt["logicalCommitApplied"] is True
        assert cold_receipt["rootGeneration"] == "1"
        assert cold_receipt["newNodeCount"] == 2
        assert cold_receipt["billingEligibleForNewCycle"] is True
        assert cold_commit["noReplication"] is False

        cold_replay = cluster.business(
            leader, "commit", commit_request(cold_lookup, t0), "cold-commit-replay")
        assert cold_replay["receipt"] == cold_receipt
        assert cold_replay["receiptReplayed"] is True
        positive_only_fence = cluster.wait_debug("cold")[leader]["fence"]
        assert positive_only_fence["receipt_barrier_highwater_ms"] == t0 + 300000
        cluster.observe("CHECK", case="positive_only_receipt_barrier",
                        accepted_at_ms=t0,
                        receipt_barrier=positive_only_fence["receipt_barrier_highwater_ms"])

        malformed_lookup = cluster.business(
            leader, "lookup", lookup_request("malformed-full-no-final"),
            "malformed-full-no-final-lookup")
        malformed_request = commit_request(malformed_lookup, t0)
        malformed_request["path"]["pages"] = []
        for attempt in ("initial", "retry"):
            invalid = cluster.business(
                leader, "commit", malformed_request,
                f"malformed-full-no-final-{attempt}")
            assert invalid["transportError"] == "INVALID_EVIDENCE"
            assert not invalid.get("evidenceFallbackRequired", False)
            assert "receipt" not in invalid
        cluster.observe("CHECK", case="malformed_full_commit_is_deterministic",
                        initial="INVALID_EVIDENCE", retry="INVALID_EVIDENCE",
                        fabricated_receipts=0)

        cluster.set_clocks(t0 + 1000)
        renew_lookup = cluster.business(leader, "lookup", lookup_request("renew"), "renew-lookup")
        assert renew_lookup["payload"]["intent"] == "RENEW_OR_EXTEND"
        assert renew_lookup["payload"]["readRootGeneration"] == "1"
        renew_commit = cluster.business(
            leader, "commit", commit_request(renew_lookup, t0 + 1000), "renew-commit")
        assert renew_commit["receipt"]["outcome"] == RESULT["renewed"]
        assert renew_commit["receipt"]["newNodeCount"] == 0
        assert renew_commit["receipt"]["billingEligibleForNewCycle"] is False

        wrong_path = copy.deepcopy(path)
        wrong_path["pages"][1]["pageHash"] = b64(b"wrong-page-hash")
        wrong = cluster.business(
            leader, "commit", commit_request(cold_lookup, t0 + 1000, wrong_path),
            "cold-wrong-path")
        assert wrong["receipt"]["outcome"] == RESULT["op_conflict"]
        assert wrong["receipt"]["logicalCommitApplied"] is False
        original_after_wrong = cluster.business(
            leader, "commit", commit_request(cold_lookup, t0),
            "cold-original-after-wrong-path")
        assert original_after_wrong["receipt"] == cold_receipt
        cluster.observe("PASS", case="same_operation_receipt_and_input_fencing",
                        replayed=True, wrong_path=RESULT["op_conflict"])
        passed += 1

        cluster.set_clocks(t0 + 200000)
        negative_lookup = cluster.business(
            leader, "lookup", lookup_request("negative-restart"),
            "negative-restart-lookup")
        cluster.set_clocks(t0 + 320001)
        negative_commit = cluster.business(
            leader, "commit", commit_request(negative_lookup, t0 + 200000),
            "negative-restart-commit")
        assert negative_commit["receipt"]["outcome"] == "EXPIRED"
        assert negative_commit["receipt"]["logicalCommitApplied"] is False
        assert negative_commit["transportError"] == "RESULT_UNSPECIFIED"
        negative_apply_index = negative_commit["receipt"]["applyIndex"]
        negative_fence = cluster.wait_debug("negative-restart")[leader]["fence"]
        assert negative_fence["receipt_barrier_highwater_ms"] == t0 + 620001
        cluster.observe("CHECK", case="persisted_negative_final_receipt",
                        outcome="EXPIRED", apply_index=negative_apply_index,
                        receipt_barrier=negative_fence["receipt_barrier_highwater_ms"])

        cluster.set_clocks(t0 + 400000)
        next_lookup = cluster.business(
            leader, "lookup", lookup_request("next-cycle"), "next-cycle-lookup")
        assert next_lookup["payload"]["intent"] == "CREATE_NEXT_ROOT"
        assert next_lookup["payload"]["readRootGeneration"] == "1"
        assert integer(next_lookup["payload"]["readRootExpireAtMs"]) < t0 + 400000
        next_commit = cluster.business(
            leader, "commit", commit_request(next_lookup, t0 + 400000),
            "next-cycle-commit")
        assert next_commit["receipt"]["outcome"] == RESULT["create"]
        assert next_commit["receipt"]["rootGeneration"] == "2"
        assert next_commit["receipt"]["newNodeCount"] == 0
        assert next_lookup["token"]["canonicalPayload"] != cold_lookup["token"]["canonicalPayload"]
        assert next_commit["receipt"]["pathDigest"] == cold_receipt["pathDigest"]
        cluster.observe("PASS", case="cold_renew_and_logical_expiry_new_root",
                        physical_evidence="unchanged", generation_before=1,
                        generation_after=2, renewed=True)
        passed += 1

        clock_unknown_lookup = cluster.business(
            leader, "lookup", lookup_request("clock-unknown"),
            "clock-unknown-lookup")
        cluster.set_clocks(t0 + 300000)
        unknown = cluster.business(
            leader, "commit", commit_request(clock_unknown_lookup, t0 + 400000),
            "clock-unknown-commit")
        assert unknown["transportError"] == RESULT["unavailable"]
        assert "receipt" not in unknown
        cluster.set_clocks(t0 + 400000)
        resolved = cluster.business(
            leader, "commit", commit_request(clock_unknown_lookup, t0 + 400000),
            "clock-resolved-final-commit")
        assert resolved["transportError"] == "RESULT_UNSPECIFIED"
        assert resolved["receipt"]["rootGeneration"] == "2"
        assert resolved["receipt"]["logicalCommitApplied"] is True
        cluster.observe("CHECK", case="final_receipt_exclusivity",
                        unknown_has_receipt=False, final_has_receipt=True)
        old = leader
        old_status = cluster.status(old)
        cluster.pause(old)
        leader, new_status = cluster.wait_leader(exclude=(old,))
        assert integer(new_status["term"]) > integer(old_status["term"])
        failover_lookup = cluster.business(
            leader, "lookup", lookup_request("next-cycle"), "next-cycle-after-failover-lookup")
        assert failover_lookup["token"] == next_lookup["token"]
        assert failover_lookup["payload"] == next_lookup["payload"]
        failover_commit = cluster.business(
            leader, "commit", commit_request(next_lookup, t0 + 400000),
            "next-cycle-after-failover-commit")
        assert failover_commit["receipt"] == next_commit["receipt"]
        assert failover_commit["receiptReplayed"] is True
        cluster.resume(old)
        cluster.wait_not_leader(old)
        old_lookup = cluster.business(
            old, "lookup", lookup_request("next-cycle"), "old-leader-lookup-unavailable")
        assert old_lookup["result"] == RESULT["unavailable"]
        assert "token" not in old_lookup or old_lookup["token"]["canonicalPayload"] == ""
        old_commit = cluster.business(
            old, "commit", commit_request(next_lookup, t0 + 400000),
            "old-leader-commit-unavailable")
        assert old_commit["transportError"] == RESULT["unavailable"]
        assert "receipt" not in old_commit
        cluster.wait_debug("next-cycle")
        cluster.observe("PASS", case="business_failover_original_receipts",
                        old_term=integer(old_status["term"]),
                        new_term=integer(new_status["term"]),
                        old_read_write="UNAVAILABLE", token_unchanged=True)
        passed += 1

        concurrent_request = lookup_request("concurrent-first")
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(cluster.business, leader, "lookup",
                                       concurrent_request, f"concurrent-first-{index}")
                       for index in range(8)]
            concurrent_results = [future.result() for future in futures]
        assert all(result["result"] == RESULT["ok"] for result in concurrent_results)
        canonical_tokens = {result["token"]["canonicalPayload"]
                            for result in concurrent_results}
        assert len(canonical_tokens) == 1
        assert all(result["payload"]["requestedTtl"] == "TTL_5M"
                   for result in concurrent_results)
        concurrent_debug = cluster.wait_debug("concurrent-first")
        applied_positions = {integer(state["meta"]["last_applied_index"])
                             for state in concurrent_debug.values()}
        # wait_debug has already required one equal durable position, token,
        # receipt, fence and canonical metadata projection on every replica.
        assert all(position > 0 for position in applied_positions)
        cluster.observe("CHECK", case="concurrent_first_apply_boundaries",
                        successful_responses=len(concurrent_results),
                        canonical_tokens=len(canonical_tokens),
                        last_applied_indices=sorted(applied_positions))
        with ThreadPoolExecutor(max_workers=1) as executor:
            during_write = executor.submit(
                cluster.business, leader, "lookup",
                lookup_request("save-concurrent"), "save-concurrent-lookup")
            saved = cluster.admin(leader, "snapshot", "next-cycle")
            during_result = during_write.result()
        assert saved["ok"], saved
        cluster.verify_actual_snapshot_identity(leader)
        assert during_result["result"] == RESULT["ok"]
        concurrent_commit = cluster.business(
            leader, "commit", commit_request(during_result, t0 + 400000),
            "save-concurrent-commit")
        assert concurrent_commit["receipt"]["logicalCommitApplied"] is True
        concurrent_committed = cluster.wait_debug("save-concurrent")
        assert all(state["receipt"]["found"] for state in concurrent_committed.values())
        cluster.observe("CHECK", case="snapshot_concurrent_write_binding",
                        immediate_snapshot=True, concurrent_write=RESULT["ok"])
        follower = next(index for index in range(3) if index != leader)
        cluster.kill(follower)
        data = cluster.root / f"replica-{follower}"
        shutil.rmtree(data)
        cluster.observe("business_follower_data_cleared", replica=follower, path=data)
        cluster.set_clocks(t0 + 401000, indexes=tuple(i for i in range(3) if i != follower))
        post_lookup = cluster.business(
            leader, "lookup", lookup_request("post-snapshot"), "post-snapshot-lookup")
        post_commit = cluster.business(
            leader, "commit", commit_request(post_lookup, t0 + 401000),
            "post-snapshot-commit")
        assert post_commit["receipt"]["logicalCommitApplied"] is True
        # braft keeps the last-but-one snapshot's logs for followers. A second
        # snapshot makes entries through the first snapshot unavailable to the
        # restarted empty peer, forcing InstallSnapshot rather than replaying
        # the retained prefix from index 1.
        saved_again = cluster.admin(leader, "snapshot", "next-cycle")
        assert saved_again["ok"], saved_again
        cluster.verify_actual_snapshot_identity(leader)
        cluster.set_clocks(t0 + 402000, indexes=tuple(i for i in range(3) if i != follower))
        tail_lookup = cluster.business(
            leader, "lookup", lookup_request("after-second-snapshot"),
            "after-second-snapshot-lookup")
        tail_commit = cluster.business(
            leader, "commit", commit_request(tail_lookup, t0 + 402000),
            "after-second-snapshot-commit")
        assert tail_commit["receipt"]["logicalCommitApplied"] is True
        cluster.start(follower)
        before_tail = cluster.wait_debug("next-cycle", require_snapshot_load=follower)
        after_tail = cluster.wait_debug("post-snapshot", require_snapshot_load=follower)
        assert before_tail[follower]["snapshot_loads"] >= 1
        assert after_tail[follower]["meta"] == after_tail[leader]["meta"]
        second_tail = cluster.wait_debug("after-second-snapshot", require_snapshot_load=follower)
        assert second_tail[follower]["receipt"]["logical_commit_applied"] is True
        assert second_tail[leader]["receipt"]["lease_expire_at_ms"] == t0 + 702000
        expected_fence = after_tail[leader]["fence"]
        assert expected_fence["root_expire_at_highwater_ms"] == t0 + 702000
        assert expected_fence["current_root_generation"] == 2
        assert expected_fence["current_root_locked_ttl"] == 1
        assert expected_fence["current_root_locked_ttl_ms"] == 300000
        assert expected_fence["prune_barrier_highwater_ms"] == t0 + 822000
        assert expected_fence["token_barrier_highwater_ms"] == t0 + 822000
        assert expected_fence["receipt_barrier_highwater_ms"] == t0 + 702000
        negative_restored = cluster.wait_debug(
            "negative-restart", require_snapshot_load=follower)
        assert all(state["receipt"]["outcome"] == 11 and
                   integer(state["receipt"]["apply_index"]) == integer(negative_apply_index)
                   for state in negative_restored.values())
        assert after_tail[leader]["receipt"]["lease_expire_at_ms"] == t0 + 701000
        follower_log = "\n".join(path.read_text(errors="replace")
                                 for path in (cluster.root / "logs").glob(
                                     f"replica-{follower}-start-*.log"))
        assert "InstallSnapshotRequest" in follower_log
        assert "CYCLE_BUSINESS_SNAPSHOT_LOAD" in follower_log
        cluster.observe("PASS", case="business_snapshot_token_receipt_fence_recovery",
                        follower=follower, snapshot_loads=before_tail[follower]["snapshot_loads"],
                        token_equal=True, receipt_equal=True,
                        fence_highwater=expected_fence["root_expire_at_highwater_ms"],
                        log_tail_replayed=True)
        passed += 1

        gc_time = t0 + 1500000
        cluster.set_clocks(gc_time)
        gc = cluster.admin(leader, "gc", now_ms=gc_time, drop_fence=True)
        assert gc["ok"], gc
        assert "GC:23:fence_dropped" in gc["debugState"]
        incarnation_lookup = cluster.business(
            leader, "lookup", lookup_request("after-incarnation"),
            "after-incarnation-lookup")
        assert incarnation_lookup["payload"]["familyIncarnation"] == "2"
        stale = cluster.business(
            leader, "commit", commit_request(next_lookup, gc_time),
            "old-token-after-incarnation")
        assert stale["receipt"]["outcome"] == RESULT["stale"]
        assert stale["receipt"]["logicalCommitApplied"] is False
        hour_request = lookup_request("ttl-hour")
        hour_request["requestedTtl"] = "TTL_1H"
        hour_lookup = cluster.business(
            leader, "lookup", hour_request, "ttl-hour-lookup")
        assert hour_lookup["payload"]["requestedTtl"] == "TTL_1H"
        hour_commit = cluster.business(
            leader, "commit", commit_request(hour_lookup, gc_time), "ttl-hour-commit")
        assert hour_commit["receipt"]["outcome"] == RESULT["create"]
        assert hour_commit["receipt"]["lockedTtl"] == "TTL_1H"
        assert integer(hour_commit["receipt"]["leaseExpireAtMs"]) == gc_time + 3600000
        cluster.observe("PASS", case="fence_drop_incarnation_stale_token",
                        family_incarnation=2, gc="FenceDropped",
                        old_token=RESULT["stale"])
        passed += 1
    except Exception:
        failed += 1
        traceback.print_exc()
    finally:
        cluster.cleanup()
    print(f"SUMMARY PASS={passed} SKIP=0 FAIL={failed} TOTAL=6")
    print(f"EVIDENCE_ROOT={root}")
    return 0 if failed == 0 and passed == 6 else 1


if __name__ == "__main__":
    sys.exit(main())
