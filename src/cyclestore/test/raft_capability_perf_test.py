#!/usr/bin/env python3
"""Same-byte persistent-client comparison of full evidence and capabilities.

All measured operations are real Lookup/Commit RPCs on a three-replica braft
cluster.  Cold and appended paths always send complete evidence.  Capability
requests are accepted only after a server-issued, durable proof; every negative
capability probe must request the complete-evidence fallback.  This reports
measurements, not a performance-gate verdict.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from raft_business_perf_test import (PerfCluster, counter_distribution,
                                     distribution, family_for, path_for,
                                     appended_path, branch_path)


def verify_helper_closure():
    manifest_path = Path(__file__).with_name("capability_helper_manifest.json")
    manifest = json.loads(manifest_path.read_text())
    actual = {}
    for name, expected in manifest["runtime_verified_files"].items():
        digest = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if digest != expected:
            raise RuntimeError(f"capability helper identity mismatch: {name}: {digest} != {expected}")
        actual[name] = digest
    return {"manifest": manifest, "verified_sha256": actual}


def capability_cycle(cluster, leader, family, capability, operation_id, name,
                     now_ms, outcome="RENEWED", new_nodes=0, generation=1,
                     sample_class="measurement", kind="capability"):
    lookup_request = {
        "family": family,
        "operationId": operation_id,
        "requestedTtl": "TTL_5M",
        "evidenceCapability": capability,
    }
    lookup = cluster.business(leader, "lookup", lookup_request, name + "-lookup",
                              kind=kind + "_lookup", sample_class=sample_class)
    cluster.validate_lookup(lookup)
    commit_request = {
        "token": copy.deepcopy(lookup["response"]["token"]),
        "prefillCompletedAtMs": str(now_ms),
        "evidenceCapability": capability,
    }
    commit = cluster.business(leader, "commit", commit_request, name + "-commit",
                              kind=kind + "_commit", sample_class=sample_class)
    receipt = cluster.validate_commit(commit, outcome, new_nodes, generation)
    cluster.pair(lookup, commit, kind + "_pair_sum", "main", new_nodes,
                 sample_class=sample_class)
    return lookup, commit, commit["response"]["evidenceCapability"]


def full_cycle(cluster, leader, family, path, operation_id, name, now_ms,
               outcome="RENEWED", new_nodes=0, generation=1,
               sample_class="measurement"):
    lookup_request = {"family": family, "operationId": operation_id,
                      "path": path, "requestedTtl": "TTL_5M"}
    lookup = cluster.business(leader, "lookup", lookup_request, name + "-lookup",
                              kind="full_lookup", sample_class=sample_class)
    cluster.validate_lookup(lookup)
    commit_request = {"token": copy.deepcopy(lookup["response"]["token"]),
                      "path": path, "prefillCompletedAtMs": str(now_ms)}
    commit = cluster.business(leader, "commit", commit_request, name + "-commit",
                              kind="full_commit", sample_class=sample_class)
    receipt = cluster.validate_commit(commit, outcome, new_nodes, generation)
    cluster.pair(lookup, commit, "full_pair_sum", "main", new_nodes,
                 sample_class=sample_class)
    return lookup, commit, cluster.pair_events[-1]


def summarize(cluster, root, source_head, profile, started_ns, completed_ns):
    events = [event for event in cluster.events if event["sample_class"] == "measurement"]
    groups = {}
    for event in events:
        row = groups.setdefault(event["kind"], {"lookup_commit": {}, "payload": {}})
        row["lookup_commit"]["latency"] = distribution(
            [item["latency_ns"] for item in events if item["kind"] == event["kind"]])
        for key in ("request_proto_bytes", "request_json_bytes",
                    "raft_business_command_bytes", "prepare_latency_ns",
                    "protobuf_serialize_ns", "business_frame_encode_ns"):
            if key in event:
                row["payload"][key] = counter_distribution(
                    [item[key] for item in events
                     if item["kind"] == event["kind"] and key in item])
    pairs = [event for event in cluster.pair_events
             if event["sample_class"] == "measurement"]
    pair_groups = {}
    for kind in sorted({event["kind"] for event in pairs}):
        pair_groups[kind] = distribution(
            [event["latency_ns"] for event in pairs if event["kind"] == kind])
    summary = {
        "schema": "cyclestore-capability-perf-v1",
        "source_head": source_head,
        "capability_helper_closure": verify_helper_closure(),
        "measurement": "NO_PERFORMANCE_GATE_VERDICT",
        "elapsed_ns": completed_ns - started_ns,
        "groups": groups,
        "pairs": pair_groups,
        "correctness": cluster.correctness,
        "exceptions": cluster.exceptions,
        "events": len(events),
        "profile": profile,
        "store_audits": cluster.audits,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--audit-binary", required=True, type=Path)
    parser.add_argument("--persistent-binary", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pages", type=int, default=16000)
    parser.add_argument("--hot-pairs", type=int, default=16)
    parser.add_argument("--source-head", required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    verify_helper_closure()
    if args.root.exists() or args.pages < 2 or args.hot_pairs < 2:
        print("FAIL: fresh root, D>=2 and at least two hot pairs are required")
        return 2
    args.root.mkdir(parents=True)
    cluster = PerfCluster(args.binary.resolve(), args.audit_binary.resolve(),
                          args.root / "cluster", "CAPABILITY",
                          args.persistent_binary.resolve(), "persistent",
                          instrument_payload=True)
    profile = {"requested": args.profile, "status": "not_requested"}
    profiler = None
    started_ns = completed_ns = None
    expected_graph = 0
    expected_leases = 0
    try:
        leader, _ = cluster.start_all()
        cluster.set_clocks(1000000)
        roots = {}
        paths = {}
        for mode in ("full", "capability"):
            root = f"cap-{mode}-root-0000000000000000".encode()[:32].ljust(32, b"0")
            roots[mode] = root
            paths[mode] = path_for(root, f"same-seed-{mode}".encode(), args.pages)
            family = family_for(root, scope="s4-capability-perf")
            cluster.cycle(leader, family, paths[mode], f"{mode}-cold",
                          f"{mode}-cold", 1000000, "ROOT_CYCLE_CREATED", args.pages,
                          kind="setup", sample_class="setup")
            expected_graph += len(paths[mode]["pages"])
            expected_leases += 1
            # One warm-up is deliberately outside measurement.
            lookup, commit, pair = cluster.cycle(
                leader, family, paths[mode], f"{mode}-warm", f"{mode}-warm",
                1000000, "RENEWED", 0, kind="warmup", sample_class="setup")
            expected_leases += 1
            if mode == "capability":
                cluster.check("evidenceCapability" in commit["response"],
                              "warm_capability_issued")

        if args.profile:
            if shutil.which("perf") is None:
                profile = {"requested": True, "status": "perf_not_installed"}
            else:
                data = args.root / "leader.perf.data"
                profiler = subprocess.Popen(
                    ["perf", "record", "-F", "997", "-g", "-p",
                     str(cluster.processes[leader].pid), "-o", str(data)],
                    stdout=(args.root / "perf-record.log").open("w"),
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "HISTFILE": "/dev/null"})
                profile = {"requested": True, "status": "recording",
                           "leader_pid": cluster.processes[leader].pid,
                           "data": str(data)}
        started_ns = time.perf_counter_ns()
        for mode in ("full", "capability"):
            family = family_for(roots[mode], scope="s4-capability-perf")
            if mode == "capability":
                # Re-establish the client-side reference from a durable full
                # lookup, then use only short references for this hot sequence.
                setup_lookup, setup_commit, _ = cluster.cycle(
                    leader, family, paths[mode], "capability-reference",
                    "capability-reference", 1000000, "RENEWED", 0,
                    kind="setup", sample_class="setup")
                expected_leases += 1
                capability = setup_commit["response"]["evidenceCapability"]
            for index in range(args.hot_pairs):
                now_ms = 1000000
                name = f"{mode}-hot-{index}"
                if mode == "full":
                    full_cycle(cluster, leader, family, paths[mode], name, name,
                               now_ms)
                else:
                    _, _, capability = capability_cycle(
                        cluster, leader, family, capability, name, name, now_ms)
                expected_leases += 1

            # A side renewal uses its own path proof and cannot borrow the main
            # chain's reference.
            side_path = branch_path(paths[mode], roots[mode],
                                    f"same-seed-{mode}".encode(), "side")
            setup_lookup, setup_commit, _ = cluster.cycle(
                leader, family, side_path, f"{mode}-side-cold", f"{mode}-side-cold",
                1000000, "PATH_COVERAGE_CREATED", 1, kind="setup", sample_class="setup")
            expected_graph += len(side_path["pages"]) - (len(paths[mode]["pages"]) - 1)
            expected_leases += 1
            if mode == "full":
                full_cycle(cluster, leader, family, side_path, "full-side-hot",
                           "full-side-hot", 1000000, new_nodes=0)
            else:
                capability = setup_commit["response"]["evidenceCapability"]
                side_lookup, _, capability = capability_cycle(
                    cluster, leader, family, capability,
                    "capability-side-hot", "capability-side-hot", 1000000)
                invalid = copy.deepcopy(capability)
                invalid["validatedApplyIndex"] = "1"
                rejected = cluster.business(
                    leader, "commit",
                    {"token": copy.deepcopy(side_lookup["response"]["token"]),
                     "prefillCompletedAtMs": "1000000",
                     "evidenceCapability": invalid},
                    "capability-final-fallback", kind="capability_fallback",
                    sample_class="correctness")
                cluster.check(rejected["response"].get("transportError") == "INVALID_EVIDENCE",
                              "final_fallback_transport", response=rejected["response"])
                cluster.check(rejected["response"].get("evidenceFallbackRequired") is True,
                              "final_fallback_flag")
                cluster.check("receipt" not in rejected["response"],
                              "final_fallback_never_shadows_receipt")
            expected_leases += 1

            # Delta=1 and create-next-root always use complete evidence.
            appended = appended_path(paths[mode], roots[mode], b"delta", 1, "one")
            appended_lookup, _, _ = full_cycle(
                cluster, leader, family, appended, f"{mode}-delta-one",
                f"{mode}-delta-one", 1000000,
                outcome="PATH_COVERAGE_CREATED", new_nodes=1)
            expected_graph += len(appended["pages"]) - len(paths[mode]["pages"])
            expected_leases += 1
            # Replaying the appended operation with the same tip but a changed
            # non-root ancestor must conflict without another lease or node.
            wrong_ancestor_path = copy.deepcopy(appended)
            wrong_ancestor_path["pages"][-2] = path_for(
                roots[mode], f"same-seed-{mode}".encode(), pages=1,
                branch="wrong-ancestor", start=len(appended["pages"]) - 2)["pages"][0]
            wrong_ancestor = cluster.business(
                leader, "commit",
                {"token": copy.deepcopy(appended_lookup["response"]["token"]),
                 "path": wrong_ancestor_path, "prefillCompletedAtMs": "1000000"},
                f"{mode}-wrong-appended-ancestor", kind="correctness_conflict",
                sample_class="correctness")
            cluster.check(wrong_ancestor["response"]["receipt"].get("outcome") ==
                          "OPERATION_ID_CONFLICT", "wrong_side_ancestor_conflict")
            cluster.check(wrong_ancestor["response"]["receipt"].get("logicalCommitApplied") is False,
                          "wrong_side_ancestor_no_positive_effect")
            cluster.correctness["intentional_conflicts"] += 1
            if mode == "capability":
                stale = copy.deepcopy(capability)
                stale["validatedApplyIndex"] = "1"
                rejected = cluster.business(
                    leader, "lookup",
                    {"family": family, "operationId": "unknown-capability",
                     "requestedTtl": "TTL_5M", "evidenceCapability": stale},
                    "unknown-capability", kind="capability_fallback",
                    sample_class="correctness")
                cluster.check(rejected["response"].get("result") == "INVALID_EVIDENCE",
                              "unknown_capability_rejected", response=rejected["response"])
                cluster.check(rejected["response"].get("evidenceFallbackRequired") is True,
                              "fallback_flag_present")

        # Restart the leader after the full and short-reference streams. The
        # first request on the newly elected leader must resolve the recovered
        # durable capability, not a process-local client assertion.
        family = family_for(roots["capability"], scope="s4-capability-perf")
        cluster.processes[leader].terminate()
        cluster.processes[leader].wait(timeout=20)
        cluster.start(leader)
        deadline = time.monotonic() + 30
        recovered_leader = None
        while time.monotonic() < deadline and recovered_leader is None:
            statuses = [cluster.admin(index, "status") for index in range(3)]
            if all(status.get("ok") for status in statuses):
                recovered_leader = next(
                    (index for index, status in enumerate(statuses)
                     if status.get("nodeState") == "LEADER"), None)
            if recovered_leader is None:
                time.sleep(0.1)
        cluster.check(recovered_leader is not None, "recovery_leader_elected")
        leader = recovered_leader
        cluster.set_clocks(1000000)
        for resident in list(cluster._residents.values()):
            resident.close()
        cluster._residents.clear()
        _, _, capability = capability_cycle(
            cluster, leader, family, capability, "recovery-first-capability",
            "recovery-first-capability", 1000000, kind="recovery_capability")
        expected_leases += 1

        cluster.set_clocks(1400000)
        expired = cluster.business(
            leader, "lookup",
            {"family": family, "operationId": "expired-capability",
             "requestedTtl": "TTL_5M", "evidenceCapability": capability},
            "expired-capability", kind="capability_fallback",
            sample_class="correctness")
        cluster.check(expired["response"].get("evidenceFallbackRequired") is True,
                      "expired_capability_requires_full")
        full_cycle(cluster, leader, family, paths["capability"], "create-next-root",
                   "create-next-root", 1400000, outcome="ROOT_CYCLE_CREATED",
                   new_nodes=0, generation=2)
        expected_leases += 1
        cluster.wait_all_debug(family, "create-next-root")
        completed_ns = time.perf_counter_ns()
        if profiler is not None:
            profiler.send_signal(signal.SIGINT)
            profile["record_exit"] = profiler.wait(timeout=30)
            report = subprocess.run(["perf", "report", "--stdio", "-i", profile["data"]],
                                    text=True, capture_output=True, timeout=60)
            (args.root / "perf-report.txt").write_text(report.stdout + report.stderr)
            profile["report_exit"] = report.returncode
            profile["status"] = "captured" if report.returncode == 0 else "report_failed"
        else:
            completed_ns = time.perf_counter_ns()
        cluster.cleanup()
        # Counts are independently scanned from every replica's persisted CFs.
        cluster.audit_stores(cluster.current_ms, expected_graph=expected_graph,
                             expected_leases=expected_leases, require_no_pruning=True)
        summary = summarize(cluster, args.root, args.source_head, profile,
                            started_ns, completed_ns)
        summary["store_audits"] = cluster.audits
        summary["expected_graph_highwater"] = expected_graph
        summary["expected_positive_leases"] = expected_leases
        summary["status"] = ("MEASURED_WITH_CORRECTNESS_ASSERTIONS_PASS"
                             if not cluster.exceptions else "MEASURED_WITH_EXCEPTIONS")
        (args.root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        print(f"CAPABILITY_MEASUREMENT status={summary['status']} events={summary['events']} "
              f"summary={args.root / 'summary.json'}")
        return 0 if not cluster.exceptions else 1
    except Exception as error:
        completed_ns = completed_ns or time.perf_counter_ns()
        cluster.record_exception("capability_perf", error)
        if profiler is not None and profiler.poll() is None:
            profiler.send_signal(signal.SIGINT)
            profiler.wait(timeout=30)
        cluster.cleanup()
        summary = summarize(cluster, args.root, args.source_head, profile,
                            started_ns or time.perf_counter_ns(), completed_ns)
        summary["status"] = "MEASURED_WITH_EXCEPTIONS"
        (args.root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
