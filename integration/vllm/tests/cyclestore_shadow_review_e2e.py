#!/usr/bin/env python3
"""Real-controller M3/M4 response-audit, retry and process-restart evidence."""

import argparse
import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src/cyclestore/test"))
sys.path.insert(0, str(REPO / "integration/vllm/src"))
sys.path.insert(0, str(REPO / "integration/common/src"))

from raft_business_integration_test import BusinessCluster  # noqa: E402
from dfkv_vllm.cyclestore_shadow import (  # noqa: E402
    CycleShadowCoordinator, CycleShadowSettings, build_operation)


LAYOUT = {"layout_digest": hashlib.sha256(b"s4-review-real-full-evidence").hexdigest()}
PAGE = 64


def input_request(attempt, operation):
    return SimpleNamespace(
        request_id=attempt, num_prompt_tokens=128, num_tokens=128,
        block_hashes=[b"root-hash", b"child-page-hash"],
        kv_transfer_params={"dfkv_cyclestore": {
            "schema_version": 1, "operation_id": operation,
            "scope_id": "s3-test", "cache_domain_id": "s3-test-domain",
            "requested_ttl": "TTL_5M",
        }})


def settings(binary, root, addresses, request_dir=None):
    return CycleShadowSettings(
        controller_binary=Path(binary), address=addresses[0],
        request_dir=Path(request_dir or Path(root) / "adapter-requests"),
        retry_backoff_ms=30, replica_addresses=tuple(addresses))


def fail_only_response_audit_files():
    original = Path.write_text

    def fail(path, data, *args, **kwargs):
        if path.name.endswith(".response.json"):
            raise OSError("injected response audit OSError")
        return original(path, data, *args, **kwargs)

    return patch.object(Path, "write_text", autospec=True, side_effect=fail)


def make_operation(coordinator, operation_id, before_commit=None, now_ms=1_600_000):
    req = input_request(f"{operation_id}-attempt", operation_id)
    operation = coordinator.build_operation(req, 128, PAGE)
    ready = coordinator.begin_or_replay(req.request_id, operation)
    assert ready in (True, False)
    assert coordinator.wait_for_idle(20)
    coordinator.mark_evidence_ready(
        req.request_id, "worker:0", operation["complete_pages"],
        operation["complete_page_evidence_digest"],
        put_completed_tokens=0, committed_complete_pages=0)
    coordinator.on_prefill_executed(
        req.request_id, SimpleNamespace(
            num_prompt_tokens=128, num_cached_tokens=128, num_computed_tokens=0),
        prefill_completed_at_ms=now_ms)
    if before_commit is not None:
        before_commit()
    return req, operation


def drive_full_hit(coordinator, operation_id):
    req, operation = make_operation(coordinator, operation_id)
    assert coordinator.wait_for_idle(20)
    op = coordinator._operations[coordinator._attempts[req.request_id]]
    audit = {"lookup": op.lookup_response, "commit": op.commit_response}
    return coordinator.request_finished(req.request_id), audit


def write_result(path, result):
    path.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


def restart_worker(binary, root, addresses, phase, request_dir):
    coordinator = CycleShadowCoordinator(
        settings(binary, root, addresses, request_dir), LAYOUT)
    evidence_dir = Path(request_dir)
    if phase == "recover":
        first = json.loads((evidence_dir / "first-publication.json").read_text())
        frozen = coordinator.request_finished("restart-operation-attempt")
        assert coordinator.wait_for_idle(20)
        reconcile = coordinator.reconcile_snapshot("restart-operation-attempt")
        assert frozen == first["publication"]
        assert reconcile["late_applied"] is True
        coordinator.close()
        write_result(evidence_dir / "recovered.json", {
            "publication": frozen, "reconcile": reconcile,
            "original_operation_reopened": False,
        })
        return

    client = coordinator.client
    real_call = client.call
    timeout_used = {"done": False}

    def timeout_first_commit(operation, request):
        if operation == "commit" and not timeout_used["done"]:
            timeout_used["done"] = True
            client.settings = replace(client.settings, rpc_timeout_ms=1)
            try:
                # This remains an actual CycleStore_Stub invocation. Expiration
                # kills only the owned CLI child; the raft command may still apply.
                return real_call(operation, request)
            finally:
                client.settings = replace(client.settings, rpc_timeout_ms=15000)
        return real_call(operation, request)

    client.call = timeout_first_commit
    make_operation(coordinator, "restart-operation", now_ms=2_000_000)
    deadline = time.monotonic() + 10
    while not timeout_used["done"]:
        assert time.monotonic() < deadline, "lost-response injection was not exercised"
        time.sleep(0.005)
    # Wait until that first real attempt has returned transport unknown.
    while True:
        op = coordinator._operations[coordinator._attempts["restart-operation-attempt"]]
        if op.commit_done:
            break
    frozen = coordinator.request_finished("restart-operation-attempt")
    assert frozen["result"] == "degraded"
    write_result(evidence_dir / "first-publication.json", {"publication": frozen})
    # Real process exit without close(): pending state and immutable original
    # token/path/prefill survive for a fresh coordinator in phase=recover.
    os._exit(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--stage", choices=("main", "crash", "recover"), default="main")
    parser.add_argument("--addresses", default="")
    parser.add_argument("--request-dir", default="")
    args = parser.parse_args()
    binary = str(Path(args.binary).resolve())
    root = args.root.resolve()
    if args.stage != "main":
        restart_worker(binary, root, args.addresses.split(","), args.stage,
                       args.request_dir)
        return 0
    if root.exists():
        print(f"FAIL: evidence root exists: {root}")
        return 2
    root.parent.mkdir(parents=True, exist_ok=True)
    cluster = BusinessCluster(binary, root)
    try:
        leader, _ = cluster.start_all()
        addresses = list(cluster.addrs)
        addresses.insert(0, addresses.pop(leader))
        cluster.set_clocks(1_600_000)
        coordinator = CycleShadowCoordinator(settings(binary, root, addresses), LAYOUT)
        observed = {}
        with fail_only_response_audit_files():
            observed["positive"], positive_audit = drive_full_hit(
                coordinator, "positive-audit")
            assert observed["positive"]["result"] == "shadow_success"
            assert positive_audit["lookup"].get("auditError")
            assert positive_audit["commit"].get("auditError")
            observed["negative"], _ = drive_full_hit(coordinator, "negative-audit")
            assert observed["negative"]["result"] == "shadow_success"
            negative_real_call = coordinator.client.call
            advance_once = {"done": False}

            def advance_before_real_expire(operation, request):
                if operation == "commit" and not advance_once["done"]:
                    advance_once["done"] = True
                    cluster.set_clocks(2_000_000)
                return negative_real_call(operation, request)

            coordinator.client.call = advance_before_real_expire
            expiring = make_operation(coordinator, "negative-final-audit")
            del expiring
            # The prefill occurred in a valid read window; accept now exceeds
            # commit_not_after, making EXPIRED a genuine negative FINAL.
            assert coordinator.wait_for_idle(20)
            coordinator.client.call = negative_real_call
            negative_op = coordinator._operations[
                coordinator._attempts["negative-final-audit-attempt"]]
            negative = coordinator.request_finished("negative-final-audit-attempt")
            assert negative["commit_projection"]["outcome"] == "EXPIRED"
            assert negative["cycle_state"] == "deterministic_negative"
            op = negative_op
            assert op.commit_response.get("auditError")
            observed["negative_final"] = negative
            coordinator.client.settings = replace(
                coordinator.client.settings, replica_addresses=())
            conflict = coordinator.client.call("commit", {
                "token": copy.deepcopy(negative_op.token),
                "path": copy.deepcopy(negative_op.operation["lookup_request"]["path"]),
                "prefillCompletedAtMs": "2000000",
            })
            assert conflict["receipt"]["outcome"] == "OPERATION_ID_CONFLICT"
            with coordinator._condition:
                coordinator._store_commit_locked(negative_op, conflict)
            assert negative_op.reconciles[-1]["envelope_valid"] is True
            observed["operation_id_conflict"] = conflict

            cluster.set_clocks(2_000_000)
            client = coordinator.client
            real_call = client.call
            once = {"done": False}

            def timeout_first_late_commit(operation, request):
                if operation == "commit" and not once["done"]:
                    once["done"] = True
                    client.settings = replace(client.settings, rpc_timeout_ms=1)
                    try:
                        return real_call(operation, request)
                    finally:
                        client.settings = replace(client.settings, rpc_timeout_ms=15000)
                return real_call(operation, request)

            client.call = timeout_first_late_commit
            make_operation(coordinator, "late-audit-success", now_ms=2_000_000)
            late_op = coordinator._operations[
                coordinator._attempts["late-audit-success-attempt"]]
            first = coordinator.request_finished("late-audit-success-attempt")
            assert first["result"] == "degraded"
            assert coordinator.wait_for_idle(20)
            assert coordinator.request_finished("late-audit-success-attempt") == first
            reconcile = coordinator.reconcile_snapshot("late-audit-success-attempt")
            assert reconcile["late_applied"] is True
            observed["late"] = {"first": first, "reconcile": reconcile}
            assert late_op.commit_response.get("auditError")
        coordinator.close()

        restart_dir = root / "restart-sidecar"
        phase = subprocess.run([
            sys.executable, __file__, "--stage=crash", "--binary", binary,
            "--root", str(root), "--addresses", ",".join(addresses),
            "--request-dir", str(restart_dir),
        ], text=True, capture_output=True, timeout=45)
        (root / "restart-crash.stdout.log").write_text(phase.stdout + phase.stderr)
        if phase.returncode != 0:
            raise AssertionError(f"restart crash phase failed: {phase.stdout}{phase.stderr}")
        phase = subprocess.run([
            sys.executable, __file__, "--stage=recover", "--binary", binary,
            "--root", str(root), "--addresses", ",".join(addresses),
            "--request-dir", str(restart_dir),
        ], text=True, capture_output=True, timeout=45)
        (root / "restart-recover.stdout.log").write_text(phase.stdout + phase.stderr)
        if phase.returncode != 0:
            raise AssertionError(f"restart recover phase failed: {phase.stdout}{phase.stderr}")

        result = {
            "source_head": subprocess.check_output(
                ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
            "controller_sha256": hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
            "observed": observed, "restart": json.loads(
                (restart_dir / "recovered.json").read_text()),
            "real_cli_rpc": True, "mock_rpc": False,
        }
        write_result(root / "review-e2e-result.json", result)
        print("PASS case=M3_lookup_positive_and_negative_FINAL_response_OSError preserved=True")
        print("PASS case=M3_late_success_response_OSError original_reconcile=True")
        print("PASS case=M4_real_timeout_then_success original_input_replay=True first_degraded_unchanged=True")
        print("PASS case=M4_fresh_process_retry original_token_path_prefill=True late_applied=True")
        print("PASS case=S2_real_operation_id_conflict zero_path_digest=accepted definite_negative=True")
        print("SUMMARY PASS=5 SKIP=0 FAIL=0 TOTAL=5")
        return 0
    finally:
        cluster.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
