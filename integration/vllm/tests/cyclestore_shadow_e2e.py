#!/usr/bin/env python3
"""Real three-replica CycleStore shadow adapter smoke; no GPU/model/mock RPC.

Run with an S3-compatible ``dfkv_cycle_controller`` built from e4274728.  The
three controller processes, data directories, ports and protobuf-JSON audit
requests are exclusive to this invocation's fresh evidence root.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src/cyclestore/test"))
sys.path.insert(0, str(REPO / "integration/vllm/src"))
sys.path.insert(0, str(REPO / "integration/common/src"))

from raft_business_integration_test import BusinessCluster, integer  # noqa: E402
from dfkv_vllm.cyclestore_shadow import (  # noqa: E402
    CycleShadowCoordinator, CycleShadowSettings, SubprocessCycleStoreClient,
    build_operation, validate_publication,
)


LAYOUT = {"layout_digest": hashlib.sha256(b"s4-e2e-single-full-attention").hexdigest()}


def request(attempt, operation, *, wrong_path=False):
    pages = [b"root-hash", b"wrong-page-hash" if wrong_path else b"child-page-hash"]
    return type("Request", (), {
        "request_id": attempt,
        "num_prompt_tokens": 128,
        "num_tokens": 128,
        "block_hashes": pages,
        "kv_transfer_params": {"dfkv_cyclestore": {
            "schema_version": 1, "operation_id": operation,
            "scope_id": "s3-test", "cache_domain_id": "s3-test-domain",
            "requested_ttl": "TTL_5M",
        }},
    })()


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
    settings = CycleShadowSettings(
        controller_binary=Path(binary), address="",
        request_dir=root / "adapter-requests",
    )
    coordinator = None
    try:
        leader, _ = cluster.start_all()
        settings = CycleShadowSettings(
            controller_binary=Path(binary), address=cluster.addrs[leader],
            request_dir=root / "adapter-requests",
        )
        coordinator = CycleShadowCoordinator(settings, LAYOUT)
        client = coordinator.client
        assert isinstance(client, SubprocessCycleStoreClient)
        cluster.set_clocks(1_000_000)

        def run_operation(attempt, operation_id, now_ms, expected_outcome):
            req = request(attempt, operation_id)
            operation = coordinator.build_operation(req, 128, 64)
            assert coordinator.begin_or_replay(attempt, operation) in (True, False)
            assert coordinator.wait_for_idle(20)
            op = coordinator._operations[  # direct test inspection of original token
                (operation["scope_id"], operation["cache_domain_id"],
                 operation["family_root_hash"], operation["operation_id"])]
            assert op.token is not None and op.payload is not None
            assert (op.lookup_response or {}).get("noReplication") is False
            coordinator.mark_evidence_ready(
                attempt, "worker:0", operation["complete_pages"],
                operation["complete_page_evidence_digest"])
            coordinator.on_prefill_executed(
                attempt, type("Stats", (), {
                    "num_prompt_tokens": 128, "num_cached_tokens": 64,
                    "num_computed_tokens": 64,
                })(), prefill_completed_at_ms=now_ms)
            assert coordinator.wait_for_idle(20)
            envelope = coordinator.request_finished(attempt)
            assert envelope["commit_projection"]["outcome"] == expected_outcome
            assert envelope["commit_projection"]["accepted_at_ms"] == now_ms
            assert envelope["result"] == "shadow_success"
            assert envelope["no_replication"] is False
            validate_publication(envelope)
            return req, operation, op, envelope

        cold_req, cold_op, cold_state, cold = run_operation(
            "s4-cold-attempt", "s4-cold", 1_000_000, "ROOT_CYCLE_CREATED")
        assert cold["commit_projection"]["root_generation"] == 1
        assert cold["commit_projection"]["new_node_count"] == 2
        assert cold["shadow_usage"]["cache_write_tokens"] == 128

        # Same operation Lookup is the service READ_BARRIER and returns the
        # exact original token, not a new deadline or operation.
        replay_lookup = client.call("lookup", cold_op["lookup_request"])
        assert replay_lookup["token"] == cold_state.token
        assert replay_lookup["payload"] == cold_state.payload

        cluster.set_clocks(1_001_000)
        _renew_req, _renew_op, _renew_state, renew = run_operation(
            "s4-renew-attempt", "s4-renew", 1_001_000, "RENEWED")
        assert renew["commit_projection"]["root_generation"] == 1
        assert renew["commit_projection"]["new_node_count"] == 0
        assert renew["commit_projection"]["billing_eligible_for_new_cycle"] is False

        # A wrong, but canonically valid, PathEvidence for the finalized
        # operation is rejected and cannot poison the original receipt.
        wrong_operation = build_operation(
            request("s4-wrong-attempt", "s4-cold", wrong_path=True),
            token_len=128, alignment_tokens=64, layout=LAYOUT)
        wrong = client.call("commit", {
            "token": copy.deepcopy(cold_state.token),
            "path": wrong_operation["lookup_request"]["path"],
            "prefillCompletedAtMs": "1000000",
        })
        assert wrong["receipt"]["outcome"] == "OPERATION_ID_CONFLICT"
        original = client.call("commit", {
            "token": copy.deepcopy(cold_state.token),
            "path": cold_op["lookup_request"]["path"],
            "prefillCompletedAtMs": "1000000",
        })
        assert original["receipt"] == cold_state.commit_response["receipt"]
        assert original["receiptReplayed"] is True

        cluster.set_clocks(1_400_000)
        _expiry_req, _expiry_op, _expiry_state, expiry = run_operation(
            "s4-expiry-attempt", "s4-expiry", 1_400_000, "ROOT_CYCLE_CREATED")
        assert expiry["lookup_projection"]["intent"] == "CREATE_NEXT_ROOT"
        assert expiry["commit_projection"]["root_generation"] == 2
        assert expiry["commit_projection"]["new_node_count"] == 0
        assert expiry["shadow_usage"]["cache_write_tokens"] == 0

        gc = cluster.admin(leader, "gc", now_ms=2_500_000, drop_fence=True)
        assert gc["ok"], gc
        cluster.set_clocks(2_500_000)
        incarnation_req = request("s4-incarnation-attempt", "s4-incarnation")
        incarnation_op = build_operation(
            incarnation_req, token_len=128, alignment_tokens=64, layout=LAYOUT)
        incarnation = client.call("lookup", incarnation_op["lookup_request"])
        assert integer(incarnation["payload"]["familyIncarnation"]) == 2
        stale = client.call("commit", {
            "token": copy.deepcopy(cold_state.token),
            "path": cold_op["lookup_request"]["path"],
            "prefillCompletedAtMs": "1000000",
        })
        assert stale["receipt"]["outcome"] == "STALE_LOOKUP_TOKEN"
        assert stale["receipt"]["logicalCommitApplied"] is False

        evidence = {
            "binary": binary, "leader": leader,
            "cold": cold, "renew": renew, "expiry": expiry,
            "wrong_path": wrong, "original_after_wrong": original,
            "incarnation_lookup": incarnation, "stale_token": stale,
            "adapter_request_files": sorted(
                str(path) for path in settings.request_dir.glob("*.json")),
            "controller_commands": str(root / "commands.jsonl"),
            "replica_logs": sorted(str(path) for path in (root / "logs").glob("*.log")),
            "chat_streaming_msh_kv_transfer_params_connected": False,
            "gpu_model_weights_used": False,
        }
        (root / "adapter-e2e-result.json").write_text(
            json.dumps(evidence, sort_keys=True, indent=2) + "\n")
        print("PASS case=adapter_real_cold_renew_expiry generations=1,1,2 new_nodes=2,0,0")
        print("PASS case=adapter_read_barrier_and_operation_id_conflict token_equal=True original_replayed=True")
        print("PASS case=adapter_real_incarnation_stale_token family_incarnation=2 outcome=STALE_LOOKUP_TOKEN")
        print("PASS case=adapter_real_brpc_receipts no_replication=False adapter_mock_rpc=False")
        print("SUMMARY PASS=4 SKIP=0 FAIL=0 TOTAL=4")
        return 0
    finally:
        if coordinator is not None:
            coordinator.close()
        cluster.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
