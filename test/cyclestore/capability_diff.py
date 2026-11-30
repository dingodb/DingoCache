#!/usr/bin/env python3
"""Independent expected-value differential for evidence capabilities.

The C++ provider outputs business results and durable projections. This runner
independently declares command traces and expected outcomes, validates rejection
and side-effect invariants, and compares complete semantic receipts between
full-evidence and capability forms. No expected value is copied from the
corresponding request or accepted merely because the provider echoed it.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = "root/a"


def command(text):
    return {"command": text}


class Oracle:
    def __init__(self, binary, artifacts):
        self.binary = str(binary)
        self.artifacts = artifacts
        self.artifacts.mkdir(parents=True)
        self.trace = []
        self.expected = []
        self.replies = []
        self.checks = 0
        self.errors = []

    def require(self, condition, label, reply, detail=None):
        self.checks += 1
        if not condition:
            self.errors.append({"assertion": label, "detail": detail, "reply": reply})

    def value(self, reply, path, expected, label):
        if path == "capability_count":
            actual = len(reply["capabilities"])
        else:
            actual = reply
            for part in path.split("."):
                actual = actual[part]
        self.require(actual == expected, label, reply,
                     {"path": path, "expected": expected, "actual": actual})

    def expect(self, text, **expected):
        index = len(self.trace)
        expected = {key: (True if value == "true" else False if value == "false" else value)
                    for key, value in expected.items()}
        self.trace.append(text)
        self.expected.append((index, expected))
        return index

    def case(self, name):
        return self.expect(f"CASE {name}", result="case")

    def bootstrap(self, path=ROOT):
        self.expect(f"LOOKUP cold {path} 300000 0 1 1 0", result="ok")
        self.expect(f"COMMIT cold {path} 0 0", result="root_cycle_created",
                    **{"capability_count": 1})

    def run_all(self):
        completed = subprocess.run([self.binary], input="\n".join(self.trace) + "\n",
                                   text=True, capture_output=True, timeout=180)
        (self.artifacts / "trace.txt").write_text("\n".join(self.trace) + "\n")
        (self.artifacts / "business-output.jsonl").write_text(completed.stdout)
        (self.artifacts / "stderr.txt").write_text(completed.stderr)
        if completed.returncode != 0:
            raise RuntimeError(f"capability provider failed rc={completed.returncode}: {completed.stderr}")
        replies = [json.loads(line) for line in completed.stdout.splitlines() if line]
        if len(replies) != len(self.expected):
            raise RuntimeError(f"reply count {len(replies)} != commands {len(self.expected)}")
        self.replies = replies
        for index, expected in self.expected:
            reply = replies[index]
            for path, value in expected.items():
                if path == "capability_count":
                    self.value(reply, path, value, "capability_count")
                else:
                    self.value(reply, path, value, "independent_expected")
        return replies

    def add_delta_zero_pair(self, name, capability):
        self.case(name)
        self.expect(f"LOOKUP cold {ROOT} 300000 0 1 1 0", result="ok")
        self.expect(f"COMMIT cold {ROOT} 0 0", result="root_cycle_created",
                    **{"receipt.new_node_count": 2, "capability_count": 1})
        self.expect(f"LOOKUP known {ROOT} 300000 1000 1 1 0", result="ok")
        self.expect(f"COMMIT known {ROOT} 1000 1000", result="renewed",
                    **{"receipt.new_node_count": 0, "capability_count": 1})
        self.expect(f"CAP_LOOKUP hot known 300000 1000 0", result="ok",
                    has_capability="true", capability_count=1)
        if capability:
            self.expect(f"CAP_COMMIT hot hot hot 1000 1000", result="renewed",
                        **{"receipt.new_node_count": 0, "capability_count": 1})
        else:
            self.expect(f"COMMIT hot {ROOT} 1000 1000", result="renewed",
                        **{"receipt.new_node_count": 0, "capability_count": 1})
        return len(self.trace) - 1

    def build(self):
        full_hot = self.add_delta_zero_pair("full-semantic", capability=False)
        short_hot = self.add_delta_zero_pair("short-semantic", capability=True)
        self.semantic_pairs = [(full_hot, short_hot)]

        self.expect("CAP_COMMIT hot known hot 1000 2000", receipt_replayed="true")
        self.expect("RECOVER", result="recovered", capability_count=1)
        self.expect("CAP_COMMIT hot known hot 1000 2001", receipt_replayed="true")
        self.expect("CAP_STATE", capability_count=1)

        for field in ("canonical_path_digest", "complete_page_evidence_digest",
                      "tip_incarnation", "root_generation", "data_epoch",
                      "family_incarnation", "root_locked_ttl", "validated_apply_index",
                      "future_apply_index", "page_count", "tip_page_hash", "family"):
            self.case("invalid-" + field)
            self.bootstrap()
            self.expect(f"CAP_MUTATE cold {field}", result="capability_mutated")
            self.expect("CAP_LOOKUP invalid cold 300000 1000 0", result="invalid_evidence",
                        fallback_required="true", has_capability="false")
            self.expect("CAP_STATE", capability_count=1)

        self.case("side-lineage-parent-mismatch")
        self.bootstrap("root/a/x")
        self.expect("LOOKUP side root/b/y 300000 1000 1 1 0", result="ok")
        self.expect("COMMIT side root/b/y 1000 1000", result="path_coverage_created")
        self.expect("CAP_SWAP_TIP cold side", result="capability_tip_swapped")
        self.expect("CAP_LOOKUP confused cold 300000 1000 0", result="invalid_evidence",
                    fallback_required="true")
        self.expect("LOOKUP wrong root/b/x 300000 1000 1 1 0", result="evidence_conflict")

        self.case("expired-root-new-generation")
        self.bootstrap()
        self.expect("CAP_LOOKUP expired cold 300000 301000 0", result="invalid_evidence",
                    fallback_required="true")
        self.expect(f"LOOKUP replay {ROOT} 300000 1000 1 1 0", result="ok")
        self.expect(f"LOOKUP next {ROOT} 300000 301000 1 1 0", result="ok")
        self.expect("CAP_ALIAS next_issued next", result="capability_aliased",
                    has_capability="true", capability_root_generation=1)
        self.generation_commit_index = self.expect(
            f"COMMIT next {ROOT} 301000 301000", result="root_cycle_created",
            **{"receipt.root_generation": 2, "receipt.new_node_count": 0,
               "capability_root_generation": 2})
        self.expect("CAP_LOOKUP stale cold 300000 302000 0", result="invalid_evidence",
                    fallback_required="true")
        self.expect("CAP_LOOKUP fresh next 300000 302000 0", result="ok",
                    capability_root_generation=2)
        self.generation_lookup_replay_index = self.expect(
            "CAP_LOOKUP replay replay 300000 302000 1", result="ok",
            capability_root_generation=1, capability_validated_apply_index=3)
        self.generation_commit_replay_index = self.expect(
            "CAP_COMMIT commit_replay next_issued next 301000 302000", receipt_replayed="true",
            result="root_cycle_created", fallback_required="false",
            **{"receipt.root_generation": 2, "receipt.accepted_at_ms": 301000})
        self.expect("RECOVER", result="recovered", capability_count=1)
        self.expect("CAP_LOOKUP replay replay 300000 302000 1", result="ok",
                    capability_root_generation=1, capability_validated_apply_index=3)
        self.expect("CAP_MUTATE replay validated_apply_index", result="capability_mutated")
        self.generation_forged_lookup_replay_index = self.expect(
            "CAP_LOOKUP replay replay 300000 302000 1", result="invalid_evidence",
            fallback_required="true", has_capability="false")

        self.case("semantic-v2-replay-negative-controls")
        self.bootstrap()
        self.expect(f"LOOKUP next {ROOT} 300000 301000 1 1 0", result="ok")
        self.expect(f"COMMIT next {ROOT} 301000 301000", result="root_cycle_created")
        self.expect("CAP_MUTATE cold complete_page_evidence_digest", result="capability_mutated")
        self.expect("CAP_COMMIT bad cold next 301000 302000", result="invalid_evidence",
                    fallback_required="true", receipt_replayed="false")
        self.expect("CAP_LOOKUP next cold 300000 302000 1", result="invalid_evidence",
                    fallback_required="true", has_capability="false")
        self.expect("LOOKUP other root/b 300000 302000 1 1 0", result="ok")
        self.expect("COMMIT other root/b 302000 302000", result="path_coverage_created",
                    capability_count=2)
        self.expect("CAP_COMMIT crossed other next 301000 302000",
                    result="operation_id_conflict", receipt_replayed="false")
        self.expect("CAP_LOOKUP next other 300000 302000 1", result="operation_id_conflict",
                    has_capability="false")

        self.case("late-final-capability-watermark")
        self.bootstrap()
        self.expect(f"LOOKUP hot {ROOT} 300000 1000 1 1 0", result="ok")
        self.late_original_issued_index = self.expect(
            "CAP_ALIAS hot_issued hot", result="capability_aliased",
            has_capability="true", capability_root_generation=1)
        self.late_final_original_index = self.expect(
            f"COMMIT hot {ROOT} 1000 1000", result="renewed",
            **{"receipt.root_generation": 1, "receipt.accepted_at_ms": 1000})
        self.late_final_rejected_index = self.expect(
            "CAP_COMMIT late hot hot 1000 2000", result="invalid_evidence",
            fallback_required="true", receipt_replayed="false", has_capability="false")
        self.authentic_hot_replay_index = self.expect(
            "CAP_COMMIT authentic hot_issued hot 1000 2000", result="renewed",
            fallback_required="false", receipt_replayed="true", has_capability="true",
            **{"receipt.root_generation": 1, "receipt.accepted_at_ms": 1000})
        self.repeated_hot_replay_index = self.expect(
            "CAP_COMMIT repeated hot_issued hot 1000 2001", result="renewed",
            fallback_required="false", receipt_replayed="true", has_capability="true",
            **{"receipt.root_generation": 1, "receipt.accepted_at_ms": 1000})

        self.case("same-path-live-cross-operation-origin")
        self.bootstrap()
        self.expect(f"LOOKUP victim {ROOT} 300000 1000 1 1 0", result="ok")
        self.live_victim_issued_index = self.expect(
            "CAP_ALIAS victim_issued victim", result="capability_aliased",
            has_capability="true", capability_root_generation=1)
        self.live_victim_commit_index = self.expect(
            f"COMMIT victim {ROOT} 1000 1000", result="renewed",
            **{"receipt.root_generation": 1, "receipt.accepted_at_ms": 1000})
        self.expect(f"LOOKUP donor {ROOT} 300000 2000 1 1 0", result="ok")
        self.live_donor_commit_index = self.expect(
            f"COMMIT donor {ROOT} 1000 2000", result="renewed",
            **{"receipt.root_generation": 1, "receipt.accepted_at_ms": 2000})
        self.expect("CAP_HISTORY victim donor", result="capability_not_in_history")
        self.expect("CAP_HISTORY donor victim", result="capability_not_in_history")
        self.live_borrowed_commit_index = self.expect(
            "CAP_COMMIT borrowed donor victim 1000 3000", result="invalid_evidence",
            fallback_required="true", receipt_replayed="false", has_capability="false")
        self.live_authentic_replay_index = self.expect(
            "CAP_COMMIT authentic victim_issued victim 1000 3001", result="renewed",
            fallback_required="false", receipt_replayed="true", has_capability="true",
            **{"receipt.root_generation": 1, "receipt.accepted_at_ms": 1000})
        self.live_repeated_replay_index = self.expect(
            "CAP_COMMIT repeated victim_issued victim 1000 3002", result="renewed",
            fallback_required="false", receipt_replayed="true", has_capability="true",
            **{"receipt.root_generation": 1, "receipt.accepted_at_ms": 1000})

        self.case("same-path-cross-operation-origin-after-recovery")
        self.bootstrap()
        self.expect(f"LOOKUP donor {ROOT} 300000 0 1 1 0", result="ok")
        self.expect("CAP_ALIAS donor_issued donor", result="capability_aliased",
                    has_capability="true")
        self.donor_commit_index = self.expect(
            f"COMMIT donor {ROOT} 0 0", result="renewed",
            **{"receipt.root_generation": 1, "capability_root_generation": 1})
        self.expect(f"LOOKUP victim {ROOT} 300000 1000 1 1 0", result="ok")
        self.victim_issued_index = self.expect(
            "CAP_ALIAS victim_issued victim", result="capability_aliased",
            has_capability="true", capability_root_generation=1)
        self.victim_commit_index = self.expect(
            f"COMMIT victim {ROOT} 1000 1000", result="renewed",
            **{"receipt.root_generation": 1, "capability_root_generation": 1})
        self.expect("CAP_HISTORY donor donor_issued", result="capability_in_history")
        self.expect("CAP_HISTORY donor donor", result="capability_in_history")
        self.expect("CAP_HISTORY victim victim_issued", result="capability_in_history")
        self.expect("CAP_HISTORY victim victim", result="capability_in_history")
        self.expect("CAP_HISTORY victim donor", result="capability_not_in_history")
        self.expect("CAP_HISTORY donor victim", result="capability_not_in_history")
        self.expect(f"LOOKUP replacement {ROOT} 300000 301000 1 1 0", result="ok")
        self.expect(f"COMMIT replacement {ROOT} 301000 301000",
                    result="root_cycle_created", **{"receipt.root_generation": 2})
        self.expect("RECOVER", result="recovered", capability_count=1)
        self.borrowed_commit_index = self.expect(
            "CAP_COMMIT borrowed donor victim 1000 302000", result="invalid_evidence",
            fallback_required="true", receipt_replayed="false", has_capability="false")
        self.authentic_victim_replay_index = self.expect(
            "CAP_COMMIT authentic victim_issued victim 1000 302001", result="renewed",
            fallback_required="false", receipt_replayed="true", has_capability="true",
            **{"receipt.root_generation": 1, "receipt.accepted_at_ms": 1000})
        self.reversed_commit_index = self.expect(
            "CAP_COMMIT reversed victim donor 0 302002", result="invalid_evidence",
            fallback_required="true", receipt_replayed="false", has_capability="false")

        self.case("prune-restart-snapshot-recreate")
        self.bootstrap()
        self.expect("LOOKUP by root/b/y 300000 1000 1 1 0", result="ok")
        self.expect("COMMIT by root/b/y 1000 1000", result="path_coverage_created",
                    capability_count=2)
        self.expect("COLLECT 1000000 0 64", result="collected", capability_count=0)
        self.expect("CAP_LOOKUP pruned cold 300000 1000001 0", result="invalid_evidence",
                    fallback_required="true")
        self.expect("RECOVER", result="recovered", capability_count=0)
        self.expect("CAP_COMMIT prunedcold cold cold 1000 1000001", result="invalid_evidence",
                    fallback_required="true", receipt_replayed="false")
        self.expect("CHECKPOINT", result="checkpoint")
        self.expect("RESTORE", result="restored", capability_count=0)
        self.expect("CAP_LOOKUP loaded cold 300000 1000001 0", result="invalid_evidence",
                    fallback_required="true", capability_count=0)
        self.expect(f"COMMIT cold {ROOT} 0 1000001", result="stale_lookup_token",
                    receipt_replayed="false", **{"receipt.logical_commit_applied": "false"})
        self.expect(f"LOOKUP rebuilt {ROOT} 300000 1000001 1 1 0", result="ok")
        rebuilt = len(self.trace)
        self.expect(f"COMMIT rebuilt {ROOT} 1000001 1000001", result="root_cycle_created")
        self.rebuilt_operation_index = rebuilt
        self.expect("CAP_LOOKUP staleafter cold 300000 1000002 0", result="invalid_evidence",
                    fallback_required="true")

        self.case("legacy-final-and-optional-tail")
        self.bootstrap()
        self.expect(f"CAP_MARK_LEGACY cold {ROOT} 0", result="legacy_marked")
        self.expect("RECOVER", result="recovered", capability_count=1)
        self.expect("CAP_COMMIT coldshort cold cold 0 1000", result="invalid_evidence",
                    fallback_required="true", receipt_replayed="false")
        # The original FINAL remains FINAL and retains its old receipt: the
        # fallback is not materialized as a new FINAL or operation conflict.
        self.expect(f"COMMIT cold {ROOT} 0 1000", receipt_replayed="true")
        self.expect(f"LOOKUP next {ROOT} 300000 301000 1 1 0", result="ok")
        self.expect(f"COMMIT next {ROOT} 301000 301000", result="root_cycle_created",
                    **{"receipt.root_generation": 2})
        self.expect("CAP_COMMIT stalelegacy cold cold 0 302000", result="invalid_evidence",
                    fallback_required="true", receipt_replayed="false")

    def compare_semantics(self):
        late_original = self.replies[self.late_final_original_index]
        late_rejected = self.replies[self.late_final_rejected_index]
        hot_replay = self.replies[self.authentic_hot_replay_index]
        repeated_hot_replay = self.replies[self.repeated_hot_replay_index]
        hot_operation = next(op for op in late_original["state"]["operations"]
                             if op["operation_id"] == "hot")
        self.require(late_original["capability_validated_apply_index"] >
                     hot_operation["read_apply_index"],
                     "late_final_capability_exceeds_token_read_watermark",
                     {"original": late_original, "token": hot_operation})
        self.require(late_original["state"] == late_rejected["state"] and
                     late_original["capabilities"] == late_rejected["capabilities"] and
                     late_rejected["receipt"] != late_original["receipt"],
                     "late_final_capability_cannot_replay_or_mutate_final",
                     {"original": late_original, "rejected": late_rejected})
        for replay in (hot_replay, repeated_hot_replay):
            self.require(replay["receipt"] == late_original["receipt"] and
                         replay["capability_validated_apply_index"] ==
                         hot_operation["read_apply_index"],
                         "original_lookup_capability_replays_original_receipt_repeatedly",
                         {"original": late_original, "replay": replay})

        live_victim_commit = self.replies[self.live_victim_commit_index]
        live_donor_commit = self.replies[self.live_donor_commit_index]
        live_borrowed = self.replies[self.live_borrowed_commit_index]
        live_authentic = self.replies[self.live_authentic_replay_index]
        live_repeated = self.replies[self.live_repeated_replay_index]
        live_victim_issued = self.replies[self.live_victim_issued_index]
        self.require((live_donor_commit["capability_validated_apply_index"],
                      live_donor_commit["capability_root_generation"]) !=
                     (live_victim_commit["capability_validated_apply_index"],
                      live_victim_commit["capability_root_generation"]),
                     "live_same_generation_donor_victim_capabilities_are_distinct",
                     {"donor": live_donor_commit, "victim": live_victim_commit})
        victim_before = next(op for op in live_donor_commit["state"]["operations"]
                             if op["operation_id"] == "victim")
        victim_after = next(op for op in live_borrowed["state"]["operations"]
                            if op["operation_id"] == "victim")
        self.require(live_donor_commit["state"] == live_borrowed["state"] and
                     live_donor_commit["capabilities"] == live_borrowed["capabilities"] and
                     victim_before == victim_after and
                     live_borrowed["receipt"] != live_victim_commit["receipt"],
                     "live_cross_operation_capability_cannot_replay_or_mutate_final",
                     {"original": live_victim_commit, "rejected": live_borrowed})
        for replay in (live_authentic, live_repeated):
            self.require(replay["receipt"] == live_victim_commit["receipt"] and
                         replay["capability_validated_apply_index"] ==
                         live_victim_issued["capability_validated_apply_index"],
                         "live_original_lookup_capability_replays_original_receipt_repeatedly",
                         {"original": live_victim_commit, "replay": replay})

        donor_commit = self.replies[self.donor_commit_index]
        victim_commit = self.replies[self.victim_commit_index]
        victim_issued = self.replies[self.victim_issued_index]
        borrowed_commit = self.replies[self.borrowed_commit_index]
        authentic_replay = self.replies[self.authentic_victim_replay_index]
        reversed_commit = self.replies[self.reversed_commit_index]
        self.require((donor_commit["capability_validated_apply_index"],
                      donor_commit["capability_root_generation"]) !=
                     (victim_commit["capability_validated_apply_index"],
                      victim_commit["capability_root_generation"]),
                     "same_path_donor_victim_capabilities_are_distinct",
                     {"donor": donor_commit, "victim": victim_commit})
        self.require(victim_commit["receipt"] == authentic_replay["receipt"],
                     "authentic_same_operation_history_replays_original_receipt",
                     {"original": victim_commit, "replay": authentic_replay})
        self.require(victim_issued["capability_validated_apply_index"] ==
                     authentic_replay["capability_validated_apply_index"] and
                     victim_issued["capability_root_generation"] ==
                     authentic_replay["capability_root_generation"],
                     "authentic_replay_echoes_only_victim_capability",
                     {"original": victim_issued, "replay": authentic_replay})
        for operation_id, original, rejected in (
                ("victim", victim_commit, borrowed_commit),
                ("donor", donor_commit, reversed_commit)):
            before = next(op for op in original["state"]["operations"]
                          if op["operation_id"] == operation_id)
            after = next(op for op in rejected["state"]["operations"]
                         if op["operation_id"] == operation_id)
            self.require(before == after and rejected["receipt"] != original["receipt"],
                         "cross_operation_capability_cannot_replay_or_mutate_final",
                         {"original": original, "rejected": rejected},
                         {"operation_id": operation_id})

        original_commit = self.replies[self.generation_commit_index]
        replayed_commit = self.replies[self.generation_commit_replay_index]
        self.require(original_commit["receipt"] == replayed_commit["receipt"],
                     "stale_root_replay_returns_original_receipt",
                     {"original": original_commit, "replay": replayed_commit})
        original_operation = next(op for op in original_commit["state"]["operations"]
                                  if op["operation_id"] == "replay")
        replayed_lookup = self.replies[self.generation_lookup_replay_index]
        lookup_operation = next(op for op in replayed_lookup["state"]["operations"]
                                if op["operation_id"] == "replay")
        self.require(original_operation == lookup_operation,
                     "stale_root_lookup_replays_original_operation",
                     {"original": original_operation, "replay": lookup_operation})
        forged_lookup = self.replies[self.generation_forged_lookup_replay_index]
        forged_operation = next(op for op in forged_lookup["state"]["operations"]
                                if op["operation_id"] == "replay")
        self.require(original_operation == forged_operation,
                     "unissued_capability_cannot_mutate_replayed_operation",
                     {"original": original_operation, "forged": forged_lookup})

        for full_index, short_index in self.semantic_pairs:
            full = self.replies[full_index]
            short = self.replies[short_index]
            for key in ("outcome", "logical_commit_applied", "billing",
                        "root_generation", "accepted_at_ms", "locked_ttl_ms",
                        "new_node_count", "path_digest", "receipt_digest"):
                self.require(full["receipt"][key] == short["receipt"][key],
                             "full_short_receipt_semantics",
                             {"full": full, "short": short}, {"field": key})
            full_receipt = next(op for op in full["state"]["operations"]
                                if op["operation_id"] == "hot")
            short_receipt = next(op for op in short["state"]["operations"]
                                 if op["operation_id"] == "hot")
            for key in ("canonical_path_digest", "complete_page_evidence_digest",
                        "read_root_generation", "read_root_locked_ttl_ms", "requested_ttl_ms"):
                self.require(full_receipt[key] == short_receipt[key],
                             "full_short_token_semantics",
                             {"full": full_receipt, "short": short_receipt}, {"field": key})
            for key in ("root_generation", "data_epoch", "family_incarnation", "nodes"):
                self.require(full["state"][key] == short["state"][key],
                             "full_short_side_effect_semantics",
                             {"full": full["state"], "short": short["state"]}, {"field": key})

        for index, reply in enumerate(self.replies):
            if reply["result"] == "invalid_evidence" and reply.get("fallback_required"):
                for operation in reply["state"]["operations"]:
                    if operation["operation_id"] in ("invalid", "confused", "expired", "pruned",
                                                     "loaded", "stale", "coldshort"):
                        self.require(not operation["final"] or
                                     operation["receipt"]["outcome"] != 16,
                                     "fallback_has_no_counterfeit_final", reply)
        rebuilt = next(op for op in self.replies[self.rebuilt_operation_index]["state"]["operations"]
                       if op["operation_id"] == "rebuilt")
        self.require(rebuilt["receipt"]["outcome"] == 2,
                     "recreate_has_new_full_cycle", rebuilt)

    def summary(self):
        return {
            "schema": "cyclestore-capability-differential-v1",
            "provider_binary": self.binary,
            "events": len(self.replies),
            "independent_assertions": self.checks,
            "mismatches": len(self.errors),
            "errors": self.errors,
            "semantic_pair_comparisons": len(self.semantic_pairs),
            "coverage": [
                "delta_zero_full_short_semantics", "exact_original_replay_restart",
                "tip_incarnation_generation_epoch_ttl_page_family_bindings",
                "side_lineage_parent_mismatch", "expired_root_new_generation",
                "prune_gc_restart_snapshot_restore_recreate", "old_final_revocation",
                "legacy_final_full_fallback_not_operation_conflict",
                "optional_tail_recovery", "unknown_digest_fallback_without_counterfeit_final",
                "duplicate_lookup_persisted_capability_origin_cached_and_recovered",
                "late_final_capability_rejected_beyond_token_read_watermark",
                "live_same_generation_cross_operation_origin_rejected_without_replacement",
                "same_path_cross_operation_origin_rejected_after_generation_recovery",
            ],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--artifacts", required=True, type=Path)
    args = parser.parse_args()
    if args.artifacts.exists():
        print(f"artifact root already exists: {args.artifacts}", file=sys.stderr)
        return 2
    oracle = Oracle(args.binary.resolve(), args.artifacts)
    oracle.build()
    oracle.run_all()
    oracle.compare_semantics()
    summary = oracle.summary()
    summary["status"] = "PASS" if not oracle.errors else "FAIL"
    (args.artifacts / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print("CAPABILITY_DIFF_SUMMARY " + json.dumps(summary, sort_keys=True))
    return 0 if not oracle.errors else 1


if __name__ == "__main__":
    sys.exit(main())
