from __future__ import annotations

import unittest
from dataclasses import replace

from cycle_store_oracle import (
    TTL_1H,
    TTL_5M,
    CycleStoreOracle,
    Decision,
    PublicationBook,
)

A = ("root", "a")
A2 = ("root", "a", "a2")
B = ("root", "b")
B2 = ("root", "b", "b2")
C = ("root", "c")


class CycleStoreSemanticCounterexamples(unittest.TestCase):
    def store_at_zero(self, path=A, ttl=TTL_5M):
        store = CycleStoreOracle()
        token = self.token(store, "bootstrap", path, 0, ttl)
        decision = store.commit(token, 0, 0)
        self.assertEqual(decision.outcome, "root_cycle_created", decision)
        return store

    def token(self, store, operation, path, now, ttl=TTL_5M):
        result = store.lookup(operation, path, now, ttl)
        self.assertEqual(result.status, "ok", result)
        self.assertIsNotNone(result.token)
        return result.token

    def picked(self, store, operation):
        return store.tokens[operation]

    def test_root_alive_does_not_make_sibling_alive(self):
        store = self.store_at_zero(A)
        branch = self.token(store, "branch-b", B, 10)
        self.assertEqual(store.commit(branch, 10, 10).outcome, "path_coverage_created")
        self.assertEqual(store.root_expire_at(), 310)
        self.assertEqual(store.lookup("late-a", A, 301).alive_depth, 0)
        self.assertEqual(store.lookup("late-a-2", A2, 301).alive_depth, 0)
        self.assertEqual(store.lookup("late-b", B, 301).alive_depth, 1)

        # Local B expiry under root alive renews only B, without a new root cycle.
        local = self.token(store, "late-a-commit", A, 302)
        self.assertEqual(local.intent, "renew")
        decision = store.commit(local, 302, 302)
        self.assertEqual(decision.outcome, "path_coverage_created")
        self.assertEqual(store.root_generation, 1)
        self.assertEqual(store.cover_expire_at(A), 602)
        self.assertEqual(store.alive_depth(B, 301), 1)

    def test_299_read_320_commit_keeps_original_root(self):
        store = self.store_at_zero()
        token = self.token(store, "late-valid", A, 299)
        decision = store.commit(token, 320, 320)
        self.assertEqual(decision.outcome, "renewed")
        self.assertEqual(store.root_generation, 1)
        self.assertEqual(store.root_expire_at(), 620)

    def test_new_root_rejects_old_generation_commit(self):
        store = self.store_at_zero()
        old = self.token(store, "old-valid", A, 299)
        new = self.token(store, "new-root", B, 301)
        self.assertEqual(store.commit(new, 301, 301).outcome, "root_cycle_created")
        before = len(store.leases)
        rejected = store.commit(old, 320, 320)
        self.assertEqual(rejected.outcome, "conflict")
        self.assertFalse(rejected.logical_commit_applied)
        self.assertFalse(rejected.billing_eligible_for_new_cycle)
        self.assertEqual(len(store.leases), before)
        self.assertEqual(store.commit(old, 320, 320), rejected)

    def test_dead_root_snapshot_cannot_replace_late_revival(self):
        store = self.store_at_zero()
        old = self.token(store, "old-renew", A, 299)
        dead = self.token(store, "dead-create", B, 301)
        self.assertEqual(dead.intent, "create_next_root")
        self.assertEqual(store.commit(old, 320, 320).outcome, "renewed")
        rejected = store.commit(dead, 321, 321)
        self.assertEqual(rejected.outcome, "conflict")
        self.assertEqual(store.root_generation, 1)
        self.assertEqual(store.root_expire_at(), 620)

    def test_two_new_root_creators_have_one_winner(self):
        store = self.store_at_zero()
        first = self.token(store, "create-a", A2, 301)
        second = self.token(store, "create-b", B2, 301)
        winner = store.commit(first, 301, 301)
        loser = store.commit(second, 302, 302)
        self.assertTrue(winner.logical_commit_applied)
        self.assertEqual(loser.outcome, "conflict")
        self.assertFalse(loser.logical_commit_applied)
        self.assertFalse(loser.billing_eligible_for_new_cycle)
        self.assertEqual(store.root_generation, 2)
        # Same operation remains conflict and never flips to someone else's lease.
        self.assertEqual(store.commit(second, 500, 500), loser)

    def test_expired_token_cannot_revive_old_root(self):
        store = self.store_at_zero()
        token = self.token(store, "too-late", A, 250)
        expired = store.commit(token, 380, 381)
        self.assertEqual(expired.outcome, "expired")
        self.assertEqual(store.root_expire_at(), 300)
        self.assertEqual(store.root_generation, 1)
        new = self.token(store, "new-after-deadline", B, 381)
        self.assertEqual(store.commit(new, 381, 381).outcome, "root_cycle_created")

    def test_prefill_and_commit_deadlines_are_distinct(self):
        expired_store = CycleStoreOracle()
        expired = self.token(expired_store, "late-prefill", A, 0)
        decision = expired_store.commit(expired, 61, 62)
        self.assertEqual(decision.outcome, "expired")
        self.assertFalse(expired_store.leases)

        boundary_store = CycleStoreOracle()
        boundary = self.token(boundary_store, "boundary", A, 0)
        self.assertEqual(boundary_store.commit(boundary, 60, 60).outcome, "root_cycle_created")

        last_store = CycleStoreOracle()
        last = self.token(last_store, "past-commit", A, 0)
        self.assertEqual(last_store.commit(last, 60, 121).outcome, "expired")
        self.assertFalse(last_store.leases)

    def test_deadline_rejection_is_identical_on_replay(self):
        store = CycleStoreOracle()
        token = self.token(store, "replicated-late", A, 10)
        decision = store.commit(token, 50, 131)
        self.assertEqual(decision.outcome, "expired")
        replayed = CycleStoreOracle.replay(store.journal)
        self.assertEqual(replayed.canonical_state(), store.canonical_state())
        self.assertFalse(replayed.leases)

    def test_stale_follower_and_epoch_do_not_create_expired_evidence(self):
        store = self.store_at_zero(A)
        extra = self.token(store, "same-generation-continuation", B, 1)
        self.assertTrue(store.commit(extra, 1, 1).logical_commit_applied)
        self.assertEqual(store.root_generation, 1)
        self.assertEqual(
            store.lookup("follower", A, 2, linearizable=False).status,
            "unavailable",
        )
        self.assertEqual(
            store.lookup("unknown-leader", A, 2, leader_known=False).status,
            "unavailable",
        )
        token = self.token(store, "old-epoch", A, 2)
        self.assertEqual(store.advance_data_epoch(2), "epoch_advanced")
        self.assertEqual(store.commit(token, 2, 2).outcome, "stale_lookup_token")
        self.assertEqual(len(store.leases), 2)
        replayed = CycleStoreOracle.replay(store.journal)
        self.assertEqual(replayed.canonical_state(), store.canonical_state())
        self.assertEqual(replayed.commit(token, 2, 2).outcome, "stale_lookup_token")
        mutated = replace(token, requested_ttl=TTL_1H)
        self.assertEqual(store.commit(mutated, 2, 2).outcome, "operation_id_conflict")

    def test_receipt_precedes_generation_and_digest_mismatch(self):
        store = self.store_at_zero(A)
        original = self.picked(store, "bootstrap")
        later = self.token(store, "another-root", B, 301)
        self.assertEqual(store.commit(later, 301, 301).outcome, "root_cycle_created")
        receipt = store.commit(original, 500, 500)
        self.assertEqual(receipt.outcome, "root_cycle_created")
        self.assertEqual(receipt.root_generation, 1)
        before = store.canonical_state()
        mismatched = store.commit(original, 500, 500, B)
        self.assertEqual(mismatched.outcome, "operation_id_conflict")
        self.assertEqual(store.canonical_state(), before)

        token = self.token(store, "bad-evidence", A2, 500)
        rejected = store.commit(token, 500, 500, B)
        self.assertEqual(rejected.outcome, "evidence_conflict")
        self.assertEqual(store.commit(token, 500, 500, A2).outcome, "evidence_conflict")

    def test_receipt_rejects_non_path_token_mutation(self):
        store = self.store_at_zero(A)
        original = self.picked(store, "bootstrap")
        altered = replace(original, requested_ttl=TTL_1H)
        before = store.canonical_state()
        self.assertEqual(
            store.commit(altered, 0, 1).outcome, "operation_id_conflict"
        )
        self.assertEqual(store.canonical_state(), before)
        self.assertEqual(store.commit(original, 1, 1).outcome, "root_cycle_created")

    def test_duplicate_lookup_never_extends_deadlines(self):
        store = self.store_at_zero(A)
        first = self.token(store, "retry", A, 10)
        second = self.token(store, "retry", A, 50)
        self.assertIs(first, second)
        self.assertEqual(second.prefill_not_after, 70)
        self.assertEqual(second.commit_not_after, 130)

    def test_locked_ttl_cannot_change_while_root_is_alive(self):
        store = self.store_at_zero()
        refused = store.lookup("switch-early", B, 100, TTL_1H)
        self.assertEqual(refused.status, "ttl_conflict")
        self.assertIsNone(refused.token)
        self.assertEqual(store.root_generation, 1)
        switched = self.token(store, "switch-after-dead", B, 301, TTL_1H)
        self.assertEqual(store.commit(switched, 301, 301).outcome, "root_cycle_created")
        self.assertEqual(store.root_locked_ttl, TTL_1H)

    def test_prune_barrier_preserves_valid_anchor_and_gc_does_not_switch_generation(self):
        store = self.store_at_zero(A)
        token = self.token(store, "before-prune", A, 299)
        self.assertEqual(store.collect(301), "barrier_held")
        self.assertIn(A, store.nodes)
        self.assertEqual(store.commit(token, 301, 301).outcome, "renewed")
        self.assertEqual(store.root_generation, 1)

        self.assertEqual(store.collect(902), "collected")
        self.assertNotIn(A, store.nodes)
        self.assertEqual(store.root_generation, 1)  # GC never creates a root generation.
        self.assertEqual(store.root_expire_at_highwater, 601)  # Empty graph is not cold.
        fresh = self.token(store, "post-fence", A, 903)
        self.assertEqual(store.commit(fresh, 903, 903).outcome, "root_cycle_created")
        self.assertEqual(store.root_generation, 2)

    def test_anchor_corruption_and_recreated_hash_fail_closed(self):
        store = self.store_at_zero(A)
        token = self.token(store, "old-incarnation", A, 0)
        old_incarnation = store.nodes[A].incarnation
        del store.nodes[A]  # Simulates an unsafe prune/storage corruption.
        rejected = store.commit(token, 1, 1)
        self.assertEqual(rejected.outcome, "stale_lookup_token")
        self.assertEqual(rejected.billing_eligible_for_new_cycle, False)

        replacement = self.token(store, "new-incarnation", A, 1)
        self.assertTrue(store.commit(replacement, 1, 1).logical_commit_applied)
        self.assertNotEqual(store.nodes[A].incarnation, old_incarnation)
        self.assertEqual(store.commit(token, 2, 2).outcome, "stale_lookup_token")

    def test_family_drop_waits_for_receipts_and_tokens(self):
        store = self.store_at_zero(A)
        expired = self.token(store, "historical-token", A, 0)
        self.assertEqual(store.collect(299, drop_fence=True), "barrier_held")
        self.assertEqual(store.family_incarnation, 1)
        self.assertEqual(store.collect(1000, drop_fence=True), "fence_dropped")
        self.assertEqual(store.family_incarnation, 2)
        self.assertEqual(store.root_generation, 0)
        self.assertEqual(store.highest_generation, 1)
        self.assertEqual(set(store.nodes), {("root",)})
        self.assertEqual(
            store.commit(expired, 1000, 1000).outcome, "stale_lookup_token"
        )
        new = self.token(store, "post-reset", A, 1000)
        self.assertEqual(store.commit(new, 1000, 1000).outcome, "root_cycle_created")

    def test_clock_regression_blocks_commit_and_gc(self):
        store = self.store_at_zero(A)
        token = self.token(store, "clock-old", A, 1)
        blocked = store.commit(token, 0, 0)
        self.assertEqual(blocked.outcome, "clock_unavailable")
        before = store.canonical_state() | {"clock_healthy": False}
        store.clock_healthy = False
        self.assertEqual(store.lookup("clock-read", A, 2).status, "clock_unavailable")
        self.assertEqual(store.collect(1000), "clock_unavailable")
        self.assertEqual(store.canonical_state(), before)

    def test_degraded_publication_never_flips_after_late_success(self):
        store = self.store_at_zero(A)
        token = self.token(store, "publication", A, 0)
        book = PublicationBook()
        initial = book.publish("publication", None)
        self.assertEqual(initial.published_result, "degraded")
        self.assertIsNone(initial.logical_commit_applied)
        fields = book.outward_fields(initial)

        applied = store.commit(token, 1, 1)
        reconciled = book.reconcile("publication", applied)
        self.assertTrue(reconciled.logical_commit_applied)
        self.assertTrue(reconciled.late_applied_side_effect)
        self.assertEqual(book.outward_fields(reconciled), fields)
        self.assertEqual(book.publish("publication", applied).published_result, "degraded")

        fresh = book.publish("fresh", Decision("root_cycle_created", True))
        self.assertEqual(fresh.published_result, "root_cycle_created")
        self.assertEqual(book.outward_fields(fresh)["msh_header"], "root_cycle_created")

    def test_checkpoint_and_event_replay_preserve_full_semantics(self):
        store = self.store_at_zero()
        late = self.token(store, "expired-branch", A2, 10)
        self.assertEqual(store.commit(late, 100, 100).outcome, "expired")
        branch = self.token(store, "branch", B, 110)
        self.assertEqual(store.commit(branch, 110, 120).outcome, "path_coverage_created")
        following = self.token(store, "new-generation", C, 421)
        self.assertEqual(store.commit(following, 421, 422).outcome, "root_cycle_created")
        old = self.picked(store, "bootstrap")
        self.assertEqual(store.commit(old, 500, 500).outcome, "root_cycle_created")

        checkpoint = store.checkpoint()
        self.assertEqual(checkpoint.canonical_state(), store.canonical_state())
        replayed = CycleStoreOracle.replay(store.journal)
        self.assertEqual(replayed.canonical_state(), store.canonical_state())
        self.assertEqual(store.collect(2000), replayed.collect(2000))
        self.assertEqual(replayed.canonical_state(), store.canonical_state())

    def test_root_create_and_late_renew_interleavings(self):
        for order in (("renew", "create"), ("create", "renew")):
            with self.subTest(order=order):
                store = self.store_at_zero()
                renew = self.token(store, "renew", A, 299)
                create = self.token(store, "create", B, 301)
                outcomes = {}
                for action in order:
                    if action == "renew":
                        at = 320 if order[0] == "renew" else 322
                        outcomes[action] = store.commit(renew, at, at)
                    else:
                        outcomes[action] = store.commit(create, 321, 321)
                self.assertEqual(outcomes[order[0]].logical_commit_applied, True)
                self.assertEqual(outcomes[order[1]].outcome, "conflict")
                if order[0] == "renew":
                    self.assertEqual(store.root_generation, 1)
                else:
                    self.assertEqual(store.root_generation, 2)

    def test_operation_with_wrong_path_cannot_become_first_write(self):
        store = CycleStoreOracle()
        token = self.token(store, "wrong-path", A, 0)
        rejected = store.commit(token, 0, 0, B)
        self.assertEqual(rejected.outcome, "evidence_conflict")
        self.assertFalse(store.leases)
        self.assertEqual(store.commit(token, 0, 0, A).outcome, "evidence_conflict")
        self.assertEqual(store.commit(token, 0, 0, B).outcome, "operation_id_conflict")
        self.assertFalse(store.leases)


if __name__ == "__main__":
    unittest.main()
