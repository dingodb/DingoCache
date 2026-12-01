"""STO-18 offline eviction-order simulator."""
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest import mock

from dfkv_common import replay_policy as rp


class ReplayPolicyTest(unittest.TestCase):
    def test_lru_within_request_order_decides_which_end_survives(self):
        # Capacity 3: [a b c] fills it, [d] evicts one. Head-first touches
        # leave the head oldest, so it goes and the chain is unusable.
        requests = [["a", "b", "c"], ["d"], ["a", "b", "c"]]
        plain = rp.simulate(requests, 3, "lru")
        self.assertEqual(plain["reusable_pages"], 0)
        self.assertEqual(plain["present_pages"], 2)
        reverse = rp.simulate(requests, 3, "lru", reverse=True)
        self.assertEqual(reverse["reusable_pages"], 2)
        self.assertEqual(reverse["present_pages"], 2)

    def test_lru_read_moves_fifo_read_does_not(self):
        requests = [["a"], ["b"], ["a"], ["c"], ["a"]]
        self.assertEqual(rp.simulate(requests, 2, "lru")["reusable_pages"], 2)
        self.assertEqual(rp.simulate(requests, 2, "fifo")["reusable_pages"], 1)

    def test_clock_gives_a_read_page_a_second_chance(self):
        requests = [["a"], ["b"], ["a"], ["c"], ["a"], ["b"]]
        clock = rp.simulate(requests, 2, "clock")
        # a was read: c evicts b instead; a still hits, b is gone.
        self.assertEqual(clock["reusable_pages"], 2)
        self.assertEqual(clock["evictions"], 2)

    def test_repeated_write_of_a_present_page_does_not_move_it(self):
        # [x a] misses at x, so a is written again while present. Left in
        # place, a is the oldest and [y] evicts it; moved, b would go.
        requests = [["a"], ["b"], ["x", "a"], ["y"], ["a"]]
        fifo = rp.simulate(requests, 3, "fifo")
        self.assertEqual(fifo["present_pages"], 1)  # only a inside [x a]
        self.assertEqual(fifo["reusable_pages"], 0)

    def test_cascade_drops_descendants_of_an_evicted_page(self):
        requests = [["a", "b"], ["c"], ["d"]]
        plain = rp.simulate(requests, 3, "fifo")
        cascade = rp.simulate(requests, 3, "fifo", cascade=True)
        self.assertEqual((plain["evictions"], plain["cascade_evictions"]), (1, 0))
        self.assertEqual((cascade["evictions"], cascade["cascade_evictions"]), (1, 1))
        # b, unusable once a is gone, went with it: no dead object hit left.
        again = requests + [["a", "b"]]
        self.assertEqual(rp.simulate(again, 3, "fifo")["present_pages"], 1)
        self.assertEqual(rp.simulate(again, 3, "fifo", cascade=True)["present_pages"], 0)

    def test_rejects_unknown_policy_and_empty_cache(self):
        with self.assertRaises(ValueError):
            rp.simulate([["a"]], 1, "arc")
        with self.assertRaises(ValueError):
            rp.simulate([["a"]], 0, "lru")

    def test_compare_runs_every_variant_on_the_same_requests(self):
        requests = rp.synthetic_requests(seed=3, requests=200, prompts=5,
                                         prompt_pages=4, turn_pages=2,
                                         max_turns=4, active=10)
        rows = rp.compare(iter(requests), [20, 80])
        self.assertEqual(len(rows), 2 * 3 * 3)
        self.assertEqual({row["pages"] for row in rows}, {sum(map(len, requests))})
        for row in rows:
            self.assertLessEqual(row["reusable_pages"], row["present_pages"])

    def test_synthetic_requests_are_deterministic_and_extend_paths(self):
        kw = dict(seed=11, requests=50, prompts=3, prompt_pages=2,
                  turn_pages=3, max_turns=2, active=4)
        first = rp.synthetic_requests(**kw)
        self.assertEqual(first, rp.synthetic_requests(**kw))
        self.assertTrue(all(len(path) in (5, 8) for path in first))
        self.assertTrue(all(path[0][0] == "p" for path in first))

    def _records(self):
        page = lambda h: {"logical_page_hash_hex": h}
        return [
            {"record_type": "start"},
            {"record_type": "prefix_exists", "operation": "batch_exists",
             "pages": [page("aa"), page("bb")]},
            {"record_type": "prefix_exists", "operation": "batch_exists_v2_pool",
             "pages": [page("zz")]},
            {"record_type": "batch_io"},
            {"record_type": "prefix_exists", "operation": "batch_exists",
             "pages": [page("aa")]},
        ]

    def test_trace_requests_are_the_primary_prefix_paths_in_order(self):
        report = {"errors": ["initial_inventory_unknown"]}
        with mock.patch("dfkv_common.replay_trace._validate_replay_trace",
                        return_value=(report, self._records(), [])):
            self.assertEqual(rp.requests_from_trace(["t"]), [["aa", "bb"], ["aa"]])

    def test_trace_that_does_not_validate_is_refused(self):
        report = {"errors": ["sequence_gap"]}
        with mock.patch("dfkv_common.replay_trace._validate_replay_trace",
                        return_value=(report, self._records(), [])):
            with self.assertRaises(ValueError):
                rp.requests_from_trace(["t"])

    def test_cli_prints_one_row_per_policy_and_capacity(self):
        report = {"errors": []}
        out = io.StringIO()
        with mock.patch("dfkv_common.replay_trace._validate_replay_trace",
                        return_value=(report, self._records(), [])), \
                redirect_stdout(out):
            self.assertEqual(rp.main(["--capacity", "1", "--capacity", "4", "t"]), 0)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(rows), 18)
        self.assertEqual({(row["capacity_pages"], row["pages"]) for row in rows},
                         {(1, 3), (4, 3)})
        self.assertTrue(all(row["reusable_pages"] == 1 for row in rows
                            if row["capacity_pages"] == 4))
        # One page of room: only a tail-first write leaves the head "aa".
        self.assertEqual({row["policy"]: row["reusable_pages"] for row in rows
                          if row["capacity_pages"] == 1},
                         {"lru": 0, "lru_reverse": 1, "lru_cascade": 0,
                          "fifo": 0, "fifo_reverse": 1, "fifo_cascade": 0,
                          "clock": 0, "clock_reverse": 1, "clock_cascade": 0})


if __name__ == "__main__":
    unittest.main()
