"""Unit and integration tests for dfkv_disk_route_probe and LSE prefix replay."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATION_DIR = REPO_ROOT / "deploy" / "validation"
COMMON_SRC = REPO_ROOT / "integration" / "common" / "src"
for entry in (str(VALIDATION_DIR), str(COMMON_SRC)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import lse_prefix_replay_smoke as smoke  # noqa: E402


class DiskRouteProbeAndLseReplayTest(unittest.TestCase):
    def _probe_bin(self) -> Path:
        raw = os.environ.get("DFKV_ROUTE_PROBE")
        if raw:
            return Path(raw)
        build = os.environ.get("DFKV_BUILD")
        if build:
            candidate = Path(build) / "dfkv_disk_route_probe"
            if candidate.exists():
                return candidate
        self.skipTest("DFKV_ROUTE_PROBE / DFKV_BUILD not provided")

    def test_longest_contiguous_prefix_stops_at_first_hole_and_checks_bytes(
        self,
    ) -> None:
        keys = [f"k{i}".encode() for i in range(4)]
        expected = [smoke.deterministic_payload(k, 128) for k in keys]
        # Full hit chain: contiguous length 4.
        self.assertEqual(
            smoke.longest_contiguous_prefix([0, 0, 0, 0], expected, expected),
            4,
        )
        # Hole at index 2 invalidates index 3 even if index 3 hit.
        self.assertEqual(
            smoke.longest_contiguous_prefix(
                [0, 0, 1, 0],
                [expected[0], expected[1], None, expected[3]],
                expected,
            ),
            2,
        )
        # Corrupted payload even after a hole still fails byte verification.
        corrupted = bytearray(expected[3])
        corrupted[0] ^= 0xFF
        with self.assertRaises(ValueError):
            smoke.longest_contiguous_prefix(
                [0, 1, 1, 0],
                [expected[0], None, None, bytes(corrupted)],
                expected,
            )

    def test_latency_quantiles_and_parameter_validation(self) -> None:
        empty = smoke.summarize_latencies_ms([])
        self.assertEqual(empty["count"], 0)
        self.assertEqual(empty["p99_ms"], 0.0)

        samples = [float(i) for i in range(1, 101)]
        stats = smoke.summarize_latencies_ms(samples)
        self.assertEqual(stats["count"], 100)
        self.assertEqual(stats["p50_ms"], 50.0)
        self.assertEqual(stats["p95_ms"], 95.0)
        self.assertEqual(stats["p99_ms"], 99.0)
        self.assertEqual(stats["max_ms"], 100.0)

    def test_route_probe_canonicalization_identity_and_fail_closed(
        self,
    ) -> None:
        probe_bin = self._probe_bin()
        with tempfile.TemporaryDirectory() as root:
            root_path = Path(root)
            real_dirs = [root_path / f"disk{i}" for i in range(3)]
            for d in real_dirs:
                d.mkdir()
            symlink_dir = root_path / "disk0_link"
            symlink_dir.symlink_to(real_dirs[0])

            ns = b"tenant-alpha-v1"
            keys = [f"obj-{i:04d}".encode() for i in range(64)]

            routes_a = smoke.probe_routes(
                probe_bin,
                [str(d) for d in real_dirs],
                [10, 10, 10],
                ns,
                keys,
            )
            # Trailing slashes and symlink to the same directory canonicalize
            # to the exact same Ketama ring node IDs.
            routes_b = smoke.probe_routes(
                probe_bin,
                [
                    str(symlink_dir) + "/",
                    str(real_dirs[1]) + "/",
                    str(real_dirs[2]),
                ],
                [10, 10, 10],
                ns,
                keys,
            )
            self.assertEqual(routes_a, routes_b)
            self.assertEqual({idx for idx, _ in routes_a}, {0, 1, 2})

            # Verify first BlockKey.Filename() matches DFKVTENANT1 + DFKVKEY2.
            tenant = hashlib.sha256(
                b"DFKVTENANT1" + len(ns).to_bytes(8, "little") + ns
            ).digest()[:8]
            digest = hashlib.sha256(
                b"DFKVKEY2"
                + len(ns).to_bytes(8, "little")
                + ns
                + len(keys[0]).to_bytes(8, "little")
                + keys[0]
            ).digest()[:16]
            self.assertEqual(routes_a[0][1], (tenant + digest).hex())

            # Single-disk mode always routes to disk 0.
            single = smoke.probe_routes(
                probe_bin, [str(real_dirs[0])], [10], ns, keys[:4]
            )
            self.assertEqual([idx for idx, _ in single], [0, 0, 0, 0])

            # Duplicate canonical directories (real_dirs[0] and symlink_dir)
            # and malformed inputs must fail closed with non-zero exit codes.
            dup_cmd = [
                str(probe_bin),
                str(real_dirs[0]),
                "10",
                str(symlink_dir),
                "10",
            ]
            self.assertNotEqual(
                subprocess.run(
                    dup_cmd,
                    input="aa bb\n",
                    text=True,
                    capture_output=True,
                    check=False,
                ).returncode,
                0,
            )
            valid_cmd = [
                str(probe_bin),
                str(real_dirs[0]),
                "10",
                str(real_dirs[1]),
                "10",
            ]
            for bad_stdin in ("", "zz 11\n", "00 00 extra\n", "0 00\n"):
                with self.subTest(bad_stdin=bad_stdin):
                    self.assertNotEqual(
                        subprocess.run(
                            valid_cmd,
                            input=bad_stdin,
                            text=True,
                            capture_output=True,
                            check=False,
                        ).returncode,
                        0,
                    )

    def test_end_to_end_multi_disk_logstore_prefix_replay_and_metrics(
        self,
    ) -> None:
        raw_build = os.environ.get("DFKV_BUILD")
        if not raw_build:
            self.skipTest("DFKV_BUILD not provided")
        build_dir = Path(raw_build)
        for name in ("dfkv_server", "libdfkv.so", "dfkv_disk_route_probe"):
            if not (build_dir / name).exists():
                self.skipTest(f"{name} not built in {build_dir}")

        # Probe ctypes dlopen in a child process first: an ASan-instrumented
        # libdfkv.so aborts the host Python interpreter inside dlopen() when
        # libasan is not initial-exec preloaded, and a TSan-instrumented
        # libdfkv.so fails dlopen() with static TLS exhaustion.
        lib_path = build_dir / "libdfkv.so"
        dlopen_probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import ctypes, sys; ctypes.CDLL(sys.argv[1])",
                str(lib_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if dlopen_probe.returncode != 0:
            diag = f"{dlopen_probe.stdout}\n{dlopen_probe.stderr}".lower()
            if any(
                marker in diag
                for marker in (
                    "asan",
                    "tsan",
                    "sanitizer",
                    "static tls block",
                )
            ):
                self.skipTest(
                    "sanitizer-instrumented libdfkv.so cannot be dlopened into "
                    f"stock Python without preload: {dlopen_probe.stderr.strip()}"
                )
            self.fail(
                f"ctypes failed to load {lib_path} "
                f"(rc={dlopen_probe.returncode}): {dlopen_probe.stderr}"
            )

        with tempfile.TemporaryDirectory(prefix="dfkv_lse_replay_") as root:
            root_path = Path(root)
            disks = [root_path / f"d{i}" for i in range(3)]
            report_file = root_path / "report.json"
            summary = smoke.run_smoke(
                build_dir=build_dir,
                cache_dirs=disks,
                transport="tcp",
                slab_write="buffered",
                ram_tier="off",
                relocate_pct=10,
                retain_ttl_s=120,
                workers=2,
                metrics_poll_ms=50,
                per_disk_cap_bytes=32 << 20,
                block_bytes=524288,
                ghost_capacity=128,
                sessions=2,
                shared_prefix_blocks=3,
                turn_blocks=2,
                turns=3,
                noise_waves=3,
                noise_blocks_per_wave=32,
                report_path=report_file,
            )

            self.assertTrue(report_file.is_file())
            self.assertEqual(summary["relocate_pct"], 10)
            self.assertEqual(summary["retain_ttl_s"], 120)
            self.assertEqual(summary["workers"], 2)
            self.assertEqual(sum(summary["route_oracle_counts"]), 24)
            self.assertGreater(summary["retain_applied"], 0)
            self.assertGreater(
                summary["latency"]["prefix_get"]["count"], 0
            )
            self.assertGreater(
                summary["latency"]["prefix_get"]["p99_ms"], 0.0
            )
            metrics = summary["metrics"]
            self.assertEqual(metrics["lse_eviction_ghost_capacity"], 3 * 128)
            self.assertGreater(metrics["lse_records_evicted_total"], 0)
            self.assertGreater(metrics["lse_evicted_unread_total"], 0)
            self.assertEqual(
                metrics["lse_eviction_ghost_recorded_total"],
                metrics["lse_records_evicted_total"],
            )
            self.assertGreater(
                metrics["lse_eviction_ghost_read_misses_total"], 0
            )
            self.assertGreater(
                metrics["lse_eviction_ghost_read_history_matches_total"], 0
            )


if __name__ == "__main__":
    unittest.main()
