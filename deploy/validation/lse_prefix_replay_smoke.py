#!/usr/bin/env python3
"""LSE (LogStore) continuous-prefix replay & route-oracle smoke harness."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
COMMON_SRC = REPO_ROOT / "integration" / "common" / "src"
if str(COMMON_SRC) not in sys.path:
    sys.path.insert(0, str(COMMON_SRC))

from dfkv_common import cabi  # noqa: E402

DFKV_ST_OK = 0
DFKV_ST_NOT_FOUND = 1
DFKV_ST_CACHE_FULL = 2

_RDMA_LISTENING_RE = re.compile(
    r"dfkv_server RDMA listening \(TCP bootstrap\) on port (\d+)"
)
_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+0-9.eE]+)$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _unescape_prom_label(raw: str) -> str:
    return (
        raw.replace(r"\\", "\\")
        .replace(r"\"", '"')
        .replace(r"\n", "\n")
    )


def parse_prometheus(text: str) -> list[tuple[str, dict[str, str], float]]:
    """Parse Prometheus text exposition into (name, labels, value) tuples."""
    samples: list[tuple[str, dict[str, str], float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        name, raw_labels, raw_val = match.groups()
        labels: dict[str, str] = {}
        if raw_labels:
            for lm in _PROM_LABEL_RE.finditer(raw_labels):
                labels[lm.group(1)] = _unescape_prom_label(lm.group(2))
        samples.append((name, labels, float(raw_val)))
    return samples


def metric_sum(
    samples: Sequence[tuple[str, dict[str, str], float]],
    metric_name: str,
    required_labels: dict[str, str] | None = None,
) -> float:
    total = 0.0
    for name, labels, val in samples:
        if name != metric_name:
            continue
        if required_labels and any(
            labels.get(k) != v for k, v in required_labels.items()
        ):
            continue
        total += val
    return total


def deterministic_payload(key: bytes, size: int) -> bytes:
    """Generate deterministic non-compressible payload bytes for ``key``."""
    seed = hashlib.blake2b(key, digest_size=32).digest()
    repeats = (size + len(seed) - 1) // len(seed)
    buf = bytearray((seed * repeats)[:size])
    # Stamp head and tail with exact key/length markers so truncated or shifted
    # buffers always fail byte verification.
    header = hashlib.sha256(key + size.to_bytes(8, "little")).digest()
    if size >= len(header):
        buf[: len(header)] = header
        buf[-len(header) :] = header[::-1]
    return bytes(buf)


def longest_contiguous_prefix(
    statuses: Sequence[int],
    got_payloads: Sequence[bytes | None],
    expected_payloads: Sequence[bytes],
) -> int:
    """Return longest contiguous prefix hit length starting at block 0.

    Matches LLM KV-cache prefix semantics: a miss at block ``k`` prevents using
    any cached block at ``>= k``. Any ``DFKV_ST_OK`` block whose payload bytes
    differ from ``expected_payloads[i]`` raises ``ValueError``.
    """
    if not (len(statuses) == len(got_payloads) == len(expected_payloads)):
        raise ValueError("prefix result length mismatch")
    contiguous = 0
    hole_seen = False
    for idx, (st, got, want) in enumerate(
        zip(statuses, got_payloads, expected_payloads)
    ):
        if st == DFKV_ST_OK:
            if got != want:
                raise ValueError(f"byte mismatch on hit block {idx}")
            if not hole_seen:
                contiguous += 1
        elif st == DFKV_ST_NOT_FOUND:
            hole_seen = True
        else:
            raise RuntimeError(f"unexpected GET status {st} at block {idx}")
    return contiguous


def probe_routes(
    probe_bin: Path,
    dirs: Sequence[str],
    weights: Sequence[int],
    key_namespace: bytes,
    keys: Sequence[bytes],
) -> list[tuple[int, str]]:
    """Query the C++ production routing oracle for ``(disk_index, filename)``."""
    if len(dirs) != len(weights) or not dirs:
        raise ValueError("dirs and weights must be non-empty and same length")
    if not keys:
        raise ValueError("keys must be non-empty")
    cmd = [str(probe_bin)]
    for path, weight in zip(dirs, weights):
        cmd.extend([str(path), str(weight)])
    ns_hex = key_namespace.hex()
    stdin_lines = "".join(f"{ns_hex} {k.hex()}\n" for k in keys)
    proc = subprocess.run(
        cmd,
        input=stdin_lines,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(
            f"dfkv_disk_route_probe failed rc={proc.returncode}: {proc.stderr}"
        )
    out_lines = proc.stdout.splitlines()
    if len(out_lines) != len(keys):
        raise ValueError("probe line count mismatch")
    routes: list[tuple[int, str]] = []
    for raw in out_lines:
        parts = raw.split()
        if len(parts) != 2:
            raise ValueError(f"malformed probe line: {raw!r}")
        disk_idx = int(parts[0])
        if disk_idx < 0 or disk_idx >= len(dirs) or len(parts[1]) != 48:
            raise ValueError(f"invalid probe entry: {raw!r}")
        routes.append((disk_idx, parts[1]))
    return routes


class NativeClient:
    """Thin ctypes wrapper around libdfkv.so v2 batch PUT/GET APIs."""

    def __init__(
        self,
        lib_path: Path,
        members: str,
        key_namespace: bytes,
        transport: str,
    ) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind()
        self._saved_rdma = os.environ.get("DFKV_RDMA")
        os.environ["DFKV_RDMA"] = "1" if transport == "rdma" else "0"
        try:
            self._options = cabi.make_client_options_v2(
                key_namespace, members=members, batch_concurrency=8
            )
            self._handle = self._lib.dfkv_open_v2(ctypes.byref(self._options))
            if not self._handle:
                raise RuntimeError("dfkv_open_v2 returned NULL")
            raw_mode = self._lib.dfkv_transport_mode(self._handle)
            self.transport_mode = (
                raw_mode.decode("utf-8", errors="replace") if raw_mode else ""
            )
            if transport == "rdma" and self.transport_mode != "rdma":
                self.close()
                raise RuntimeError(
                    f"expected RDMA transport, got {self.transport_mode!r}"
                )
            if transport == "tcp" and not self.transport_mode.startswith("tcp"):
                self.close()
                raise RuntimeError(
                    f"expected TCP transport, got {self.transport_mode!r}"
                )
        except Exception:
            self._restore_env()
            raise

    def _restore_env(self) -> None:
        if self._saved_rdma is None:
            os.environ.pop("DFKV_RDMA", None)
        else:
            os.environ["DFKV_RDMA"] = self._saved_rdma

    def _bind(self) -> None:
        self._lib.dfkv_open_v2.argtypes = [
            ctypes.POINTER(cabi.DfkvClientOptionsV2)
        ]
        self._lib.dfkv_open_v2.restype = ctypes.c_void_p
        self._lib.dfkv_close.argtypes = [ctypes.c_void_p]
        self._lib.dfkv_close.restype = None
        self._lib.dfkv_transport_mode.argtypes = [ctypes.c_void_p]
        self._lib.dfkv_transport_mode.restype = ctypes.c_char_p
        self._lib.dfkv_batch_put_st.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self._lib.dfkv_batch_put_st.restype = ctypes.c_int
        self._lib.dfkv_batch_get_auto_st.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        self._lib.dfkv_batch_get_auto_st.restype = ctypes.c_int

    def batch_put(
        self, keys: Sequence[bytes], payloads: Sequence[bytes]
    ) -> list[int]:
        n = len(keys)
        if n == 0:
            return []
        key_arr, key_lens, key_owners = cabi.make_key_array(keys)
        val_owners = [ctypes.create_string_buffer(p, len(p)) for p in payloads]
        ptrs = (ctypes.c_void_p * n)(
            *[ctypes.addressof(buf) for buf in val_owners]
        )
        sizes = (ctypes.c_uint64 * n)(*[len(p) for p in payloads])
        out_ok = (ctypes.c_int * n)()
        out_st = (ctypes.c_uint8 * n)()
        rc = self._lib.dfkv_batch_put_st(
            self._handle, key_arr, key_lens, ptrs, sizes, n, out_ok, out_st
        )
        del key_owners, val_owners
        if rc != 0:
            raise RuntimeError(f"dfkv_batch_put_st failed rc={rc}")
        return [int(s) for s in out_st]

    def batch_get(
        self, keys: Sequence[bytes], max_len: int
    ) -> tuple[list[int], list[bytes | None]]:
        n = len(keys)
        if n == 0:
            return [], []
        key_arr, key_lens, key_owners = cabi.make_key_array(keys)
        dst_owners = [ctypes.create_string_buffer(max_len) for _ in range(n)]
        ptrs = (ctypes.c_void_p * n)(
            *[ctypes.addressof(buf) for buf in dst_owners]
        )
        caps = (ctypes.c_uint64 * n)(*([max_len] * n))
        out_hit = (ctypes.c_int * n)()
        out_len = (ctypes.c_uint64 * n)()
        out_st = (ctypes.c_uint8 * n)()
        rc = self._lib.dfkv_batch_get_auto_st(
            self._handle,
            key_arr,
            key_lens,
            ptrs,
            caps,
            n,
            out_hit,
            out_len,
            out_st,
        )
        del key_owners
        if rc != 0:
            raise RuntimeError(f"dfkv_batch_get_auto_st failed rc={rc}")
        statuses = [int(s) for s in out_st]
        results: list[bytes | None] = []
        for idx, st in enumerate(statuses):
            if st == DFKV_ST_OK:
                results.append(dst_owners[idx].raw[: int(out_len[idx])])
            else:
                results.append(None)
        return statuses, results

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dfkv_close(self._handle)
            self._handle = None
        self._restore_env()


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return int(resp.status), resp.read().decode("utf-8", errors="replace")


def run_smoke(
    *,
    build_dir: Path,
    cache_dirs: Sequence[Path],
    transport: str = "tcp",
    rdma_dev: str = "",
    server_uring: int = 1,
    slab_write: str = "buffered",
    per_disk_cap_bytes: int = 32 << 20,
    block_bytes: int = 524288,
    ghost_capacity: int = 256,
    sessions: int = 3,
    shared_prefix_blocks: int = 4,
    turn_blocks: int = 2,
    turns: int = 4,
    noise_waves: int = 4,
    noise_blocks_per_wave: int = 24,
    disk_weight: int = 10,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Run an end-to-end multi-disk LogStore continuous-prefix smoke test."""
    server_bin = build_dir / "dfkv_server"
    lib_path = build_dir / "libdfkv.so"
    probe_bin = build_dir / "dfkv_disk_route_probe"
    for binary in (server_bin, lib_path, probe_bin):
        if not binary.exists():
            raise FileNotFoundError(f"missing build artifact: {binary}")

    for d in cache_dirs:
        d.mkdir(parents=True, exist_ok=True)

    dir_strings = [str(d) for d in cache_dirs]
    total_cap = per_disk_cap_bytes * len(cache_dirs)
    metrics_port = _pick_free_port()
    ns_bytes = b"lse-prefix-replay-v1"

    log_dir = Path(tempfile.mkdtemp(prefix="dfkv_lse_smoke_log_"))
    log_path = log_dir / "server.log"

    argv = [
        str(server_bin),
        "--dir",
        ",".join(dir_strings),
        "--port",
        "0",
        "--cap",
        str(total_cap),
        "--store-engine",
        "log",
        "--slab-write",
        slab_write,
        "--ram-tier",
        "off",
        "--disk-hash-weight",
        str(disk_weight),
        "--eviction-ghost-capacity-per-disk",
        str(ghost_capacity),
        "--metrics-bind",
        "127.0.0.1",
        "--metrics-port",
        str(metrics_port),
    ]
    if transport == "rdma":
        argv.extend(["--rdma-port", "0", "--server-uring", str(server_uring)])
        if rdma_dev:
            argv.extend(["--rdma-dev", rdma_dev])

    server_env = dict(os.environ)
    server_env["DFKV_LSE_RELOCATE_PCT"] = "100"

    t_start = time.monotonic()
    proc: subprocess.Popen[str] | None = None
    client: NativeClient | None = None
    try:
        with open(log_path, "w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(
                argv,
                stdout=subprocess.PIPE,
                stderr=log_file,
                text=True,
                env=server_env,
            )
        assert proc.stdout is not None
        greeting = proc.stdout.readline().strip()
        if not greeting.startswith("PORT "):
            proc.wait(timeout=5)
            raise RuntimeError(
                f"dfkv_server failed startup: {greeting!r} "
                f"log={log_path.read_text(encoding='utf-8')[-2000:]}"
            )
        tcp_port = int(greeting.split()[1])

        data_port = tcp_port
        if transport == "rdma":
            deadline = time.monotonic() + 20.0
            found_rdma = None
            while time.monotonic() < deadline:
                m = _RDMA_LISTENING_RE.search(
                    log_path.read_text(encoding="utf-8", errors="replace")
                )
                if m:
                    found_rdma = int(m.group(1))
                    break
                if proc.poll() is not None:
                    break
                time.sleep(0.05)
            if found_rdma is None:
                raise RuntimeError(
                    "RDMA listener did not come up: "
                    + log_path.read_text(encoding="utf-8")[-2000:]
                )
            data_port = found_rdma

        # Wait for /readyz HTTP 200.
        ready_deadline = time.monotonic() + 15.0
        while True:
            try:
                code, _ = _http_get(
                    f"http://127.0.0.1:{metrics_port}/readyz", timeout=2.0
                )
                if code == 200:
                    break
            except Exception:
                if time.monotonic() >= ready_deadline:
                    raise
                time.sleep(0.05)

        members = f"node0=127.0.0.1:{data_port}"
        client = NativeClient(lib_path, members, ns_bytes, transport)

        # Step 1: Route-oracle qualification before pressure workload.
        qual_keys = [f"qual-block-{i:04d}".encode() for i in range(24)]
        qual_payloads = [deterministic_payload(k, 4096) for k in qual_keys]
        expected_routes = probe_routes(
            probe_bin,
            dir_strings,
            [disk_weight] * len(dir_strings),
            ns_bytes,
            qual_keys,
        )
        expected_counts = [0] * len(dir_strings)
        for disk_idx, _ in expected_routes:
            expected_counts[disk_idx] += 1

        qual_statuses = client.batch_put(qual_keys, qual_payloads)
        if any(st != DFKV_ST_OK for st in qual_statuses):
            raise RuntimeError(f"qualification PUT failed: {qual_statuses}")

        _, prom_after_qual = _http_get(
            f"http://127.0.0.1:{metrics_port}/metrics"
        )
        qual_samples = parse_prometheus(prom_after_qual)
        observed_counts = [
            int(
                metric_sum(
                    qual_samples,
                    "dfkv_disk_objects",
                    {"disk": str(Path(d).resolve())},
                )
                or metric_sum(qual_samples, "dfkv_disk_objects", {"disk": d})
            )
            for d in dir_strings
        ]
        if observed_counts != expected_counts:
            raise AssertionError(
                f"route oracle mismatch: expected {expected_counts}, "
                f"observed {observed_counts}"
            )

        # Step 2: Continuous-prefix replay interleaved with write-once pollution.
        session_chains: list[list[bytes]] = []
        payload_map: dict[bytes, bytes] = {}
        for s_idx in range(sessions):
            chain: list[bytes] = []
            for b_idx in range(shared_prefix_blocks + turns * turn_blocks):
                key = f"sess-{s_idx:02d}-blk-{b_idx:04d}".encode()
                chain.append(key)
                payload_map[key] = deterministic_payload(key, block_bytes)
            session_chains.append(chain)

        # Seed shared system prefixes for every session and read them once so
        # LogStore marks them referenced=true (eligible for cleaner relocation).
        for chain in session_chains:
            prefix = chain[:shared_prefix_blocks]
            put_st = client.batch_put(
                prefix, [payload_map[k] for k in prefix]
            )
            if any(st not in (DFKV_ST_OK, DFKV_ST_CACHE_FULL) for st in put_st):
                raise RuntimeError(f"prefix seed PUT error: {put_st}")
            get_st, got = client.batch_get(prefix, block_bytes)
            _ = longest_contiguous_prefix(
                get_st, got, [payload_map[k] for k in prefix]
            )

        noise_keys_written: list[bytes] = []
        total_prefix_queries = 0
        total_prefix_blocks_requested = 0
        total_contiguous_hit_blocks = 0

        for turn in range(turns):
            # Inject write-once pollution wave to force segment sealing &
            # cleaner/inline eviction on the backing LogStore disks.
            wave_idx = turn % max(1, noise_waves)
            wave_keys = [
                f"noise-t{turn:02d}-w{wave_idx:02d}-{i:04d}".encode()
                for i in range(noise_blocks_per_wave)
            ]
            wave_vals = [deterministic_payload(k, block_bytes) for k in wave_keys]
            put_st = client.batch_put(wave_keys, wave_vals)
            for k, st in zip(wave_keys, put_st):
                if st == DFKV_ST_OK:
                    noise_keys_written.append(k)
                elif st != DFKV_ST_CACHE_FULL:
                    raise RuntimeError(f"noise PUT failed status={st}")

            # Replay conversational prefix GET + append new turn blocks.
            for chain in session_chains:
                upto = shared_prefix_blocks + turn * turn_blocks
                query_keys = chain[:upto]
                expected_vals = [payload_map[k] for k in query_keys]
                get_st, got_vals = client.batch_get(query_keys, block_bytes)
                contig = longest_contiguous_prefix(
                    get_st, got_vals, expected_vals
                )
                total_prefix_queries += 1
                total_prefix_blocks_requested += len(query_keys)
                total_contiguous_hit_blocks += contig

                new_keys = chain[upto : upto + turn_blocks]
                new_vals = [payload_map[k] for k in new_keys]
                put_new = client.batch_put(new_keys, new_vals)
                if any(
                    st not in (DFKV_ST_OK, DFKV_ST_CACHE_FULL) for st in put_new
                ):
                    raise RuntimeError(f"turn PUT failed: {put_new}")

        # Probe older noise keys to exercise eviction-ghost miss correlation.
        probe_noise = noise_keys_written[: min(32, len(noise_keys_written))]
        if probe_noise:
            _ = client.batch_get(probe_noise, block_bytes)

        _, final_prom = _http_get(f"http://127.0.0.1:{metrics_port}/metrics")
        final_samples = parse_prometheus(final_prom)

        client.close()
        client = None

        proc.terminate()
        exit_rc = proc.wait(timeout=15)
        proc = None
        if exit_rc != 0:
            raise RuntimeError(f"dfkv_server exited non-zero on stop: {exit_rc}")

        elapsed_s = time.monotonic() - t_start

        # Verify health, engine="log", zero I/O errors, and LSE metrics.
        storage_healthy = int(metric_sum(final_samples, "dfkv_storage_healthy"))
        log_disks = int(
            metric_sum(
                final_samples, "dfkv_disk_engine_info", {"engine": "log"}
            )
        )
        io_errors = int(metric_sum(final_samples, "dfkv_errors_total"))
        if storage_healthy != 1:
            raise AssertionError(f"dfkv_storage_healthy={storage_healthy}")
        if log_disks != len(cache_dirs):
            raise AssertionError(
                f"expected {len(cache_dirs)} log disks, got {log_disks}"
            )
        if io_errors != 0:
            raise AssertionError(f"unexpected dfkv_errors_total={io_errors}")

        summary = {
            "transport": transport,
            "server_uring": server_uring if transport == "rdma" else 0,
            "disks": len(cache_dirs),
            "per_disk_cap_bytes": per_disk_cap_bytes,
            "block_bytes": block_bytes,
            "elapsed_sec": round(elapsed_s, 3),
            "route_oracle_counts": observed_counts,
            "prefix_queries": total_prefix_queries,
            "prefix_blocks_requested": total_prefix_blocks_requested,
            "contiguous_prefix_hit_blocks": total_contiguous_hit_blocks,
            "contiguous_prefix_hit_rate": round(
                total_contiguous_hit_blocks
                / max(1, total_prefix_blocks_requested),
                4,
            ),
            "metrics": {
                "cache_put_total": int(
                    metric_sum(final_samples, "dfkv_cache_put_total")
                ),
                "cache_hit_total": int(
                    metric_sum(final_samples, "dfkv_cache_hit_total")
                ),
                "cache_miss_total": int(
                    metric_sum(final_samples, "dfkv_cache_miss_total")
                ),
                "lse_segments_reclaimed_total": int(
                    metric_sum(
                        final_samples, "dfkv_lse_segments_reclaimed_total"
                    )
                ),
                "lse_records_relocated_total": int(
                    metric_sum(
                        final_samples, "dfkv_lse_records_relocated_total"
                    )
                ),
                "lse_relocated_reread_total": int(
                    metric_sum(final_samples, "dfkv_lse_relocated_reread_total")
                ),
                "lse_records_evicted_total": int(
                    metric_sum(final_samples, "dfkv_lse_records_evicted_total")
                ),
                "lse_evicted_unread_total": int(
                    metric_sum(final_samples, "dfkv_lse_evicted_unread_total")
                ),
                "lse_inline_evicted_records_total": int(
                    metric_sum(
                        final_samples, "dfkv_lse_inline_evicted_records_total"
                    )
                ),
                "lse_eviction_ghost_capacity": int(
                    metric_sum(
                        final_samples, "dfkv_lse_eviction_ghost_capacity"
                    )
                ),
                "lse_eviction_ghost_recorded_total": int(
                    metric_sum(
                        final_samples, "dfkv_lse_eviction_ghost_recorded_total"
                    )
                ),
                "lse_eviction_ghost_read_misses_total": int(
                    metric_sum(
                        final_samples,
                        "dfkv_lse_eviction_ghost_read_misses_total",
                    )
                ),
                "lse_eviction_ghost_read_history_matches_total": int(
                    metric_sum(
                        final_samples,
                        "dfkv_lse_eviction_ghost_read_history_matches_total",
                    )
                ),
                "uring_reads_total": int(
                    metric_sum(final_samples, "dfkv_uring_reads_total")
                ),
            },
        }
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return summary
    finally:
        if client is not None:
            client.close()
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        for child in log_dir.glob("*"):
            child.unlink(missing_ok=True)
        log_dir.rmdir()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument(
        "--dirs",
        type=str,
        required=True,
        help="Comma-separated LogStore directories",
    )
    parser.add_argument(
        "--transport", choices=("tcp", "rdma"), default="tcp"
    )
    parser.add_argument("--rdma-dev", type=str, default="")
    parser.add_argument("--server-uring", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--slab-write", choices=("direct", "buffered"), default="buffered"
    )
    parser.add_argument("--per-disk-cap-mib", type=int, default=32)
    parser.add_argument("--block-kib", type=int, default=512)
    parser.add_argument("--ghost-capacity", type=int, default=256)
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--noise-blocks-per-wave", type=int, default=24)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    dirs = [Path(p) for p in args.dirs.split(",") if p]
    summary = run_smoke(
        build_dir=args.build_dir,
        cache_dirs=dirs,
        transport=args.transport,
        rdma_dev=args.rdma_dev,
        server_uring=args.server_uring,
        slab_write=args.slab_write,
        per_disk_cap_bytes=args.per_disk_cap_mib << 20,
        block_bytes=args.block_kib << 10,
        ghost_capacity=args.ghost_capacity,
        turns=args.turns,
        noise_blocks_per_wave=args.noise_blocks_per_wave,
        report_path=args.report,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
