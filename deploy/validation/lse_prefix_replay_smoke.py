#!/usr/bin/env python3
"""LSE (LogStore) continuous-prefix replay & route-oracle smoke harness."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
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


def summarize_latencies_ms(samples_ms: Sequence[float]) -> dict[str, float | int]:
    """Compute deterministic nearest-rank latency quantiles in milliseconds."""
    if not samples_ms:
        return {
            "count": 0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    ordered = sorted(float(v) for v in samples_ms)
    n = len(ordered)

    def _pct(p: float) -> float:
        idx = max(0, min(n - 1, math.ceil((p / 100.0) * n) - 1))
        return round(ordered[idx], 3)

    return {
        "count": n,
        "p50_ms": _pct(50.0),
        "p95_ms": _pct(95.0),
        "p99_ms": _pct(99.0),
        "max_ms": round(ordered[-1], 3),
    }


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
    """Thin ctypes wrapper around libdfkv.so v2 batch PUT/GET/RETAIN APIs."""

    def __init__(
        self,
        lib_path: Path,
        members: str,
        key_namespace: bytes,
        transport: str,
    ) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind()
        self._has_retain = cabi.bind_retain(self._lib)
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

    def batch_retain(
        self, keys: Sequence[bytes], ttl_s: int, mode: int
    ) -> list[int]:
        if not keys:
            return []
        if not self._has_retain:
            raise RuntimeError("libdfkv does not export dfkv_batch_retain")
        return cabi.call_batch_retain(
            self._lib, self._handle, keys, ttl_s, mode
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dfkv_close(self._handle)
            self._handle = None
        self._restore_env()


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return int(resp.status), resp.read().decode("utf-8", errors="replace")


class _BackgroundMetricsPoller:
    """Out-of-band /metrics scraper isolated from foreground data-plane timing."""

    def __init__(self, url: str, interval_ms: int) -> None:
        self._url = url
        self._interval_s = max(0.01, interval_ms / 1000.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.scrapes = 0
        self.errors = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                code, text = _http_get(self._url, timeout=2.0)
                if code == 200 and text:
                    self.scrapes += 1
                else:
                    self.errors += 1
            except Exception:
                if not self._stop.is_set():
                    self.errors += 1
            self._stop.wait(self._interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def run_smoke(
    *,
    build_dir: Path,
    cache_dirs: Sequence[Path],
    transport: str = "tcp",
    rdma_dev: str = "",
    server_uring: int = 1,
    slab_write: str = "buffered",
    ram_tier: str = "off",
    ram_tier_bytes: int = 64 << 20,
    relocate_pct: int = 10,
    retain_ttl_s: int = 0,
    workers: int = 1,
    metrics_poll_ms: int = 250,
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
    if ram_tier not in ("off", "on"):
        raise ValueError(f"ram_tier must be 'off' or 'on', got {ram_tier!r}")
    if not (0 <= relocate_pct <= 100):
        raise ValueError(f"relocate_pct must be in [0, 100], got {relocate_pct}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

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
        ram_tier,
        "--disk-hash-weight",
        str(disk_weight),
        "--eviction-ghost-capacity-per-disk",
        str(ghost_capacity),
        "--metrics-bind",
        "127.0.0.1",
        "--metrics-port",
        str(metrics_port),
    ]
    if ram_tier == "on":
        argv.extend(["--ram-tier-bytes", str(ram_tier_bytes)])
    if transport == "rdma":
        argv.extend(["--rdma-port", "0", "--server-uring", str(server_uring)])
        if rdma_dev:
            argv.extend(["--rdma-dev", rdma_dev])

    server_env = dict(os.environ)
    server_env["DFKV_LSE_RELOCATE_PCT"] = str(relocate_pct)

    t_start = time.monotonic()
    proc: subprocess.Popen[str] | None = None
    client: NativeClient | None = None
    poller: _BackgroundMetricsPoller | None = None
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

        # Step 1: Route-oracle qualification before pressure workload (when RAM
        # write-back is off, PUTs land synchronously on the routed LogStore).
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

        observed_counts: list[int] = [0] * len(dir_strings)
        qual_deadline = time.monotonic() + 5.0
        while True:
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
                    or metric_sum(
                        qual_samples, "dfkv_disk_objects", {"disk": d}
                    )
                )
                for d in dir_strings
            ]
            if observed_counts == expected_counts:
                break
            if time.monotonic() >= qual_deadline:
                raise AssertionError(
                    f"route oracle mismatch: expected {expected_counts}, "
                    f"observed {observed_counts}"
                )
            time.sleep(0.05)

        # Start isolated background /metrics poller before replay traffic.
        if metrics_poll_ms > 0:
            poller = _BackgroundMetricsPoller(
                f"http://127.0.0.1:{metrics_port}/metrics", metrics_poll_ms
            )
            poller.start()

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

        put_latencies_ms: list[float] = []
        prefix_get_latencies_ms: list[float] = []
        retain_calls = 0
        retain_applied = 0
        stats_lock = threading.Lock()

        def timed_put(keys: Sequence[bytes], vals: Sequence[bytes]) -> list[int]:
            assert client is not None
            t0 = time.perf_counter()
            st = client.batch_put(keys, vals)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with stats_lock:
                put_latencies_ms.append(dt_ms)
            return st

        def timed_prefix_get(
            keys: Sequence[bytes],
        ) -> tuple[list[int], list[bytes | None]]:
            assert client is not None
            t0 = time.perf_counter()
            st, vals = client.batch_get(keys, block_bytes)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with stats_lock:
                prefix_get_latencies_ms.append(dt_ms)
            return st, vals

        # Seed shared system prefixes for every session, read them once so
        # LogStore marks them referenced=true, and optionally retain them.
        for chain in session_chains:
            prefix = chain[:shared_prefix_blocks]
            put_st = timed_put(prefix, [payload_map[k] for k in prefix])
            if any(st not in (DFKV_ST_OK, DFKV_ST_CACHE_FULL) for st in put_st):
                raise RuntimeError(f"prefix seed PUT error: {put_st}")
            get_st, got = timed_prefix_get(prefix)
            _ = longest_contiguous_prefix(
                get_st, got, [payload_map[k] for k in prefix]
            )
            if retain_ttl_s > 0:
                ret_st = client.batch_retain(
                    prefix, retain_ttl_s, cabi.DFKV_RETAIN_SET
                )
                retain_calls += 1
                retain_applied += sum(
                    1 for r in ret_st if r in cabi.RETAIN_PROTECTED_CODES
                )

        noise_keys_written: list[bytes] = []
        total_prefix_queries = 0
        total_prefix_blocks_requested = 0
        total_contiguous_hit_blocks = 0

        def run_session_turn(chain: list[bytes], turn_idx: int) -> None:
            nonlocal total_prefix_queries, total_prefix_blocks_requested
            nonlocal total_contiguous_hit_blocks, retain_calls, retain_applied
            assert client is not None
            upto = shared_prefix_blocks + turn_idx * turn_blocks
            query_keys = chain[:upto]
            expected_vals = [payload_map[k] for k in query_keys]
            get_st, got_vals = timed_prefix_get(query_keys)
            contig = longest_contiguous_prefix(get_st, got_vals, expected_vals)
            if retain_ttl_s > 0 and shared_prefix_blocks > 0:
                ret_st = client.batch_retain(
                    chain[:shared_prefix_blocks],
                    retain_ttl_s,
                    cabi.DFKV_RETAIN_REFRESH,
                )
                applied = sum(
                    1 for r in ret_st if r in cabi.RETAIN_PROTECTED_CODES
                )
            else:
                applied = 0

            new_keys = chain[upto : upto + turn_blocks]
            new_vals = [payload_map[k] for k in new_keys]
            put_new = timed_put(new_keys, new_vals)
            if any(
                st not in (DFKV_ST_OK, DFKV_ST_CACHE_FULL) for st in put_new
            ):
                raise RuntimeError(f"turn PUT failed: {put_new}")

            with stats_lock:
                total_prefix_queries += 1
                total_prefix_blocks_requested += len(query_keys)
                total_contiguous_hit_blocks += contig
                if retain_ttl_s > 0 and shared_prefix_blocks > 0:
                    retain_calls += 1
                    retain_applied += applied

        for turn in range(turns):
            # Inject write-once pollution wave to force segment sealing &
            # cleaner/inline eviction on the backing LogStore disks.
            wave_idx = turn % max(1, noise_waves)
            wave_keys = [
                f"noise-t{turn:02d}-w{wave_idx:02d}-{i:04d}".encode()
                for i in range(noise_blocks_per_wave)
            ]
            wave_vals = [deterministic_payload(k, block_bytes) for k in wave_keys]
            put_st = timed_put(wave_keys, wave_vals)
            for k, st in zip(wave_keys, put_st):
                if st == DFKV_ST_OK:
                    noise_keys_written.append(k)
                elif st != DFKV_ST_CACHE_FULL:
                    raise RuntimeError(f"noise PUT failed status={st}")

            if workers == 1 or len(session_chains) <= 1:
                for chain in session_chains:
                    run_session_turn(chain, turn)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [
                        pool.submit(run_session_turn, chain, turn)
                        for chain in session_chains
                    ]
                    for fut in futures:
                        fut.result()

        # Probe older noise keys to exercise eviction-ghost miss correlation.
        probe_noise = noise_keys_written[: min(32, len(noise_keys_written))]
        if probe_noise:
            _ = client.batch_get(probe_noise, block_bytes)

        if poller is not None:
            poller.stop()

        _, final_prom = _http_get(f"http://127.0.0.1:{metrics_port}/metrics")
        final_samples = parse_prometheus(final_prom)

        client.close()
        client = None

        proc.terminate()
        exit_rc = proc.wait(timeout=15)
        if proc.stdout is not None:
            proc.stdout.close()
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
        if poller is not None and poller.errors != 0:
            raise AssertionError(
                f"background /metrics poller saw {poller.errors} errors"
            )

        summary = {
            "transport": transport,
            "server_uring": server_uring if transport == "rdma" else 0,
            "ram_tier": ram_tier,
            "ram_tier_bytes": ram_tier_bytes if ram_tier == "on" else 0,
            "relocate_pct": relocate_pct,
            "retain_ttl_s": retain_ttl_s,
            "workers": workers,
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
            "retain_calls": retain_calls,
            "retain_applied": retain_applied,
            "background_metrics_scrapes": (
                poller.scrapes if poller is not None else 0
            ),
            "latency": {
                "prefix_get": summarize_latencies_ms(prefix_get_latencies_ms),
                "batch_put": summarize_latencies_ms(put_latencies_ms),
            },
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
                "ram_hit_total": int(
                    metric_sum(final_samples, "dfkv_ram_hit_total")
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
                "lse_protected_evictions_total": int(
                    metric_sum(
                        final_samples, "dfkv_lse_protected_evictions_total"
                    )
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
        if poller is not None:
            poller.stop()
        if client is not None:
            client.close()
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if proc.stdout is not None:
                proc.stdout.close()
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
    parser.add_argument(
        "--ram-tier", choices=("off", "on"), default="off"
    )
    parser.add_argument("--ram-tier-mib", type=int, default=64)
    parser.add_argument("--relocate-pct", type=int, default=10)
    parser.add_argument(
        "--retain-ttl-s",
        type=int,
        default=0,
        help="Shared-prefix RETAIN TTL in seconds (0 = RETAIN disabled)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--metrics-poll-ms", type=int, default=250)
    parser.add_argument("--per-disk-cap-mib", type=int, default=32)
    parser.add_argument("--block-kib", type=int, default=512)
    parser.add_argument("--ghost-capacity", type=int, default=256)
    parser.add_argument("--sessions", type=int, default=3)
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
        ram_tier=args.ram_tier,
        ram_tier_bytes=args.ram_tier_mib << 20,
        relocate_pct=args.relocate_pct,
        retain_ttl_s=args.retain_ttl_s,
        workers=args.workers,
        metrics_poll_ms=args.metrics_poll_ms,
        per_disk_cap_bytes=args.per_disk_cap_mib << 20,
        block_bytes=args.block_kib << 10,
        ghost_capacity=args.ghost_capacity,
        sessions=args.sessions,
        turns=args.turns,
        noise_blocks_per_wave=args.noise_blocks_per_wave,
        report_path=args.report,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
