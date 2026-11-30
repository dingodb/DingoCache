#!/usr/bin/env python3
"""S4 shadow-only B1/B2/B3 measurements using the real CycleStore brpc client.

No result in this harness is a performance-gate verdict.  Every measured RPC is
an actual generated CycleStore Lookup or Commit call against a three-process
braft group.  Admin operations are used only for test clock, status, GC and
checkpoint control, never as substitutes for measured business requests.
"""

import argparse
import base64
import concurrent.futures
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
import traceback

from raft_business_integration_test import BusinessCluster, b64
from raft_integration_test import integer


COMMIT_FIELDS = {
    "outcome", "logicalCommitApplied", "billingEligibleForNewCycle",
    "rootGeneration", "observedCurrentGeneration", "acceptedAtMs",
    "applyIndex", "lockedTtl", "leaseId", "leaseExpireAtMs",
    "newNodeCount", "pathDigest", "receiptDigest",
}
LOOKUP_PAYLOAD_FIELDS = {
    "family", "operationId", "familyIncarnation", "dataEpoch",
    "canonicalPathDigest", "completePageEvidenceDigest", "readRootGeneration",
    "readRootExpireAtMs", "readRootLocked_ttl", "intent", "anchor",
    "readApplyIndex", "issuedAtMs", "prefillNotAfterMs", "commitNotAfterMs",
    "aliveDepth",
}
# Protobuf JSON uses the original proto field name readRootLockedTtl.
LOOKUP_PAYLOAD_FIELDS.discard("readRootLocked_ttl")
LOOKUP_PAYLOAD_FIELDS.add("readRootLockedTtl")
CONFLICT_RESULTS = {
    "CONFLICT", "EXPIRED", "STALE_LOOKUP_TOKEN", "OPERATION_ID_CONFLICT",
    "EVIDENCE_CONFLICT", "TTL_CONFLICT", "STALE_EPOCH_FENCE",
}


def percentile(sorted_values, numerator, denominator=100):
    if not sorted_values:
        return None
    rank = max(1, math.ceil((numerator / denominator) * len(sorted_values)))
    return sorted_values[min(rank, len(sorted_values)) - 1]


def distribution(values):
    ordered = sorted(int(value) for value in values)
    result = {
        "samples": len(ordered),
        "latencies_ns": ordered,
        "min_ns": ordered[0] if ordered else None,
        "max_ns": ordered[-1] if ordered else None,
    }
    for name, numerator, denominator in (
        ("p50", 50, 100), ("p95", 95, 100), ("p99", 99, 100),
        ("p99.9", 999, 1000),
    ):
        value = percentile(ordered, numerator, denominator)
        result[f"{name}_ns"] = value
        result[f"{name}_ms"] = value / 1_000_000 if value is not None else None
    return result


def counter_distribution(values):
    ordered = sorted(int(value) for value in values)
    result = {"samples": len(ordered), "raw_values": ordered,
              "min": ordered[0] if ordered else None,
              "max": ordered[-1] if ordered else None}
    for name, numerator, denominator in (
        ("p50", 50, 100), ("p95", 95, 100), ("p99", 99, 100),
        ("p99.9", 999, 1000),
    ):
        result[name] = percentile(ordered, numerator, denominator)
    return result


def family_for(root, scope="s4-shadow", domain="cyclestore-perf"):
    return {"scopeId": scope, "cacheDomainId": domain,
            "familyRootHash": b64(root)}


def path_for(root, family_tag, pages=16000, branch=None, start=0):
    entries = []
    for depth in range(start, start + pages):
        if depth == 0:
            page = root
        else:
            suffix = "" if branch is None else f":{branch}"
            page = hashlib.sha256(f"{family_tag}{suffix}:{depth}".encode()).digest()
        evidence = hashlib.sha256(b"physical:" + page).digest()
        entries.append({"pageHash": b64(page), "depth": depth,
                        "physicalEvidenceDigest": b64(evidence)})
    return {"pages": entries}


def branch_path(main_path, root, family_tag, branch):
    pages = copy.deepcopy(main_path["pages"][:-1])
    tip = path_for(root, family_tag, pages=1, branch=branch, start=len(pages))
    pages.extend(tip["pages"])
    return {"pages": pages}


def appended_path(path, root, family_tag, count, tag):
    base_depth = len(path["pages"])
    addition = path_for(root, family_tag, pages=count, branch=tag, start=base_depth)
    return {"pages": path["pages"] + addition["pages"]}


class Monitor:
    def __init__(self, cluster, interval_s):
        self.cluster = cluster
        self.interval_s = interval_s
        self.samples = []
        self.started_ns = None
        self.stopped_ns = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"{cluster.name}-monitor")

    def start(self):
        self.started_ns = time.perf_counter_ns()
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=20)
        self.stopped_ns = time.perf_counter_ns()
        destination = self.cluster.root / "monitor.json"
        destination.write_text(json.dumps({
            "started_unix_ms": int(self.cluster.monitor_wall_started * 1000)
                if hasattr(self.cluster, "monitor_wall_started") else None,
            "samples": self.samples,
        }, sort_keys=True, indent=2))
        return self.summary()

    def _process_sample(self):
        values = []
        for index, process in enumerate(self.cluster.processes):
            if process is None or process.poll() is not None:
                values.append({"replica": index, "alive": False})
                continue
            try:
                stat = Path(f"/proc/{process.pid}/stat").read_text()
                fields = stat.rsplit(") ", 1)[1].split()
                clk = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
                status_text = Path(f"/proc/{process.pid}/status").read_text().splitlines()
                status = {line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                          for line in status_text if ":" in line}
                values.append({
                    "replica": index, "alive": True, "pid": process.pid,
                    "cpu_seconds": (int(fields[11]) + int(fields[12])) / clk,
                    "rss_bytes": int(status["VmRSS"].split()[0]) * 1024,
                    "threads": int(status["Threads"]),
                })
            except (OSError, KeyError, ValueError) as error:
                self.cluster.record_exception("monitor_process", error)
                values.append({"replica": index, "alive": False, "error": str(error)})
        return values

    def _run(self):
        self.cluster.monitor_wall_started = time.time()
        while not self._stop.is_set():
            sample = {
                "monotonic_ns": time.perf_counter_ns(),
                "processes": self._process_sample(),
                "client_visible_queue": self.cluster.inflight_snapshot(),
                "raft_status": {},
            }
            for index in range(3):
                if self.cluster.processes[index] is None or self.cluster.processes[index].poll() is not None:
                    continue
                try:
                    response = self.cluster.admin(index, "status", sample_class="control")
                    committed = integer(response.get("committedIndex"))
                    applied = integer(response.get("knownAppliedIndex"))
                    last = integer(response.get("lastIndex"))
                    sample["raft_status"][str(index)] = response
                    sample.setdefault("server_queue", {})[str(index)] = {
                        "apply_backlog": max(0, committed - applied),
                        "uncommitted_log": max(0, last - committed),
                        "last_minus_applied": max(0, last - applied),
                    }
                except Exception as error:  # Preserve every unhandled monitor observation error.
                    self.cluster.record_exception("monitor_status", error, replica=index)
            self.samples.append(sample)
            self._stop.wait(self.interval_s)

    def summary(self):
        live = [p for sample in self.samples for p in sample["processes"] if p.get("alive")]
        process = {}
        for index in range(3):
            points = [(s["monotonic_ns"], p) for s in self.samples
                      for p in s["processes"] if p["replica"] == index and p.get("alive")]
            if len(points) >= 2:
                elapsed = points[-1][0] - points[0][0]
                cpu = points[-1][1]["cpu_seconds"] - points[0][1]["cpu_seconds"]
                process[str(index)] = {
                    "samples": len(points), "cpu_seconds_delta": cpu,
                    "elapsed_seconds": elapsed / 1e9,
                    "average_cpu_percent_one_core": 100 * cpu / (elapsed / 1e9) if elapsed > 0 else None,
                    "max_rss_bytes": max(p["rss_bytes"] for _, p in points),
                    "max_threads": max(p["threads"] for _, p in points),
                }
        read_queue = [s["client_visible_queue"]["lookup"] for s in self.samples]
        write_queue = [s["client_visible_queue"]["commit"] for s in self.samples]
        apply_backlog = [q["apply_backlog"] for s in self.samples
                         for q in s.get("server_queue", {}).values()]
        return {
            "sample_count": len(self.samples), "samples_per_replica_cpu": process,
            "max_observed_rss_bytes": max((p["rss_bytes"] for p in live), default=0),
            "client_visible_read_queue": counter_distribution(read_queue),
            "client_visible_write_queue": counter_distribution(write_queue),
            "server_apply_backlog_including_read_barriers": counter_distribution(apply_backlog),
            "note": "Read queue is client-visible in-flight Lookup RPCs; server_apply_backlog is braft committedIndex-knownAppliedIndex and includes read barriers, not a private braft read-queue gauge.",
        }


class ResidentClientProcess:
    """One stdin/stdout-driven C++ process owning one persistent brpc Channel."""

    def __init__(self, cluster, key, leader):
        self.cluster = cluster
        self.key = key
        self.leader = leader
        self.sequence = 0
        self._rpc_lock = threading.Lock()
        self._closed = False
        self.command = [cluster.persistent_binary,
                        f"--address={cluster.addrs[leader]}", "--rpc_timeout_ms=30000"]
        if cluster.instrument_payload:
            self.command.append("--instrument_payload=true")
        self.driver_log_path = cluster.root / "logs" / f"resident-{key}-driver.log"
        self.driver_log = self.driver_log_path.open("ab", buffering=0)
        started = time.perf_counter_ns()
        self.process = subprocess.Popen(
            self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.driver_log, text=True, bufsize=1,
            env={**os.environ, "HISTFILE": "/dev/null"})
        self.started_monotonic_ns = started
        try:
            ready = self._read_response(20, "ready")
            if not ready.get("ready"):
                raise AssertionError(f"resident driver did not become ready: {ready}")
            self.ready_monotonic_ns = time.perf_counter_ns()
            self.channel_init_ns = integer(ready.get("channel_init_ns"), -1)
            self.cluster.observe("resident_client_ready", client=key,
                                 pid=self.process.pid, command=self.command,
                                 channel_init_ns=self.channel_init_ns,
                                 log=self.driver_log_path)
        except Exception:
            self.close()
            raise

    def _read_response(self, timeout_s, operation):
        if self.process.stdout is None:
            raise AssertionError("resident stdout is closed")
        readable, _, _ = select.select([self.process.stdout], [], [], timeout_s)
        if not readable:
            raise subprocess.TimeoutExpired(self.command, timeout_s,
                                            output=f"resident {operation} response timeout")
        line = self.process.stdout.readline()
        if not line:
            raise AssertionError(f"resident driver exited during {operation}: "
                                 f"rc={self.process.poll()} log={self.driver_log_path}")
        try:
            return json.loads(line)
        except json.JSONDecodeError as error:
            raise AssertionError(f"invalid resident JSON during {operation}: {line!r}") from error

    def call(self, operation, request_path):
        with self._rpc_lock:
            if self._closed or self.process.poll() is not None or self.process.stdin is None:
                raise AssertionError(f"resident client {self.key} is unavailable")
            first = self.sequence == 0
            started_wall = time.time()
            started = time.perf_counter_ns()
            self.process.stdin.write(operation + "\t" + str(request_path) + "\n")
            self.process.stdin.flush()
            result = self._read_response(45, operation)
            harness_rtt = time.perf_counter_ns() - started
            self.sequence += 1
            result["first_rpc_for_channel"] = first
            result["resident_client_key"] = self.key
            result["resident_pid"] = self.process.pid
            result["harness_round_trip_ns"] = harness_rtt
            record = {
                "time_unix_ms": int(started_wall * 1000), "scenario": self.cluster.root.name,
                "mode": "persistent_client", "resident_command": self.command,
                "resident_pid": self.process.pid, "resident_client_key": self.key,
                "operation": operation, "request_file": str(request_path),
                "returncode": 0 if result.get("ok") else 1,
                "stdout": json.dumps(result, sort_keys=True), "stderr": "",
            }
            with self.cluster._io_lock:
                with self.cluster.command_log.open("a") as output:
                    output.write(json.dumps(record, sort_keys=True) + "\n")
            if not result.get("ok"):
                raise AssertionError(f"resident RPC failed: {result}")
            return result

    def close(self):
        with self._rpc_lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self.process.poll() is None:
                    if self.process.stdin is not None:
                        self.process.stdin.write("quit\t-\n")
                        self.process.stdin.flush()
                        self.process.stdin.close()
                    self.process.wait(timeout=10)
                if self.process.stdout is not None:
                    self.process.stdout.close()
            except Exception as error:
                self.cluster.record_exception("resident_close", error, client=self.key)
                if self.process.poll() is None:
                    self.process.kill()
                    self.process.wait(timeout=5)
            finally:
                self.driver_log.close()

    def summary(self):
        return {"pid": self.process.pid, "command": self.command,
                "driver_log": str(self.driver_log_path),
                "channel_init_ns": self.channel_init_ns,
                "python_start_to_ready_ns": self.ready_monotonic_ns - self.started_monotonic_ns,
                "driver_rpc_records": self.sequence}


class PerfCluster(BusinessCluster):
    def __init__(self, binary, audit_binary, scenario, name,
                 persistent_binary=None, client_mode="cold_cli", instrument_payload=False):
        self._io_lock = threading.Lock()
        super().__init__(binary, scenario)
        self.audit_binary = str(audit_binary)
        self.persistent_binary = str(persistent_binary) if persistent_binary is not None else None
        self.client_mode = client_mode
        self.instrument_payload = instrument_payload
        self._residents = {}
        self.name = name
        self.events = []
        self.pair_events = []
        self.correctness = {"assertions": 0, "replayed_lookups": 0,
                            "replayed_commits": 0, "intentional_conflicts": 0}
        self.exceptions = []
        self.audits = []
        self.control_events = []
        self._inflight_lock = threading.Lock()
        self._inflight = {"lookup": 0, "commit": 0}
        self._event_sequence = 0
        self.monitor = None
        self.current_ms = 0
        self.storage_measurements = {}

    def resident_client(self, leader, lane):
        key = "B2_cold" if lane == "B2_cold" else "main"
        if key not in self._residents:
            if self.client_mode != "persistent" or not self.persistent_binary:
                raise AssertionError("persistent client binary/mode is not configured")
            self._residents[key] = ResidentClientProcess(self, key, leader)
        return self._residents[key]

    def cleanup(self):
        for resident in list(self._residents.values()):
            resident.close()
        super().cleanup()

    def observe(self, event, **values):
        record = {"scenario": self.root.name, "event": event, **values}
        with self._io_lock:
            with (self.root / "observations.jsonl").open("a") as output:
                output.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        try:
            print(f"OBSERVE scenario={self.root.name} event={event} " +
                  " ".join(f"{key}={value}" for key, value in values.items()), flush=True)
        except BrokenPipeError:
            # The durable JSONL observation above is authoritative. A timed-out
            # tsh display pipe must not abort business measurement or cleanup.
            pass

    def start(self, index):
        data = self.root / f"replica-{index}"
        data.mkdir(parents=True, exist_ok=True)
        self.start_counts[index] += 1
        log_path = self.root / "logs" / f"replica-{index}-start-{self.start_counts[index]}.log"
        command = [
            "nice", "-n", "10", self.binary, "--mode=serve", "--business=true",
            f"--port={self.ports[index]}", f"--peer={self.peers[index]}",
            f"--conf={self.conf}", f"--data_path={data}",
            "--group=CycleStoreS4Perf", "--enable_test_clock=true",
            "--initial_test_now_ms=0", "--election_timeout_ms=500",
            "--catchup_timeout_ms=3000", "--prefill_window_ms=60000",
            "--commit_window_ms=120000", "--retry_window_ms=300000",
        ]
        with log_path.open("ab", buffering=0) as log:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=log, env={**os.environ, "HISTFILE": "/dev/null"})
        self.processes[index] = process
        self.observe("s4_process_start", replica=index, pid=process.pid, log=log_path)

    def check(self, condition, name, **details):
        self.correctness["assertions"] += 1
        if not condition:
            raise AssertionError(f"{self.name}:{name}: {details}")

    def record_exception(self, phase, error, **details):
        item = {"phase": phase, "type": type(error).__name__, "message": str(error),
                "traceback": traceback.format_exc(), **details}
        with self._io_lock:
            self.exceptions.append(item)
            with (self.root / "exceptions.jsonl").open("a") as output:
                output.write(json.dumps(item, sort_keys=True) + "\n")

    def inflight_snapshot(self):
        with self._inflight_lock:
            return dict(self._inflight)

    def record_call(self, command, started, completed, **extra):
        record = {"time_unix_ms": int(started * 1000), "scenario": self.root.name,
                  "command": command, "returncode": completed.returncode,
                  "stdout": completed.stdout, "stderr": completed.stderr, **extra}
        with self._io_lock:
            with self.command_log.open("a") as output:
                output.write(json.dumps(record, sort_keys=True) + "\n")
        if completed.returncode != 0:
            raise AssertionError(f"client command failed: {record}")
        try:
            return json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise AssertionError(f"invalid client JSON: {record}") from error

    def admin(self, index, operation, operation_id="", now_ms=0, drop_fence=False,
              family=None, sample_class="control", lane="admin"):
        family = family or family_for(b"root-hash", scope="s3-test", domain="s3-test-domain")
        command = [
            self.binary, "--mode=client", f"--address={self.addrs[index]}",
            f"--operation={operation}", f"--payload={operation_id}",
            f"--now_ms={now_ms}", f"--drop_fence={'true' if drop_fence else 'false'}",
            f"--scope={family['scopeId']}", f"--domain={family['cacheDomainId']}",
            "--timeout_ms=30000", "--rpc_timeout_ms=45000",
        ]
        # The admin protocol accepts family_root_hash as a command-line string.
        # All harness roots are deliberately printable ASCII; business RPC path
        # hashes remain arbitrary 32-byte values and never use this channel.
        root_bytes = base64.b64decode(family["familyRootHash"])
        try:
            root_argument = root_bytes.decode("ascii")
        except UnicodeDecodeError as error:
            raise AssertionError("admin family root must be printable ASCII") from error
        if not root_argument or any(ord(character) < 32 or ord(character) > 126
                                    for character in root_argument):
            raise AssertionError("admin family root must be printable ASCII")
        command.append("--family_root_hash=" + root_argument)
        started_wall = time.time()
        started = time.perf_counter_ns()
        completed = subprocess.run(command, text=True, capture_output=True, timeout=55)
        elapsed = time.perf_counter_ns() - started
        response = self.record_call(command, started_wall, completed,
                                    operation=operation, sample_class=sample_class)
        event = {"scenario": self.name, "lane": lane, "kind": f"admin_{operation}",
                 "sample_class": sample_class, "latency_ns": elapsed,
                 "started_monotonic_ns": started, "response": response}
        with self._io_lock:
            self.control_events.append(event)
        return response

    def set_clocks(self, now_ms, indexes=(0, 1, 2)):
        for index in indexes:
            if self.processes[index] is not None and self.processes[index].poll() is None:
                response = self.admin(index, "clock", now_ms=now_ms)
                self.check(response.get("ok") is True, "set_clock", replica=index,
                           now_ms=now_ms, response=response)
        self.current_ms = now_ms

    def business(self, index, operation, request, name, scenario=None, lane="main",
                 sample_class="measurement", kind=None):
        request_dir = self.root / "requests"
        request_dir.mkdir(exist_ok=True)
        request_path = request_dir / f"{name}.json"
        request_path.write_text(json.dumps(request, sort_keys=True))
        command = [self.binary, f"--mode={operation}", f"--address={self.addrs[index]}",
                   f"--request_file={request_path}", "--rpc_timeout_ms=30000"]
        with self._inflight_lock:
            self._inflight[operation] += 1
            self._event_sequence += 1
            sequence = self._event_sequence
        started_wall = time.time()
        started = time.perf_counter_ns()
        try:
            extra = {}
            if self.client_mode == "persistent":
                driver = self.resident_client(index, lane).call(operation, request_path)
                elapsed = integer(driver["latency_ns"])
                response = driver["response"]
                extra = {
                    "prepare_latency_ns": integer(driver["prepare_latency_ns"], -1),
                    "harness_round_trip_ns": integer(driver["harness_round_trip_ns"]),
                    "resident_client_key": driver["resident_client_key"],
                    "resident_pid": integer(driver["resident_pid"]),
                    "first_rpc_for_channel": driver["first_rpc_for_channel"],
                    "driver_sequence": integer(driver["sequence"]),
                }
                for key in ("request_json_bytes", "request_proto_bytes", "response_proto_bytes",
                            "raft_business_command_bytes", "braft_task_payload_bytes",
                            "protobuf_serialize_ns", "business_frame_encode_ns",
                            "response_json_serialize_ns"):
                    if key in driver:
                        extra[key] = integer(driver[key])
            else:
                completed = subprocess.run(command, text=True, capture_output=True, timeout=40)
                elapsed = time.perf_counter_ns() - started
                response = self.record_call(command, started_wall, completed,
                                            operation=operation, sample_class=sample_class)
            event = {"scenario": scenario or self.name, "lane": lane,
                     "kind": kind or operation, "sample_class": sample_class,
                     "sequence": sequence, "request_name": name,
                     "request_file": str(request_path), "latency_ns": elapsed,
                     "started_monotonic_ns": started,
                     "completed_monotonic_ns": time.perf_counter_ns(),
                     "time_unix_ms": int(started_wall * 1000), "response": response,
                     "client_mode": self.client_mode, **extra}
            with self._io_lock:
                self.events.append(event)
                with (self.root / "events.jsonl").open("a") as output:
                    output.write(json.dumps(event, sort_keys=True) + "\n")
            return event
        finally:
            with self._inflight_lock:
                self._inflight[operation] -= 1

    def pair(self, lookup_event, commit_event, kind, lane, new_nodes, scenario=None,
             sample_class="measurement"):
        event = {"scenario": scenario or self.name, "lane": lane, "kind": kind,
                 "sample_class": sample_class,
                 "latency_ns": lookup_event["latency_ns"] + commit_event["latency_ns"],
                 "lookup_sequence": lookup_event["sequence"],
                 "commit_sequence": commit_event["sequence"],
                 "first_rpc_for_channel": lookup_event.get("first_rpc_for_channel", False),
                 "new_node_count": new_nodes}
        self.pair_events.append(event)
        return event

    def validate_lookup(self, event, intent=None):
        response = event["response"]
        self.check(response.get("result") == "OK", "lookup_result", response=response)
        self.check(response.get("shadowOnly") is True and response.get("noReplication") is False,
                   "lookup_shadow_replication_flags", response=response)
        self.check("token" in response and response["token"].get("canonicalPayload"),
                   "lookup_token_complete", response=response)
        payload = response.get("payload", {})
        self.check(LOOKUP_PAYLOAD_FIELDS <= set(payload), "lookup_payload_fields",
                   missing=sorted(LOOKUP_PAYLOAD_FIELDS - set(payload)))
        if intent is not None:
            self.check(payload.get("intent") == intent, "lookup_intent",
                       expected=intent, actual=payload.get("intent"))
        return response

    def validate_commit(self, event, outcome, new_nodes, generation=1):
        response = event["response"]
        self.check(response.get("transportError") == "RESULT_UNSPECIFIED",
                   "commit_transport", response=response)
        self.check(response.get("shadowOnly") is True and response.get("noReplication") is False,
                   "commit_shadow_replication_flags", response=response)
        receipt = response.get("receipt", {})
        self.check(COMMIT_FIELDS <= set(receipt), "commit_receipt_fields",
                   missing=sorted(COMMIT_FIELDS - set(receipt)))
        self.check(receipt.get("outcome") == outcome, "commit_outcome",
                   expected=outcome, actual=receipt.get("outcome"))
        self.check(receipt.get("logicalCommitApplied") is True, "commit_logical_applied")
        self.check(integer(receipt.get("newNodeCount"), -1) == new_nodes,
                   "commit_new_nodes", expected=new_nodes, actual=receipt.get("newNodeCount"))
        self.check(integer(receipt.get("rootGeneration"), -1) == generation,
                   "commit_generation", expected=generation, actual=receipt.get("rootGeneration"))
        self.check(receipt.get("leaseId") and receipt.get("receiptDigest"),
                   "commit_lease_and_digest_present")
        return receipt

    def cycle(self, leader, family, path, operation_id, name, now_ms, outcome,
              new_nodes, scenario=None, lane="main", kind="cycle", prefill_ms=None,
              lookup_intent=None, ttl="TTL_5M", sample_class="measurement"):
        lookup_request = {"family": family, "operationId": operation_id,
                          "path": path, "requestedTtl": ttl}
        lookup = self.business(leader, "lookup", lookup_request, name + "-lookup",
                               scenario=scenario, lane=lane, kind=kind + "_lookup",
                               sample_class=sample_class)
        self.validate_lookup(lookup, intent=lookup_intent)
        commit_request = {"token": copy.deepcopy(lookup["response"]["token"]),
                          "path": path, "prefillCompletedAtMs": str(now_ms if prefill_ms is None else prefill_ms)}
        commit = self.business(leader, "commit", commit_request, name + "-commit",
                               scenario=scenario, lane=lane, kind=kind + "_commit",
                               sample_class=sample_class)
        receipt = self.validate_commit(commit, outcome, new_nodes)
        self.check(receipt.get("lockedTtl") == ttl, "locked_ttl", expected=ttl, actual=receipt)
        if ttl == "TTL_1H" and new_nodes == 16000:
            self.check(receipt.get("billingEligibleForNewCycle") is True, "cold_1h_billing")
        pair = self.pair(lookup, commit, kind + "_pair_sum", lane, new_nodes, scenario,
                         sample_class=sample_class)
        return lookup, commit, pair

    def replay(self, leader, family, path, lookup_event, commit_event, name):
        operation_id = lookup_event["request_name"]
        lookup_request = {"family": family, "operationId": lookup_event["response"]["payload"]["operationId"],
                          "path": path, "requestedTtl": lookup_event["response"]["payload"]["readRootLockedTtl"]}
        lookup = self.business(leader, "lookup", lookup_request, name + "-lookup-replay",
                               kind="correctness_lookup_replay", sample_class="correctness")
        self.validate_lookup(lookup)
        self.check(lookup["response"] == lookup_event["response"], "lookup_replay_exact",
                   note="original issued time and both deadlines must not change")
        self.correctness["replayed_lookups"] += 1
        request = {"token": copy.deepcopy(lookup_event["response"]["token"]), "path": path,
                   "prefillCompletedAtMs": lookup_event["response"]["payload"]["issuedAtMs"]}
        # Use the original commit's exact prefill input recovered from the request file.
        original_commit_request = json.loads(Path(commit_event["request_file"]).read_text())
        request["prefillCompletedAtMs"] = original_commit_request["prefillCompletedAtMs"]
        replay = self.business(leader, "commit", request, name + "-commit-replay",
                               kind="correctness_commit_replay", sample_class="correctness")
        self.check(replay["response"]["receipt"] == commit_event["response"]["receipt"],
                   "commit_replay_original_receipt")
        self.check(replay["response"].get("receiptReplayed") is True, "commit_replay_flag")
        self.correctness["replayed_commits"] += 1
        return lookup, replay

    def wait_all_debug(self, family, operation_id, timeout=45):
        deadline = time.monotonic() + timeout
        latest = None
        retries = 0
        while time.monotonic() < deadline:
            latest = {}
            try:
                for index in range(3):
                    response = self.admin(index, "debug", operation_id, family=family)
                    self.check(response.get("ok") is True, "debug_admin", response=response)
                    latest[index] = json.loads(response["debugState"])
                canonical = {json.dumps({"token": state["token"], "receipt": state["receipt"],
                                         "meta": state["meta"]}, sort_keys=True)
                             for state in latest.values()}
                if len(canonical) == 1 and all(state.get("invariants") is True and
                                               state["token"].get("found") is True and
                                               state["receipt"].get("found") is True
                                               for state in latest.values()):
                    return latest
            except (AssertionError, subprocess.TimeoutExpired):
                retries += 1
            time.sleep(0.1)
        raise AssertionError(f"debug mismatch after retries={retries}: {latest}")

    def storage(self, label):
        result = {"label": label, "replicas": {}}
        for index in range(3):
            data = self.root / f"replica-{index}"
            rocks_wal = 0
            braft_log = 0
            snapshots = 0
            for path in data.rglob("*"):
                if not path.is_file():
                    continue
                relative = path.relative_to(data)
                size = path.stat().st_size
                if relative.parts[0] == "business_rocksdb" and path.suffix == ".log":
                    rocks_wal += size
                if relative.parts[0] == "log":
                    braft_log += size
                if relative.parts[0] == "snapshot":
                    snapshots += size
            result["replicas"][str(index)] = {
                "rocksdb_business_wal_bytes": rocks_wal,
                "braft_log_bytes": braft_log,
                "snapshot_bytes": snapshots,
            }
        self.storage_measurements[label] = result
        return result

    @staticmethod
    def storage_delta(before, after):
        result = {}
        for index in before["replicas"]:
            result[index] = {key: after["replicas"][index][key] - value
                             for key, value in before["replicas"][index].items()}
        return result

    def start_monitor(self, interval_s):
        self.monitor = Monitor(self, interval_s)
        self.monitor.start()

    def stop_monitor(self):
        return self.monitor.stop() if self.monitor is not None else None

    def audit_stores(self, now_ms, expected_graph=None, expected_leases=None,
                     require_no_pruning=False):
        for index in range(3):
            path = self.root / f"replica-{index}" / "business_rocksdb"
            command = [self.audit_binary, f"--db={path}", f"--now_ms={now_ms}"]
            started = time.time()
            completed = subprocess.run(command, text=True, capture_output=True, timeout=90)
            response = self.record_call(command, started, completed, operation="store_audit")
            (self.root / f"audit-replica-{index}.json").write_text(json.dumps(response, indent=2, sort_keys=True))
            self.audits.append(response)
            self.check(response.get("ok") is True, "store_audit_ok", replica=index)
            self.check(response["node_records"] == response["node_unique_records"],
                       "node_unique_index_count", replica=index)
            if expected_graph is not None:
                self.check(response["graph_highwater"] == expected_graph,
                           "persisted_graph_highwater", expected=expected_graph, actual=response)
            if expected_leases is not None:
                self.check(response["lease_highwater"] == expected_leases,
                           "persisted_lease_highwater", expected=expected_leases, actual=response)
            if require_no_pruning and expected_graph is not None:
                self.check(response["node_records"] == expected_graph,
                           "persisted_physical_graph", expected=expected_graph, actual=response)
                self.check(response["lease_records"] == expected_leases,
                           "persisted_physical_leases", expected=expected_leases, actual=response)
        self.check(len({json.dumps({key: audit[key] for key in (
            "graph_highwater", "lease_highwater", "node_records", "lease_records",
            "operation_records")}, sort_keys=True) for audit in self.audits}) == 1,
            "three_replica_store_counts_equal")
        return self.audits

    def summarize(self, measured_started=None, measured_completed=None, monitor_summary=None,
                  extra=None):
        measurement = [event for event in self.events if event["sample_class"] == "measurement"]
        measured_pairs = [event for event in self.pair_events
                          if event["sample_class"] == "measurement"]
        groups = {}
        for event in measurement + measured_pairs:
            key = f"{event['scenario']}/{event['lane']}/{event['kind']}"
            groups.setdefault(key, []).append(event["latency_ns"])
        response_counts = {}
        conflicts = 0
        degraded = 0
        for event in measurement:
            response = event["response"]
            if "receipt" in response:
                outcome = response["receipt"].get("outcome", "MISSING")
                response_counts[outcome] = response_counts.get(outcome, 0) + 1
                if outcome in CONFLICT_RESULTS:
                    conflicts += 1
                if response.get("transportError") != "RESULT_UNSPECIFIED" or "receipt" not in response:
                    degraded += 1
            else:
                outcome = response.get("result", "MISSING")
                response_counts[outcome] = response_counts.get(outcome, 0) + 1
                if outcome in CONFLICT_RESULTS:
                    conflicts += 1
                if outcome == "UNAVAILABLE" or not response.get("token", {}).get("canonicalPayload"):
                    degraded += 1
        elapsed_ns = None if measured_started is None or measured_completed is None else measured_completed - measured_started
        measurements = {key: distribution(values) for key, values in sorted(groups.items())}
        steady_groups = {}
        prepare_groups = {}
        for event in measurement + measured_pairs:
            key = f"{event['scenario']}/{event['lane']}/{event['kind']}"
            if not event.get("first_rpc_for_channel", False):
                steady_groups.setdefault(key, []).append(event["latency_ns"])
            if event.get("prepare_latency_ns") is not None:
                prepare_groups.setdefault(key, []).append(event["prepare_latency_ns"])
        first_rpc = [{key: event.get(key) for key in (
            "scenario", "lane", "kind", "sample_class", "latency_ns",
            "prepare_latency_ns", "harness_round_trip_ns", "resident_client_key",
            "resident_pid", "driver_sequence", "request_file")}
            for event in self.events if event.get("first_rpc_for_channel", False)]
        per_node = {}
        for event in measured_pairs:
            if event["new_node_count"] > 0:
                key = f"{event['scenario']}/{event['lane']}/{event['kind']}/per_new_node"
                per_node.setdefault(key, []).append(event["latency_ns"] / event["new_node_count"])
        for key, values in per_node.items():
            measurements[key] = distribution(values)
            measurements[key]["unit"] = "ns_per_actual_new_node_pair_sum"
        if self.storage_measurements.get("after_setup") and self.storage_measurements.get("measurement_end"):
            measured_wal = self.storage_delta(self.storage_measurements["after_setup"],
                                              self.storage_measurements["measurement_end"])
        else:
            measured_wal = None
        return {
            "scenario": self.name, "load": {"measured_requests": len(measurement),
                     "measured_pair_count": len(measured_pairs),
                     "wall_elapsed_ns": elapsed_ns,
                     "achieved_request_rate_per_s": len(measurement) / (elapsed_ns / 1e9)
                         if elapsed_ns and elapsed_ns > 0 else None},
            "client_mode": self.client_mode,
            "latency_nearest_rank": measurements,
            "steady_state_latency_nearest_rank": {
                key: distribution(values) for key, values in sorted(steady_groups.items())},
            "request_prepare_latency_nearest_rank": {
                key: distribution(values) for key, values in sorted(prepare_groups.items())},
            "first_rpc_per_channel": first_rpc,
            "resident_clients": {key: resident.summary()
                                 for key, resident in self._residents.items()},
            "response_outcome_counts": response_counts,
            "measured_conflict_count": conflicts, "measured_degraded_count": degraded,
            "correctness": self.correctness, "exceptions": self.exceptions,
            "storage": self.storage_measurements, "measured_storage_delta": measured_wal,
            "controller": monitor_summary, "store_audits": self.audits,
            "extra": extra or {},
            "evidence": {"root": str(self.root), "events": str(self.root / "events.jsonl"),
                         "commands": str(self.root / "commands.jsonl"),
                         "replica_logs": str(self.root / "logs")},
        }


def run_status_baseline(cluster, leader, calls):
    if calls < 1:
        return {"status": "NOT_REQUESTED"}
    cold_path = cluster.root / "status-baseline-cold-cli.jsonl"
    persistent_path = cluster.root / "status-baseline-persistent.jsonl"
    cold_events = []
    persistent_events = []
    for index in range(calls):
        command = [cluster.binary, "--mode=client", f"--address={cluster.addrs[leader]}",
                   "--operation=status", "--rpc_timeout_ms=30000"]
        started_wall = time.time()
        started = time.perf_counter_ns()
        completed = subprocess.run(command, text=True, capture_output=True, timeout=40)
        elapsed = time.perf_counter_ns() - started
        response = cluster.record_call(command, started_wall, completed,
                                       operation="status_baseline_cold_cli")
        event = {"index": index, "client_mode": "cold_cli", "latency_ns": elapsed,
                 "cold_cli_process_wall": True, "response": response}
        cold_events.append(event)
        with cold_path.open("a") as output:
            output.write(json.dumps(event, sort_keys=True) + "\n")
    resident = cluster.resident_client(leader, "main")
    for index in range(calls):
        result = resident.call("status", "-")
        event = {"index": index, "client_mode": "persistent_client",
                 "latency_ns": integer(result["latency_ns"]),
                 "prepare_latency_ns": integer(result["prepare_latency_ns"]),
                 "harness_round_trip_ns": integer(result["harness_round_trip_ns"]),
                 "response": result["response"]}
        persistent_events.append(event)
        with persistent_path.open("a") as output:
            output.write(json.dumps(event, sort_keys=True) + "\n")
    cold_distribution = distribution([event["latency_ns"] for event in cold_events])
    persistent_distribution = distribution([event["latency_ns"] for event in persistent_events])
    return {
        "rpc": "RaftControl/status on the same leader and same business servers",
        "samples_each": calls, "cold_cli_process_wall": cold_distribution,
        "persistent_in_process_rtt": persistent_distribution,
        "cold_first_latency_ns": cold_events[0]["latency_ns"] if cold_events else None,
        "persistent_first_latency_ns": persistent_events[0]["latency_ns"] if persistent_events else None,
        "cold_median_minus_persistent_median_ns":
            cold_distribution["p50_ns"] - persistent_distribution["p50_ns"],
        "evidence": {"cold_cli": str(cold_path), "persistent_client": str(persistent_path)},
    }


def cold_cycle(cluster, leader, family, path, operation_id, name, now_ms, ttl="TTL_5M",
               scenario=None, lane="cold", kind="cold", sample_class="measurement"):
    requested = {"family": family, "operationId": operation_id, "path": path,
                 "requestedTtl": ttl}
    lookup = cluster.business(leader, "lookup", requested, name + "-lookup",
                              scenario=scenario, lane=lane, kind=kind + "_lookup",
                              sample_class=sample_class)
    cluster.validate_lookup(lookup, intent="CREATE_NEXT_ROOT")
    commit_request = {"token": copy.deepcopy(lookup["response"]["token"]), "path": path,
                      "prefillCompletedAtMs": str(now_ms)}
    commit = cluster.business(leader, "commit", commit_request, name + "-commit",
                              scenario=scenario, lane=lane, kind=kind + "_commit",
                              sample_class=sample_class)
    expected = "ROOT_CYCLE_CREATED"
    receipt = cluster.validate_commit(commit, expected, 16000 if len(path["pages"]) == 16000 else len(path["pages"]))
    cluster.check(receipt["lockedTtl"] == ttl, "cold_locked_ttl", expected=ttl, actual=receipt)
    pair = cluster.pair(lookup, commit, kind + "_pair_sum", lane,
                        integer(receipt["newNodeCount"]), scenario,
                        sample_class=sample_class)
    return lookup, commit, pair


def abort_cluster(cluster, phase, error):
    cluster.record_exception(phase, error)
    if cluster.monitor is not None:
        try:
            cluster.stop_monitor()
        except Exception as monitor_error:
            cluster.record_exception("abort_monitor", monitor_error)
    try:
        cluster.cleanup()
    except Exception as cleanup_error:
        cluster.record_exception("abort_cleanup", cleanup_error)


def run_b1(binary, audit_binary, root, persistent_binary=None, client_mode="cold_cli"):
    cluster = PerfCluster(binary, audit_binary, root / "B1-hot-16k", "B1",
                          persistent_binary, client_mode)
    measured_started = measured_completed = monitor_summary = None
    try:
        leader, _ = cluster.start_all()
        cluster.storage("scenario_start")
        cluster.set_clocks(1000)
        root_hash = b"b1-root-00000000000000000000000000"
        family = family_for(root_hash)
        main_path = path_for(root_hash, "b1-main")
        cold_cycle(cluster, leader, family, main_path, "b1-cold-main", "b1-setup-cold-main",
                   1000, scenario="B1_SETUP", sample_class="setup")
        branches = {}
        for branch_number in range(4):
            path = branch_path(main_path, root_hash, f"b1-branch-{branch_number}", f"tip-{branch_number}")
            branches[branch_number] = path
            # The 15999-node prefix exists; exactly one explicitly marked new tip is allowed.
            cluster.cycle(leader, family, path, f"b1-cold-branch-{branch_number}",
                          f"b1-setup-cold-branch-{branch_number}", 1000,
                          "PATH_COVERAGE_CREATED", 1, scenario="B1_SETUP",
                          kind="setup_branch", lookup_intent="RENEW_OR_EXTEND",
                          sample_class="setup")
        cluster.storage("after_setup")
        schedule = ["late", "late", "local", "late", "late", "local",
                    "late", "late", "local", "late", "late", "late"]
        schedule += (["main"] * 8 + ["sibling"]) * 12
        cluster.check(len(schedule) == 120, "b1_config_event_count", actual=len(schedule))
        cluster.check(schedule.count("late") == 9 and schedule.count("local") == 3 and
                      schedule.count("main") == 96 and schedule.count("sibling") == 12,
                      "b1_config_event_ratio")
        measured_started = time.perf_counter_ns()
        cluster.start_monitor(0.5)
        next_late_lookup = 299000
        late_number = 0
        local_number = 0
        main_number = 0
        sibling_number = 0
        retained = None
        for index, event_kind in enumerate(schedule):
            if event_kind == "late":
                lookup_now = next_late_lookup
                cluster.set_clocks(lookup_now)
                operation_id = f"b1-late-{late_number}"
                request = {"family": family, "operationId": operation_id, "path": main_path,
                           "requestedTtl": "TTL_5M"}
                lookup = cluster.business(leader, "lookup", request, operation_id + "-lookup",
                                          lane="late_299_320", kind="late_lookup")
                cluster.validate_lookup(lookup, intent="RENEW_OR_EXTEND")
                commit_now = lookup_now + 21000
                cluster.set_clocks(commit_now)
                commit_request = {"token": copy.deepcopy(lookup["response"]["token"]),
                                  "path": main_path, "prefillCompletedAtMs": str(commit_now)}
                commit = cluster.business(leader, "commit", commit_request, operation_id + "-commit",
                                          lane="late_299_320", kind="late_commit")
                cluster.validate_commit(commit, "RENEWED", 0)
                cluster.pair(lookup, commit, "late_pair_sum", "late_299_320", 0)
                if retained is None:
                    retained = (lookup, commit)
                late_number += 1
                next_late_lookup = commit_now + 20000
            elif event_kind == "local":
                now = cluster.current_ms
                path = branches[local_number]
                operation_id = f"b1-local-expired-{local_number}"
                lookup, commit, _ = cluster.cycle(
                    leader, family, path, operation_id, operation_id, now,
                    "PATH_COVERAGE_CREATED", 0, lane="local_branch_expired",
                    kind="local_expiry", lookup_intent="RENEW_OR_EXTEND")
                cluster.check(integer(lookup["response"]["payload"]["aliveDepth"], -1) == 15998,
                              "local_branch_prefix_expired", payload=lookup["response"]["payload"])
                local_number += 1
            elif event_kind == "sibling":
                now = max(700000, cluster.current_ms)
                cluster.set_clocks(now)
                operation_id = f"b1-sibling-hot-{sibling_number}"
                lookup, commit, _ = cluster.cycle(
                    leader, family, branches[3], operation_id, operation_id, now,
                    "PATH_COVERAGE_CREATED" if sibling_number == 0 else "RENEWED", 0,
                    lane="same_generation_sibling", kind="sibling_hot",
                    lookup_intent="RENEW_OR_EXTEND")
                if sibling_number == 0:
                    cluster.check(integer(lookup["response"]["payload"]["aliveDepth"], -1) == 15998,
                                  "first_hot_sibling_was_locally_expired")
                sibling_number += 1
            else:
                now = max(700000, cluster.current_ms)
                cluster.set_clocks(now)
                operation_id = f"b1-main-hot-{main_number}"
                cluster.cycle(leader, family, main_path, operation_id, operation_id, now,
                              "RENEWED", 0, lane="same_family_hot", kind="main_hot",
                              lookup_intent="RENEW_OR_EXTEND")
                main_number += 1
        measured_completed = time.perf_counter_ns()
        monitor_summary = cluster.stop_monitor()
        cluster.storage("measurement_end")
        # Correctness samples are deliberately excluded from all latency distributions.
        cluster.replay(leader, family, main_path, retained[0], retained[1], "b1-correctness-replay")
        wrong_path = copy.deepcopy(main_path)
        wrong_path["pages"][-1]["pageHash"] = b64(hashlib.sha256(b"b1-wrong-tip").digest())
        original_request = json.loads(Path(retained[1]["request_file"]).read_text())
        wrong_request = {"token": copy.deepcopy(original_request["token"]), "path": wrong_path,
                         "prefillCompletedAtMs": original_request["prefillCompletedAtMs"]}
        wrong = cluster.business(leader, "commit", wrong_request, "b1-intentional-conflict",
                                 sample_class="correctness", kind="correctness_conflict")
        cluster.check(wrong["response"]["receipt"]["outcome"] == "OPERATION_ID_CONFLICT",
                      "intentional_full_input_conflict")
        cluster.check(wrong["response"]["receipt"]["logicalCommitApplied"] is False,
                      "intentional_conflict_no_positive_effect")
        cluster.correctness["intentional_conflicts"] += 1
        cluster.wait_all_debug(family, "b1-main-hot-95")
        cluster.check(sum(integer(e["response"].get("receipt", {}).get("newNodeCount"))
                          for e in cluster.events if e["sample_class"] == "measurement" and
                          e["scenario"] == "B1" and e["kind"].endswith("commit")) == 0,
                      "b1_measured_zero_new_nodes")
        return cluster, leader, family, 16000 + 4, 1 + 4 + 120, measured_started, measured_completed, monitor_summary, {
            "events": {"same_family_hot": 96, "same_generation_sibling_hot": 12,
                       "locally_expired_sibling": 3, "late_lookup_commit": 9,
                       "first_late_lookup_ms": 299000, "first_late_prefill_and_accept_ms": 320000,
                       "inter_event_late_delay_ms": 21000},
            "full_path_pages": 16000, "explicit_setup_branch_nodes": 4,
            "measurement_definition": "one lookup plus one prefill commit per measured event; no hot-cycle new nodes allowed",
        }
    except Exception as error:
        abort_cluster(cluster, "B1_scenario", error)
        raise


def run_b2(binary, audit_binary, root, cold_families,
           persistent_binary=None, client_mode="cold_cli"):
    cluster = PerfCluster(binary, audit_binary, root / "B2-cold-16k-tail", "B2",
                          persistent_binary, client_mode)
    measured_started = measured_completed = monitor_summary = None
    final_family = None
    final_operation = None
    try:
        leader, _ = cluster.start_all()
        cluster.storage("scenario_start")
        cluster.set_clocks(1000000)
        cluster.storage("after_setup")
        measured_started = time.perf_counter_ns()
        cluster.start_monitor(0.5)
        retained = None
        for cold_index in range(cold_families):
            root_hash = f"b2-root-{cold_index:04d}-000000000000000000".encode()[:32]
            family = family_for(root_hash, scope=f"s4-b2-{cold_index}")
            path = path_for(root_hash, f"b2-family-{cold_index}")
            cold_cycle(cluster, leader, family, path, f"b2-cold-{cold_index}",
                       f"b2-cold-{cold_index}", cluster.current_ms, ttl="TTL_1H", kind="cold_16k")
            tail1 = appended_path(path, root_hash, f"b2-family-{cold_index}", 1,
                                  f"b2-family-{cold_index}-tail1")
            lookup1, commit1, _ = cluster.cycle(
                leader, family, tail1, f"b2-tail1-{cold_index}", f"b2-tail1-{cold_index}",
                cluster.current_ms, "PATH_COVERAGE_CREATED", 1, lane="tail_delta_1",
                kind="tail_delta_1", lookup_intent="RENEW_OR_EXTEND", ttl="TTL_1H")
            tail4 = appended_path(tail1, root_hash, f"b2-family-{cold_index}", 4,
                                  f"b2-family-{cold_index}-tail4")
            cluster.cycle(leader, family, tail4, f"b2-tail4-{cold_index}", f"b2-tail4-{cold_index}",
                          cluster.current_ms, "PATH_COVERAGE_CREATED", 4, lane="tail_delta_4",
                          kind="tail_delta_4", lookup_intent="RENEW_OR_EXTEND", ttl="TTL_1H")
            if retained is None:
                retained = (family, tail1, lookup1, commit1)
            final_family, final_operation = family, f"b2-tail4-{cold_index}"
        measured_completed = time.perf_counter_ns()
        monitor_summary = cluster.stop_monitor()
        cluster.storage("measurement_end")
        cluster.replay(leader, retained[0], retained[1], retained[2], retained[3], "b2-correctness-replay")
        cluster.wait_all_debug(final_family, final_operation)
        expected_graph = cold_families * (16000 + 1 + 4)
        expected_leases = cold_families * 3
        return cluster, leader, final_family, expected_graph, expected_leases, measured_started, measured_completed, monitor_summary, {
            "cold_16k_families": cold_families, "tail_delta_1_requests": cold_families,
            "tail_delta_4_requests": cold_families, "full_path_pages": 16000,
            "request_ttl": "TTL_1H",
            "measurement_definition": "cold and tail request and per-new-node distributions are independent of B1 hot renewal",
            "per_node_latency": "lookup_latency_ns+commit_latency_ns divided by that commit's actual newNodeCount; not wall wall-clock including clock control",
        }
    except Exception as error:
        abort_cluster(cluster, "B2_scenario", error)
        raise


def run_b3(binary, audit_binary, root, hot_operations, cold_families, monitor_interval,
           persistent_binary=None, client_mode="cold_cli", baseline_calls=0):
    cluster = PerfCluster(binary, audit_binary, root / "B3-background-concurrency", "B3",
                          persistent_binary, client_mode)
    measured_started = measured_completed = monitor_summary = None
    main_family = None
    try:
        leader, _ = cluster.start_all()
        cluster.storage("scenario_start")
        cluster.set_clocks(1000000)
        main_root = b"b3-main-root-00000000000000000000"[:32]
        main_family = family_for(main_root, scope="s4-b3-main")
        main_path = path_for(main_root, "b3-main")
        cold_cycle(cluster, leader, main_family, main_path, "b3-setup-main",
                   "b3-setup-main", 1000000, ttl="TTL_1H", scenario="B3_SETUP",
                   sample_class="setup")
        gc_root = b"b3-gc-root-000000000000000000000"[:32]
        gc_family = family_for(gc_root, scope="s4-b3-gc")
        gc_path = path_for(gc_root, "b3-gc", pages=2)
        _, gc_commit, _ = cold_cycle(cluster, leader, gc_family, gc_path, "b3-setup-gc",
                                     "b3-setup-gc", 1000000, ttl="TTL_5M", scenario="B3_SETUP",
                                     sample_class="setup")
        gc_due_ms = integer(gc_commit["response"]["receipt"]["leaseExpireAtMs"]) + 300000
        cluster.set_clocks(2000000)
        cluster.check(cluster.current_ms - gc_due_ms == 400000, "b3_gc_lag_configuration")
        cluster.storage("after_setup")
        measured_started = time.perf_counter_ns()
        cluster.start_monitor(monitor_interval)
        gc_observations = []
        snapshot_observations = []

        def hot_worker():
            retained = None
            for index in range(hot_operations):
                operation_id = f"b3-hot-{index}"
                lookup, commit, _ = cluster.cycle(
                    leader, main_family, main_path, operation_id, operation_id,
                    2000000, "RENEWED", 0, lane="B1_hot", kind="concurrent_hot",
                    lookup_intent="RENEW_OR_EXTEND", ttl="TTL_1H")
                # Existing operation takes the real replicated READ_BARRIER path.
                duplicate_lookup_request = {"family": main_family, "operationId": operation_id,
                                            "path": main_path, "requestedTtl": "TTL_1H"}
                duplicate = cluster.business(leader, "lookup", duplicate_lookup_request,
                                             operation_id + "-read-barrier", lane="B1_hot",
                                             kind="read_barrier_lookup")
                cluster.validate_lookup(duplicate)
                cluster.check(duplicate["response"] == lookup["response"],
                              "b3_read_barrier_original_token_deadlines")
                replay_request = json.loads(Path(commit["request_file"]).read_text())
                replay = cluster.business(leader, "commit", replay_request,
                                          operation_id + "-idempotent-commit", lane="B1_hot",
                                          kind="idempotent_replay_commit", sample_class="correctness")
                cluster.check(replay["response"]["receipt"] == commit["response"]["receipt"] and
                              replay["response"]["receiptReplayed"] is True,
                              "b3_idempotent_commit_original_receipt")
                cluster.correctness["replayed_commits"] += 1
                if retained is None:
                    retained = (lookup, commit)
            return retained

        def cold_worker():
            for cold_index in range(cold_families):
                root_hash = f"b3-cold-{cold_index:04d}-0000000000000000".encode()[:32]
                family = family_for(root_hash, scope=f"s4-b3-cold-{cold_index}")
                path = path_for(root_hash, f"b3-cold-family-{cold_index}")
                cold_cycle(cluster, leader, family, path, f"b3-cold-{cold_index}",
                           f"b3-cold-{cold_index}", 2000000, ttl="TTL_1H", lane="B2_cold",
                           kind="concurrent_cold_16k")
                tail1 = appended_path(path, root_hash, f"b3-cold-family-{cold_index}", 1, "b3-tail1")
                cluster.cycle(leader, family, tail1, f"b3-tail1-{cold_index}",
                              f"b3-tail1-{cold_index}", 2000000, "PATH_COVERAGE_CREATED", 1,
                              lane="B2_cold", kind="concurrent_tail_delta_1",
                              lookup_intent="RENEW_OR_EXTEND", ttl="TTL_1H")
                tail4 = appended_path(tail1, root_hash, f"b3-cold-family-{cold_index}", 4, "b3-tail4")
                cluster.cycle(leader, family, tail4, f"b3-tail4-{cold_index}",
                              f"b3-tail4-{cold_index}", 2000000, "PATH_COVERAGE_CREATED", 4,
                              lane="B2_cold", kind="concurrent_tail_delta_4",
                              lookup_intent="RENEW_OR_EXTEND", ttl="TTL_1H")

        def snapshot_worker():
            for index in range(2):
                started = time.perf_counter_ns()
                response = cluster.admin(leader, "snapshot", "b3-hot-0", lane="checkpoint")
                snapshot_observations.append({"index": index, "latency_ns": time.perf_counter_ns() - started,
                                              "response": response})
                cluster.check(response.get("ok") is True, "b3_checkpoint", response=response)

        def gc_worker():
            started = time.perf_counter_ns()
            response = cluster.admin(leader, "gc", "b3-setup-gc", now_ms=2000000,
                                     family=gc_family, lane="gc")
            gc_observations.append({
                "configured_oldest_lease_gc_at_ms": gc_due_ms,
                "gc_now_ms": 2000000, "gc_lag_before_ms": 2000000 - gc_due_ms,
                "latency_ns": time.perf_counter_ns() - started, "response": response,
            })
            cluster.check(response.get("ok") is True and "GC:" in response.get("responsePayload", ""),
                          "b3_gc_collected", response=response)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(hot_worker), executor.submit(cold_worker),
                       executor.submit(snapshot_worker), executor.submit(gc_worker)]
            for future in futures:
                future.result()
        measured_completed = time.perf_counter_ns()
        monitor_summary = cluster.stop_monitor()
        cluster.storage("measurement_end")
        cluster.wait_all_debug(main_family, f"b3-hot-{hot_operations - 1}")
        status_baseline = run_status_baseline(cluster, leader, baseline_calls)
        expected_graph = 16000 + 2 + cold_families * 16005
        expected_leases = hot_operations + 2 + cold_families * 3
        return cluster, leader, main_family, expected_graph, expected_leases, measured_started, measured_completed, monitor_summary, {
            "hot_operations": hot_operations,
            "read_barrier_lookups": hot_operations,
            "idempotent_replay_commits_excluded_from_latency": hot_operations,
            "cold_16k_families": cold_families, "tail_delta_1_requests": cold_families,
            "tail_delta_4_requests": cold_families, "checkpoints": 2, "gc_runs": 1,
            "replication_fsync": "Enabled by Store sync_writes and braft three-replica apply; every measured business commit completes Node::apply",
            "gc_observations": gc_observations, "checkpoint_observations": snapshot_observations,
            "read_queue_definition": "client-visible in-flight Lookup plus server committedIndex-knownAppliedIndex combined apply backlog",
            "status_rpc_baseline": status_baseline,
        }
    except Exception as error:
        abort_cluster(cluster, "B3_scenario", error)
        raise


def finish(label, outcome, args):
    (cluster, leader, family, expected_graph, expected_leases, measured_started,
     measured_completed, monitor_summary, extra) = outcome
    cleanup_error = None
    try:
        cluster.cleanup()
    except Exception as error:
        cleanup_error = error
        cluster.record_exception("cleanup", error)
    try:
        cluster.audit_stores(cluster.current_ms, expected_graph=expected_graph,
                             expected_leases=expected_leases,
                             require_no_pruning=(label in ("B1", "B2")))
    except Exception as error:
        cluster.record_exception("store_audit_or_assertion", error)
        raise
    finally:
        if cleanup_error is not None:
            raise cleanup_error
    summary = cluster.summarize(measured_started, measured_completed, monitor_summary, extra)
    summary["status"] = ("MEASURED_WITH_CORRECTNESS_ASSERTIONS_PASS" if not cluster.exceptions
                         else "MEASURED_WITH_EXCEPTIONS")
    (args.root / f"summary-{label}.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--audit-binary", required=True, type=Path)
    parser.add_argument("--persistent-binary", type=Path)
    parser.add_argument("--client-mode", choices=("cold_cli", "persistent"), default="persistent")
    parser.add_argument("--status-baseline-calls", type=int, default=32)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--b1-events", type=int, default=120,
                        help="Fixed B1 recipe is 120; other values are rejected, not silently substituted")
    parser.add_argument("--b2-cold-families", type=int, default=8)
    parser.add_argument("--b3-hot-operations", type=int, default=64)
    parser.add_argument("--b3-cold-families", type=int, default=2)
    parser.add_argument("--monitor-interval-s", type=float, default=0.5)
    args = parser.parse_args()
    args.root = args.root.resolve()
    if args.root.exists():
        print(f"FAIL: evidence root already exists: {args.root}")
        return 2
    if (args.b1_events != 120 or args.b2_cold_families < 1 or args.b3_hot_operations < 1 or
            args.b3_cold_families < 1 or args.status_baseline_calls < 0 or
            (args.client_mode == "persistent" and args.persistent_binary is None)):
        print("FAIL: invalid workload/client configuration")
        return 2
    args.root.mkdir(parents=True)
    manifest = {
        "suite": f"CycleStore S4 shadow-only {args.client_mode} measurement batch",
        "performance_gate_verdict": None,
        "gate_note": "§10 未给阈值，以上为测量，不称性能门通过",
        "binary": str(args.binary.resolve()), "audit_binary": str(args.audit_binary.resolve()),
        "persistent_binary": str(args.persistent_binary.resolve()) if args.persistent_binary else None,
        "configuration": vars(args) | {"binary": str(args.binary), "audit_binary": str(args.audit_binary),
                                        "persistent_binary": str(args.persistent_binary),
                                        "root": str(args.root)},
        "percentile_method": "nearest rank on raw per-RPC end-to-end client latencies; p99.9 is sparse-tail descriptive only at small N",
        "business_rpc": ("generated CycleStore Lookup/Commit on one persistent brpc Channel per producer lane"
                          if args.client_mode == "persistent" else
                          "generated CycleStore Lookup/Commit via a new dfkv_cycle_controller process per RPC"),
        "cold_cli_evidence_do_not_mix": "../evidence-perf-attempt02",
        "admin_not_measured_as_business": True,
    }
    (args.root / "run-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str))
    scenarios = [
        ("B1", lambda: run_b1(args.binary, args.audit_binary, args.root,
                              args.persistent_binary, args.client_mode)),
        ("B2", lambda: run_b2(args.binary, args.audit_binary, args.root, args.b2_cold_families,
                              args.persistent_binary, args.client_mode)),
        ("B3", lambda: run_b3(args.binary, args.audit_binary, args.root,
                              args.b3_hot_operations, args.b3_cold_families, args.monitor_interval_s,
                              args.persistent_binary, args.client_mode, args.status_baseline_calls)),
    ]
    results = {}
    failed = 0
    for label, runner in scenarios:
        started = time.time()
        try:
            outcome = runner()
            result = finish(label, outcome, args)
            results[label] = {"status": result["status"], "summary": str(args.root / f"summary-{label}.json"),
                              "measured_requests": result["load"]["measured_requests"],
                              "exceptions": len(result["exceptions"])}
            if result["exceptions"]:
                failed += 1
            print(f"MEASURED scenario={label} requests={result['load']['measured_requests']} "
                  f"exceptions={len(result['exceptions'])} summary={args.root / f'summary-{label}.json'}", flush=True)
        except Exception as error:
            failed += 1
            failure = {"status": "FAILED", "type": type(error).__name__, "message": str(error),
                       "traceback": traceback.format_exc()}
            results[label] = failure
            (args.root / f"failure-{label}.json").write_text(json.dumps(failure, indent=2, sort_keys=True))
            print(f"FAIL scenario={label} error={error}", flush=True)
        results[label]["wall_seconds"] = time.time() - started
    overall = {"manifest": str(args.root / "run-manifest.json"), "scenarios": results,
               "failed_scenarios": failed, "B4": {"status": "NOT_RUN_OPTIONAL",
                       "reason": "B1-B3 first-batch delivery prioritized; no RTO claim"},
               "performance_gate_verdict": None,
               "gate_note": "§10 未给阈值，以上为测量，不称性能门通过"}
    (args.root / "summary.json").write_text(json.dumps(overall, indent=2, sort_keys=True))
    print(json.dumps(overall, sort_keys=True), flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
