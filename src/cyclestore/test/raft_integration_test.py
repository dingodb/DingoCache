#!/usr/bin/env python3
"""Real three-process S3 scaffold integration harness; no mocks or fault shims."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback


def integer(value, default=0):
    if value in (None, ""):
        return default
    return int(value)


def free_ports():
    sockets = []
    ports = []
    try:
        for _ in range(3):
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
            ports.append(sock.getsockname()[1])
        return ports
    finally:
        for sock in sockets:
            sock.close()


def fields(summary):
    result = {}
    for item in summary.split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            result[key] = value
    return result


class Cluster:
    def __init__(self, binary, scenario):
        self.binary = str(binary)
        self.root = scenario
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "logs").mkdir()
        self.ports = free_ports()
        self.addrs = [f"127.0.0.1:{port}" for port in self.ports]
        self.peers = [f"{addr}:0" for addr in self.addrs]
        self.conf = ",".join(self.peers)
        self.processes = [None, None, None]
        self.start_counts = [0, 0, 0]
        self.command_log = self.root / "commands.jsonl"
        source_root = Path(__file__).resolve().parents[3]
        source_head = subprocess.check_output(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True).strip()
        digest = hashlib.sha256()
        with open(self.binary, "rb") as controller:
            for chunk in iter(lambda: controller.read(1024 * 1024), b""):
                digest.update(chunk)
        self.observe("evidence_identity", source_head=source_head,
                     controller_binary_sha256=digest.hexdigest(), evidence_root=self.root,
                     configuration="three_process_three_replica_loopback_election_500ms")
        self.observe("cluster_start", ports=self.ports, conf=self.conf)

    def observe(self, event, **values):
        print(f"OBSERVE scenario={self.root.name} event={event} " +
              " ".join(f"{key}={value}" for key, value in values.items()),
              flush=True)

    def start(self, index):
        data = self.root / f"replica-{index}"
        data.mkdir(parents=True, exist_ok=True)
        self.start_counts[index] += 1
        log_path = (self.root / "logs" /
                    f"replica-{index}-start-{self.start_counts[index]}.log")
        log = log_path.open("ab", buffering=0)
        command = [
            "nice", "-n", "10", self.binary,
            "--mode=serve", f"--port={self.ports[index]}",
            f"--peer={self.peers[index]}", f"--conf={self.conf}",
            f"--data_path={data}", "--group=CycleStoreS3",
            "--election_timeout_ms=500", "--catchup_timeout_ms=3000",
        ]
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            env={**os.environ, "HISTFILE": "/dev/null"})
        self.processes[index] = process
        self.observe("process_start", replica=index, pid=process.pid,
                     log=log_path)

    def start_all(self):
        for index in range(3):
            self.start(index)
        return self.wait_leader()

    def rpc(self, index, operation, payload="", expected_term=0):
        command = [
            self.binary, "--mode=client", f"--address={self.addrs[index]}",
            f"--operation={operation}", f"--payload={payload}",
            f"--expected_term={expected_term}", "--timeout_ms=8000",
            "--rpc_timeout_ms=12000",
        ]
        started = time.time()
        completed = subprocess.run(command, text=True, capture_output=True,
                                   timeout=18)
        record = {
            "time_unix_ms": int(started * 1000),
            "scenario": self.root.name,
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
        with self.command_log.open("a") as output:
            output.write(json.dumps(record, sort_keys=True) + "\n")
        if completed.returncode != 0:
            raise AssertionError(f"client command failed: {record}")
        try:
            response = json.loads(completed.stdout)
        except json.JSONDecodeError as error:
            raise AssertionError(f"invalid client JSON: {record}") from error
        self.observe("rpc", replica=index, operation=operation,
                     response=completed.stdout.strip())
        return response

    def status(self, index):
        return self.rpc(index, "status")

    def wait_leader(self, exclude=(), timeout=25):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            live = [index for index in range(3)
                    if index not in exclude and self.processes[index] is not None
                    and self.processes[index].poll() is None]
            leaders = []
            for index in live:
                try:
                    status = self.status(index)
                except (AssertionError, subprocess.TimeoutExpired) as error:
                    last = str(error)
                    continue
                if status.get("nodeState") == "LEADER":
                    leaders.append((index, status))
            if len(leaders) == 1:
                index, status = leaders[0]
                if status.get("leader"):
                    self.observe("leader_elected", replica=index,
                                 term=status.get("term"),
                                 leader=status.get("leader"))
                    return index, status
            time.sleep(0.1)
        raise AssertionError(f"no unique live leader; last={last}")

    def propose(self, index, payload):
        status = self.status(index)
        if status.get("nodeState") != "LEADER":
            raise AssertionError(f"peer {index} is not leader: {status}")
        response = self.rpc(index, "propose", payload,
                            integer(status["term"]))
        if not response.get("ok"):
            raise AssertionError(f"proposal {payload} rejected: {response}")
        return response

    def debug(self, index):
        response = self.rpc(index, "debug")
        if not response.get("ok"):
            raise AssertionError(response)
        return response

    def wait_history(self, expected, records, indexes=(0, 1, 2), timeout=25):
        deadline = time.monotonic() + timeout
        latest = None
        while time.monotonic() < deadline:
            latest = {}
            try:
                for index in indexes:
                    response = self.debug(index)
                    latest[index] = response
                parsed = {index: fields(response["debugState"])
                          for index, response in latest.items()}
                if (all(state.get("history") == expected and
                        integer(state.get("records")) == records
                        for state in parsed.values())):
                    self.observe("history_match", expected=expected,
                                 records=records, replicas=list(indexes))
                    return latest
            except (AssertionError, subprocess.TimeoutExpired):
                pass
            time.sleep(0.1)
        raise AssertionError(f"history mismatch expected={expected} "
                             f"records={records}: {latest}")

    def kill(self, index):
        process = self.processes[index]
        self.observe("process_kill", replica=index, pid=process.pid,
                     signal="SIGKILL")
        process.kill()
        process.wait(timeout=10)

    def pause(self, index):
        process = self.processes[index]
        self.observe("process_pause", replica=index, pid=process.pid,
                     signal="SIGSTOP")
        os.kill(process.pid, signal.SIGSTOP)

    def resume(self, index):
        process = self.processes[index]
        if process.poll() is None:
            self.observe("process_resume", replica=index, pid=process.pid,
                         signal="SIGCONT")
            os.kill(process.pid, signal.SIGCONT)

    def cleanup(self):
        for index, process in enumerate(self.processes):
            if process is None or process.poll() is not None:
                continue
            try:
                self.resume(index)
                process.terminate()
                process.wait(timeout=8)
                self.observe("process_stopped", replica=index,
                             returncode=process.returncode)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
                self.observe("process_killed_during_cleanup", replica=index)


def scenario_failover(binary, root):
    cluster = Cluster(binary, root / "01-three-replica-failover")
    try:
        old, old_status = cluster.start_all()
        cluster.propose(old, "before-failover")
        old_term = integer(old_status["term"])
        cluster.kill(old)
        new, new_status = cluster.wait_leader(exclude=(old,))
        assert integer(new_status["term"]) > old_term
        cluster.propose(new, "after-failover")
        cluster.start(old)
        final = cluster.wait_history("before-failover,after-failover", 2)
        assert all(integer(status["knownAppliedIndex"]) >= 2
                   for status in final.values())
        cluster.observe("PASS", case="three_replica_failover",
                        old_leader=cluster.peers[old],
                        new_leader=cluster.peers[new], replicas=3, records=2)
    finally:
        cluster.cleanup()


def scenario_read_barrier(binary, root):
    cluster = Cluster(binary, root / "02-read-barrier")
    old = None
    paused = False
    try:
        old, old_status = cluster.start_all()
        cluster.propose(old, "barrier-value")
        first = cluster.rpc(old, "read", "repeat-lookup")
        second = cluster.rpc(old, "read", "repeat-lookup")
        assert first["ok"] and second["ok"]
        assert "history=barrier-value" in second["responsePayload"]
        assert integer(second["applyIndex"]) > integer(first["applyIndex"])
        cluster.pause(old)
        paused = True
        new, _ = cluster.wait_leader(exclude=(old,))
        cluster.resume(old)
        paused = False
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            status = cluster.status(old)
            if status.get("nodeState") != "LEADER":
                break
            time.sleep(0.1)
        else:
            raise AssertionError("old leader did not relinquish leadership")
        stale = cluster.rpc(old, "read", "repeat-lookup",
                            integer(old_status["term"]))
        assert not stale["ok"]
        assert stale["outcome"] == "UNAVAILABLE"
        assert stale["responsePayload"] == ""
        final = cluster.wait_history("barrier-value", 1)
        old_state = fields(final[old]["debugState"])
        assert integer(old_state["barriers"]) == 2
        cluster.observe("PASS", case="read_barrier_and_old_leader_unavailable",
                        successful_barriers=2, stale_barrier="UNAVAILABLE",
                        new_leader=cluster.peers[new], records=1)
    finally:
        if paused:
            cluster.resume(old)
        cluster.cleanup()


def scenario_expected_term(binary, root):
    cluster = Cluster(binary, root / "03-expected-term")
    paused = False
    old = None
    try:
        old, old_status = cluster.start_all()
        cluster.propose(old, "committed-before-switch")
        old_term = integer(old_status["term"])
        cluster.pause(old)
        paused = True
        new, new_status = cluster.wait_leader(exclude=(old,))
        late = cluster.rpc(new, "propose", "STALE_OLD_TERM", old_term)
        assert not late["ok"]
        assert late["outcome"] == "UNAVAILABLE"
        assert integer(late["errorCode"]) == 1
        assert "expected_term" in late["errorText"]
        assert "STALE_OLD_TERM" not in late["responsePayload"]
        live = tuple(index for index in range(3) if index != old)
        cluster.wait_history("committed-before-switch", 1, indexes=live)
        cluster.propose(new, "committed-after-switch")
        cluster.resume(old)
        paused = False
        final = cluster.wait_history(
            "committed-before-switch,committed-after-switch", 2)
        for response in final.values():
            assert "STALE_OLD_TERM" not in response["debugState"]
        cluster.observe("PASS", case="expected_term_rejects_late_proposal",
                        old_term=old_term,
                        new_term=integer(new_status["term"]),
                        rejection=late["errorText"], side_effects=0,
                        final_records=2)
    finally:
        if paused:
            cluster.resume(old)
        cluster.cleanup()


def scenario_snapshot(binary, root):
    cluster = Cluster(binary, root / "04-snapshot-install")
    try:
        leader, _ = cluster.start_all()
        cluster.propose(leader, "snap-base")
        saved = cluster.rpc(leader, "snapshot")
        assert saved["ok"]
        follower = next(index for index in range(3) if index != leader)
        cluster.kill(follower)
        data = cluster.root / f"replica-{follower}"
        shutil.rmtree(data)
        cluster.observe("cleared_replica_data", replica=follower,
                        path=data)
        cluster.propose(leader, "tail-in-snapshot")
        saved = cluster.rpc(leader, "snapshot")
        assert saved["ok"]
        cluster.propose(leader, "tail-after-snapshot")
        cluster.start(follower)
        final = cluster.wait_history(
            "snap-base,tail-in-snapshot,tail-after-snapshot", 3)
        installed = fields(final[follower]["debugState"])
        assert integer(installed["snapshot_loads"]) >= 1
        manifests = list((cluster.root / f"replica-{follower}" / "snapshot").glob(
            "**/snapshot_manifest.txt"))
        assert manifests, "installed snapshot manifest absent"
        matched = []
        for manifest in manifests:
            text = manifest.read_text()
            if "history=snap-base,tail-in-snapshot\n" in text:
                matched.append(manifest)
            assert "column_families=default,meta,records" in text
            assert "file=db/CURRENT" in text
        assert matched, f"no copied pre-tail snapshot manifest: {manifests}"
        load_log = "\n".join(path.read_text(errors="replace")
                             for path in (cluster.root / "logs").glob(
                                 f"replica-{follower}-start-*.log"))
        assert "CYCLE_SNAPSHOT_LOAD_DONE" in load_log
        assert "CYCLE_SNAPSHOT_LOAD_FILE file=db/CURRENT" in load_log
        cluster.observe("PASS", case="snapshot_install_and_log_tail",
                        follower=follower, snapshot_loads=installed["snapshot_loads"],
                        installed_manifest=str(matched[-1]),
                        tail="tail-after-snapshot", final_records=3)
    finally:
        cluster.cleanup()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    root = args.root.resolve()
    if root.exists():
        print(f"FAIL: evidence root already exists: {root}")
        return 2
    root.mkdir(parents=True)
    scenarios = [
        scenario_failover,
        scenario_read_barrier,
        scenario_expected_term,
        scenario_snapshot,
    ]
    passed = 0
    failed = 0
    try:
        for scenario in scenarios:
            scenario(binary, root)
            passed += 1
    except Exception:
        failed += 1
        traceback.print_exc()
    print(f"SUMMARY PASS={passed} SKIP=0 FAIL={failed} TOTAL={len(scenarios)}")
    print(f"EVIDENCE_ROOT={root}")
    return 0 if failed == 0 and passed == len(scenarios) else 1


if __name__ == "__main__":
    sys.exit(main())
