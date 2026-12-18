"""Exercise the real vLLM snapshot workers without RDMA or a collector."""

import gc
import subprocess
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

_INTEGRATION = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_INTEGRATION / "common" / "src"))
sys.path.insert(0, str(_INTEGRATION / "vllm" / "src"))

from dfkv_vllm import dfkv_client as module


_SNAPSHOT = "dfkv_client_ring_members 1\ndfkv_client_ops_served_total 1\n"
_INTERVALS = ("DFKV_CLIENT_STATS_POLL_S", "DFKV_PEER_LATENCY_POLL_S")


def _setup_native(monkeypatch):
    lib = SimpleNamespace(
        dfkv_open_v2=lambda options: 1234,
        dfkv_transport_mode=lambda handle: b"rdma",
        dfkv_version=lambda: b"test",
        dfkv_close=Mock(),
    )
    monkeypatch.setattr(module, "load_lib", lambda path: lib)
    monkeypatch.setattr(module, "read_snapshot", Mock(return_value=_SNAPSHOT))
    monkeypatch.setenv("DFKV_CLIENT_STATS_POLL_S", "60")
    monkeypatch.setenv("DFKV_PEER_LATENCY_POLL_S", "60")
    monkeypatch.setenv("DFKV_METRICS_ENABLED", "1")
    monkeypatch.setenv("DFKV_METRICS_EXPORTER", "stdlib")
    monkeypatch.setenv(module._tcfg.ENV_TRACING_ENABLED, "0")
    monkeypatch.delenv("DFKV_HOT_CONFIG", raising=False)
    monkeypatch.setattr(module._push_metrics._Recorder, "_setup_stdlib", lambda *a: None)
    return lib


@pytest.fixture
def native(monkeypatch):
    return _setup_native(monkeypatch)


def _client():
    return module.DfkvDeviceClient(members="n=127.0.0.1:1", key_namespace=b"test")


def _pollers(client):
    stats, peer = client._stats_poller, client._peer_lat_poller
    assert stats is not None and peer is not None
    return stats, peer


def _worker(poller):
    thread = poller._thread
    assert thread is not None
    return thread


def test_idle_pollers_do_not_keep_client_alive(native):
    client = _client()
    workers = [_worker(p) for p in _pollers(client)]
    ref = weakref.ref(client)
    del client
    gc.collect()
    try:
        assert ref() is None
        assert all(not worker.is_alive() for worker in workers)
        native.dfkv_close.assert_called_once_with(1234)
    finally:
        if (remaining := ref()) is not None:
            remaining.close()


@pytest.mark.parametrize("interval", _INTERVALS)
def test_close_waits_past_timeout_for_each_snapshot_reader(native, monkeypatch, interval):
    reading, resume = threading.Event(), threading.Event()
    events = []

    def snapshot(lib, handle):
        # Both pollers also sample synchronously in the constructor.
        if threading.current_thread() is not threading.main_thread():
            events.append("reading")
            reading.set()
            resume.wait(10)
            events.append("read_complete")
        return _SNAPSHOT

    native.dfkv_close.side_effect = lambda handle: events.append("close")
    monkeypatch.setattr(module, "read_snapshot", snapshot)
    monkeypatch.setenv(interval, "0.01")
    client = _client()
    pollers = _pollers(client)
    workers = [_worker(p) for p in pollers]
    closer = threading.Thread(target=client.close, daemon=True)
    try:
        assert reading.wait(3)
        closer.start()
        assert all(p._stop.wait(1) for p in pollers)
        closer.join(2.2)
        assert closer.is_alive()
        client.close()  # A second caller cannot release the busy handle.
        assert client._h == 1234
        assert events == ["reading"]
    finally:
        resume.set()
        if closer.ident is not None:
            closer.join(3)
        client.close()
    assert not closer.is_alive() and all(not t.is_alive() for t in workers)
    assert events == ["reading", "read_complete", "close"]
    native.dfkv_close.assert_called_once_with(1234)


@pytest.mark.parametrize("interval", _INTERVALS)
def test_last_reference_dropped_during_snapshot(native, monkeypatch, interval):
    reading, resume = threading.Event(), threading.Event()

    def snapshot(lib, handle):
        if threading.current_thread() is not threading.main_thread():
            reading.set()
            resume.wait(5)
        return _SNAPSHOT

    monkeypatch.setattr(module, "read_snapshot", snapshot)
    monkeypatch.setenv(interval, "0.01")
    client = _client()
    workers = [_worker(p) for p in _pollers(client)]
    ref = weakref.ref(client)
    try:
        assert reading.wait(3)
        del client
        assert ref() is not None
        native.dfkv_close.assert_not_called()
        resume.set()
        for worker in workers:
            worker.join(2)
        assert all(not worker.is_alive() for worker in workers)
        assert ref() is None
        native.dfkv_close.assert_called_once_with(1234)
    finally:
        resume.set()
        if (remaining := ref()) is not None:
            remaining.close()


def test_close_inside_snapshot_defers_release_until_callback_returns(native, monkeypatch):
    ready = threading.Event()
    events = []

    def snapshot(lib, handle):
        if threading.current_thread() is not threading.main_thread():
            ready.wait(3)
            client.close()
            events.append("read_complete")
        return _SNAPSHOT

    native.dfkv_close.side_effect = lambda handle: events.append("close")
    monkeypatch.setattr(module, "read_snapshot", snapshot)
    monkeypatch.setenv("DFKV_CLIENT_STATS_POLL_S", "0.01")
    client = _client()
    stats, _ = _pollers(client)
    worker = _worker(stats)
    ready.set()
    worker.join(3)
    assert not worker.is_alive()
    assert events == ["read_complete", "close"]
    assert client._h is None


def test_unconfirmed_worker_exit_preserves_handle(native, monkeypatch):
    client = _client()
    stats, peer = _pollers(client)
    monkeypatch.setattr(stats, "stop", lambda timeout=2: False)
    with pytest.raises(RuntimeError, match="worker did not exit"):
        client.close()
    try:
        native.dfkv_close.assert_not_called()
    finally:
        # Drain both real workers before releasing the fixture's shared state.
        for poller in (stats, peer):
            worker = _worker(poller)
            worker.join(2)
            assert not worker.is_alive()
        client._finish_close()


def test_shutdown_ticks_do_not_read_or_mark_failures(native, monkeypatch):
    client = _client()
    stats, peer = _pollers(client)
    health = stats.health(), peer._rec.client_poll_snapshot()
    assert health[0]["success"] == health[1]["success"] == 1
    module.read_snapshot.reset_mock()
    request_stop = stats.request_stop

    def tick_before_stop():
        # A scheduled poll can wake after close is claimed but before stop.
        stats.poll_once()
        peer.poll_once()
        request_stop()

    monkeypatch.setattr(stats, "request_stop", tick_before_stop)
    client.close()
    module.read_snapshot.assert_not_called()
    assert (stats.health(), peer._rec.client_poll_snapshot()) == health
    native.dfkv_close.assert_called_once_with(1234)


@pytest.mark.parametrize("native_fails", [False, True])
def test_cleanup_failures_are_isolated(native, monkeypatch, caplog, native_fails):
    client = _client()
    # Fail inside each real release, after its shared reference count drops.
    metrics = Mock(side_effect=RuntimeError("metrics shutdown failed"))
    tracing = Mock(side_effect=RuntimeError("tracing shutdown failed"))
    hot_config = Mock(side_effect=RuntimeError("hot config stop failed"))
    monkeypatch.setattr(module._push_metrics._recorder, "shutdown", metrics)
    monkeypatch.setattr(module._push_tracing._tracer, "shutdown", tracing)
    monkeypatch.setattr(module._hot_config, "stop", hot_config)

    if native_fails:
        native.dfkv_close.side_effect = ValueError("native close failed")
        with pytest.raises(ValueError) as exc:
            client.close()
        assert exc.value is native.dfkv_close.side_effect
    else:
        client.close()
    client.close()

    native.dfkv_close.assert_called_once_with(1234)
    for stop in (metrics, tracing, hot_config):
        stop.assert_called_once()
        assert str(stop.side_effect) in caplog.text
    assert module._push_metrics._users == module._push_tracing._users == 0
    assert module._hot_config_users == 0


def test_finalizing_skips_live_workers_and_preserves_handle(native, monkeypatch):
    client = _client()
    pollers = _pollers(client)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(module, "sys", SimpleNamespace(is_finalizing=lambda: True))
            client.close()
        assert all(_worker(p).is_alive() and not p._stop.is_set() for p in pollers)
        assert client._h == 1234
        native.dfkv_close.assert_not_called()
    finally:
        client.close()
    native.dfkv_close.assert_called_once_with(1234)


def test_process_exits_with_live_snapshot_workers():
    script = """
from pytest import MonkeyPatch
from test_client_shutdown import _setup_native, _client, _pollers, _worker

_setup_native(MonkeyPatch())
client = _client()
assert all(_worker(p).is_alive() for p in _pollers(client))
client._cycle = client  # Leave cleanup to interpreter shutdown.
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script], cwd=Path(__file__).parent,
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
