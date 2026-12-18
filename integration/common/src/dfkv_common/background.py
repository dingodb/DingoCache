"""Background workers that borrow a connector's native client handle."""

import logging
import sys
import threading
import time
from typing import Callable, Optional


# The owner is shutting down. An empty string still means a failed read.
SKIP_SNAPSHOT = object()


class ClientWorker(threading.Thread):
    """A worker may release the last owner while executing a callback."""

    on_exit: Optional[Callable[[], None]] = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._finished = threading.Event()

    def run(self):
        try:
            super().run()
        finally:
            # Only this worker can install the callback, while inside run().
            # Detach it so a saved thread reference cannot retain the owner.
            cleanup, self.on_exit = self.on_exit, None
            try:
                if cleanup is not None:
                    cleanup()
            finally:
                self._finished.set()

    def wait_for_exit(self, timeout=None) -> bool:
        # On CPython 3.11/3.12 an interrupted join can mark a running
        # thread stopped. Wait for the callback itself before joining.
        if sys.is_finalizing():
            # A daemon may never reach its finally block or finish teardown.
            return self._finished.is_set() and not self.is_alive()
        deadline = None if timeout is None else time.monotonic() + timeout
        if not self._finished.wait(timeout):
            return False
        # Thread-local destructors can still run after run() returns.
        remaining = None if deadline is None else max(0, deadline - time.monotonic())
        self.join(remaining)
        return not self.is_alive()


class SnapshotPoller:
    """Poll once at startup, then periodically until shutdown."""

    def __init__(self, name, interval_s):
        self._name = name
        self._interval = float(interval_s)
        self._stop = threading.Event()
        self._thread = None

    def poll_once(self):
        raise NotImplementedError

    def _poll(self):
        try:
            self.poll_once()
        except Exception:
            pass  # poll_once reports failures, retry on the next interval

    def _loop(self):
        while not self._stop.wait(self._interval):
            self._poll()

    def start(self):
        if self._interval <= 0:
            return
        self._poll()
        self._thread = ClientWorker(target=self._loop, name=self._name, daemon=True)
        try:
            self._thread.start()
        except Exception:
            self._thread = None
            raise

    def request_stop(self):
        self._stop.set()

    def is_current_thread(self) -> bool:
        return self._thread is threading.current_thread()

    def stop(self, timeout=2.0) -> bool:
        """Keep a live thread joinable when the caller cannot wait longer."""
        self.request_stop()
        thread = self._thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return False
        if not thread.wait_for_exit(timeout):
            if not sys.is_finalizing():
                logging.getLogger(__name__).warning(
                    "dfkv: %s still running after %ss", thread.name, timeout)
            return False
        self._thread = None
        return True
