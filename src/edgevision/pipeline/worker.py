"""Thread lifecycle shared by pipeline workers (plan §2.2, ADR-0002).

A worker repeatedly calls `step()` on its own daemon thread until stopped. Every step refreshes a
heartbeat (monotonic clock), so the supervisor can tell a blocked thread from a slow one. An
exception escaping `step()` ends the thread and is kept in `crash`; the supervisor decides
whether to restart. Daemon threads matter: a thread stuck in a native call that never returns
must not keep the process alive at shutdown.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from edgevision.core.clock import MonotonicClock
from edgevision.ports.interfaces import Clock


class FatalWorkerError(RuntimeError):
    """Raised by a worker that cannot continue; restarting it would not help."""


@dataclass(frozen=True, slots=True)
class WorkerCrash:
    t_ns: int
    error: str
    fatal: bool = False


class Worker:
    """Base class: subclasses implement `step()` and may override `on_start()` / `on_stop()`."""

    def __init__(self, name: str, clock: Clock | None = None) -> None:
        self.name = name
        self.clock: Clock = clock if clock is not None else MonotonicClock()
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self._heartbeat_ns = 0
        self._steps = 0
        self._crash: WorkerCrash | None = None
        self._finished = False

    # -- for subclasses -----------------------------------------------------------------------

    def step(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def on_start(self) -> None:
        """Runs on the worker thread before the first step."""

    def on_stop(self) -> None:
        """Runs on the worker thread after the last step, also after a crash."""

    def heartbeat(self) -> None:
        self._heartbeat_ns = self.clock.now_ns()

    def finish(self) -> None:
        """Called by a subclass when its work is complete (e.g. end of a video file)."""
        self._finished = True
        self._stop.set()

    def wait(self, seconds: float) -> bool:
        """Sleep that returns early (True) when the worker is asked to stop."""
        return self._stop.wait(seconds)

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    # -- lifecycle ----------------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError(f"{self.name} already started")
        self.heartbeat()
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the thread to end; True if it did."""
        if self._thread is None:
            return True
        return self._done.wait(timeout)

    def _run(self) -> None:
        try:
            self.on_start()
            while not self._stop.is_set():
                self.step()
                self._steps += 1
                self.heartbeat()
        except Exception as exc:
            self._crash = WorkerCrash(
                self.clock.now_ns(),
                f"{type(exc).__name__}: {exc}",
                fatal=isinstance(exc, FatalWorkerError),
            )
        finally:
            try:
                self.on_stop()
            except Exception as exc:
                if self._crash is None:
                    self._crash = WorkerCrash(self.clock.now_ns(), f"{type(exc).__name__}: {exc}")
            self._done.set()

    # -- observation --------------------------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self._thread is not None and not self._done.is_set()

    @property
    def crash(self) -> WorkerCrash | None:
        return self._crash

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def heartbeat_ns(self) -> int:
        return self._heartbeat_ns

    @property
    def steps(self) -> int:
        return self._steps
