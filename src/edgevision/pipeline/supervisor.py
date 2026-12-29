"""Health state machine, worker restarts and stuck-read recovery (plan §2.2).

The supervisor ticks at ``tick_hz`` (2 Hz by default) on its own thread. `tick()` holds all the
logic and can also be called directly from tests. Per tick it:

1. marks the pipeline FAILED on a fatal worker error, on a source that gave up reconnecting, or
   when restarts exceed ``max_restarts_per_minute`` (`WORKER_RESTARTED` for each restart);
2. replaces a capture worker whose heartbeat is older than ``stuck_read_factor x
   read_timeout_s`` -- a read call that never returns. The old thread is abandoned (it is a
   daemon thread and forwards nothing if it ever wakes up); the new worker gets a fresh source and
   continues the frame numbering;
3. derives the health state: STARTING until the first processed frame, RECONNECTING during an
   outage, DEGRADED while a reason is active (e.g. ``cpu_fallback``), otherwise RUNNING;
4. ends the run (STOPPING -> STOPPED) when a finite source is exhausted and fully processed.

Deviation from the plan's diagram, recorded in ADR-0007: STARTING -> RECONNECTING is allowed,
for a live source that is unreachable at start-up.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from edgevision.domain.events import Event, EventKind
from edgevision.domain.health import HealthState
from edgevision.pipeline.capture_worker import CaptureWorker
from edgevision.pipeline.inference_worker import InferenceWorker
from edgevision.pipeline.worker import Worker
from edgevision.ports.interfaces import Clock, EventSink

_NS_PER_S = 1_000_000_000

H = HealthState
ALLOWED: dict[HealthState, frozenset[HealthState]] = {
    H.STARTING: frozenset({H.RUNNING, H.RECONNECTING, H.FAILED, H.STOPPING}),
    H.RUNNING: frozenset({H.RECONNECTING, H.DEGRADED, H.STOPPING, H.FAILED}),
    H.DEGRADED: frozenset({H.RUNNING, H.RECONNECTING, H.STOPPING, H.FAILED}),
    H.RECONNECTING: frozenset({H.RUNNING, H.FAILED, H.STOPPING}),
    H.STOPPING: frozenset({H.STOPPED, H.FAILED}),
    H.STOPPED: frozenset(),
    H.FAILED: frozenset(),
}
TERMINAL = frozenset({H.STOPPED, H.FAILED})


@dataclass(frozen=True, slots=True)
class Transition:
    t_ns: int
    old: HealthState
    new: HealthState
    reason: str


class HealthTracker:
    """Thread-safe health state with the allowed transitions of the plan's state machine."""

    def __init__(self, clock: Clock, history: int = 200) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._state = H.STARTING
        self._reasons: frozenset[str] = frozenset()
        self._history: deque[Transition] = deque(maxlen=history)
        self._failure: str | None = None

    @property
    def state(self) -> HealthState:
        with self._lock:
            return self._state

    @property
    def reasons(self) -> frozenset[str]:
        with self._lock:
            return self._reasons

    @property
    def failure(self) -> str | None:
        with self._lock:
            return self._failure

    def history(self) -> list[Transition]:
        with self._lock:
            return list(self._history)

    def set_reasons(self, reasons: Iterable[str]) -> None:
        with self._lock:
            self._reasons = frozenset(reasons)

    def transition(self, new: HealthState, reason: str = "") -> bool:
        """Move to `new` if allowed; returns whether the state changed."""
        with self._lock:
            old = self._state
            if new == old or new not in ALLOWED[old]:
                return False
            self._state = new
            if new is H.FAILED:
                self._failure = reason
            self._history.append(Transition(self._clock.now_ns(), old, new, reason))
            return True


class Supervisor(Worker):
    def __init__(
        self,
        *,
        capture_factory: Callable[[int, int | None], CaptureWorker],
        inference_factory: Callable[[], InferenceWorker],
        health: HealthTracker,
        events: EventSink,
        clock: Clock,
        read_timeout_s: float,
        tick_hz: float = 2.0,
        stuck_read_factor: float = 2.0,
        max_restarts_per_minute: int = 3,
        max_abandoned_threads: int = 8,
        degraded_reasons: Callable[[], Iterable[str]] = frozenset,
        on_terminal: Callable[[], None] | None = None,
    ) -> None:
        super().__init__("supervisor", clock)
        self._capture_factory = capture_factory
        self._inference_factory = inference_factory
        self.health = health
        self._events = events
        self._period_s = 1.0 / tick_hz
        self._stuck_ns = round(stuck_read_factor * read_timeout_s * _NS_PER_S)
        self._max_restarts = max_restarts_per_minute
        self._max_abandoned = max_abandoned_threads
        self._degraded_reasons = degraded_reasons
        self._on_terminal = on_terminal
        self._restarts: dict[str, deque[int]] = {"capture": deque(), "inference": deque()}
        self.capture: CaptureWorker | None = None
        self.inference: InferenceWorker | None = None
        self.abandoned: list[CaptureWorker] = []
        self.restarts_total = 0
        self.lock = threading.RLock()

    # -- lifecycle ----------------------------------------------------------------------------

    def start_pipeline(self) -> None:
        with self.lock:
            self.inference = self._inference_factory()
            self.capture = self._capture_factory(0, None)
            self.inference.start()
            self.capture.start()
        self.start()

    def step(self) -> None:
        if self.wait(self._period_s):
            return
        self.tick()

    def shutdown(self, reason: str = "stop requested", timeout: float = 5.0) -> None:
        """STOPPING -> stop workers -> STOPPED (unless already FAILED)."""
        self.stop()
        self.health.transition(H.STOPPING, reason)
        self._stop_workers(timeout)
        self.health.transition(H.STOPPED, reason)
        if self._on_terminal is not None:
            self._on_terminal()

    def _stop_workers(self, timeout: float) -> None:
        with self.lock:
            workers = [w for w in (self.capture, self.inference) if w is not None]
        for worker in workers:
            worker.stop()
        for worker in workers:
            worker.join(timeout)

    def _fail(self, reason: str) -> None:
        if self.health.transition(H.FAILED, reason):
            self.stop()
            self._stop_workers(2.0)
            if self._on_terminal is not None:
                self._on_terminal()

    # -- the tick -----------------------------------------------------------------------------

    def tick(self) -> None:
        if self.health.state in TERMINAL or self.health.state is H.STOPPING:
            return
        with self.lock:
            capture, inference = self.capture, self.inference
        if capture is None or inference is None:
            return
        now = self.clock.now_ns()
        if not self._check_inference(inference, now) or not self._check_capture(capture, now):
            return
        with self.lock:
            capture, inference = self.capture, self.inference
        if capture is None or inference is None:  # pragma: no cover - replaced, never cleared
            return

        if capture.finished and inference.finished:
            self.shutdown("source exhausted and all frames processed")
            return
        if capture.in_outage:
            self.health.transition(H.RECONNECTING, "source lost")
            return
        if inference.frames == 0 and self.health.state is H.STARTING:
            return
        reasons = frozenset(self._degraded_reasons())
        self.health.set_reasons(reasons)
        if self.health.state in (H.STARTING, H.RECONNECTING):
            self.health.transition(H.RUNNING, "frames flowing")
        if reasons:
            self.health.transition(H.DEGRADED, ",".join(sorted(reasons)))
        else:
            self.health.transition(H.RUNNING, "no degradation reason")

    def _restart_allowed(self, worker: str, now: int) -> bool:
        window = self._restarts[worker]
        while window and now - window[0] > 60 * _NS_PER_S:
            window.popleft()
        if len(window) >= self._max_restarts:
            return False
        window.append(now)
        self.restarts_total += 1
        return True

    def _restarted(self, worker: str, now: int, reason: str, action: str) -> None:
        self._events.emit(
            Event(
                kind=EventKind.WORKER_RESTARTED,
                t_ns=now,
                data={"worker": worker, "reason": reason, "action": action},
            )
        )

    def _check_inference(self, inference: InferenceWorker, now: int) -> bool:
        crash = inference.crash
        if crash is None:
            return True
        if crash.fatal:
            self._fail(f"inference: {crash.error}")
            return False
        if not self._restart_allowed("inference", now):
            self._fail(f"inference crashed too often; last error: {crash.error}")
            return False
        try:
            replacement = self._inference_factory()
        except Exception as exc:
            self._fail(f"inference restart failed: {exc}")
            return False
        with self.lock:
            self.inference = replacement
        self._restarted("inference", now, crash.error, "worker_restarted")
        replacement.start()
        return True

    def _check_capture(self, capture: CaptureWorker, now: int) -> bool:
        if capture.gave_up:
            self._fail("source unavailable: reconnect limit reached")
            return False
        crash = capture.crash
        stuck = capture.alive and now - capture.heartbeat_ns > self._stuck_ns
        if crash is None and not stuck:
            return True
        if stuck:
            reason = f"read call stuck for {(now - capture.heartbeat_ns) / _NS_PER_S:.1f} s"
            capture.abandon()
            self.abandoned.append(capture)
            if len(self.abandoned) > self._max_abandoned:
                self._fail(f"{len(self.abandoned)} capture threads stuck; giving up")
                return False
            outage = capture.outage_since_ns
            if outage is None:
                outage = now
                self._events.emit(
                    Event(
                        kind=EventKind.SOURCE_LOST,
                        t_ns=now,
                        data={"source": capture.source.name, "reason": reason},
                    )
                )
        else:
            assert crash is not None
            reason = crash.error
            if not self._restart_allowed("capture", now):
                self._fail(f"capture crashed too often; last error: {crash.error}")
                return False
            outage = capture.outage_since_ns
        try:
            replacement = self._capture_factory(capture.last_frame_id + 1, outage)
        except Exception as exc:
            self._fail(f"capture restart failed: {exc}")
            return False
        with self.lock:
            self.capture = replacement
        self._restarted("capture", now, reason, "new_source_and_worker")
        replacement.start()
        return True
