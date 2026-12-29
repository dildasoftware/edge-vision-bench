"""Detection chain on the inference thread; stamps every stage (plan §2.2, REQ-OBS-001).

For each frame: dequeue -> preprocess -> inference -> postprocess -> tracking -> rules, with one
monotonic timestamp after each step. Tracking and rules arrive in Sprint 6; until then their
stamps are taken right after postprocessing, so every trace still carries all seven stamps and
the two stages read as ~0 ms.

A frame that raises is skipped. After ``max_consecutive_errors`` failures in a row the detector
is rebuilt from its factory (`WORKER_RESTARTED`); if rebuilding fails, or the rebuild budget is
used up, the worker raises `FatalWorkerError` and the supervisor marks the pipeline FAILED.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from edgevision.domain.detections import Detections, Tracks
from edgevision.domain.events import Event, EventKind
from edgevision.domain.frame import Frame
from edgevision.pipeline.channel import Channel
from edgevision.pipeline.worker import FatalWorkerError, Worker
from edgevision.ports.interfaces import Clock, Detector, EventSink, TraceSink, Tracker
from edgevision.telemetry.forensics import TailForensics

_NS_PER_S = 1_000_000_000


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """What the encoder (Sprint 7) receives for drawing."""

    frame: Frame
    detections: Detections
    tracks: Tracks | None


class InferenceWorker(Worker):
    def __init__(
        self,
        detector: Detector,
        inp: Channel[Frame],
        *,
        traces: TraceSink,
        events: EventSink,
        out: Channel[InferenceResult] | None = None,
        tracker: Tracker | None = None,
        forensics: TailForensics | None = None,
        detector_factory: Callable[[], Detector] | None = None,
        clock: Clock | None = None,
        get_timeout_s: float = 0.5,
        max_consecutive_errors: int = 5,
        max_rebuilds_per_minute: int = 3,
        name: str = "inference",
    ) -> None:
        super().__init__(name, clock)
        if get_timeout_s <= 0 or max_consecutive_errors <= 0 or max_rebuilds_per_minute < 0:
            raise ValueError("invalid inference worker limits")
        self.detector = detector
        self._inp = inp
        self._out = out
        self._traces = traces
        self._events = events
        self._tracker = tracker
        self._forensics = forensics
        self._factory = detector_factory
        self._get_timeout_s = get_timeout_s
        self._max_errors = max_consecutive_errors
        self._max_rebuilds = max_rebuilds_per_minute
        self._rebuilds: deque[int] = deque()
        self._consecutive_errors = 0
        self.frames = 0
        self.frame_errors = 0
        self.forensics_errors = 0
        self.last_error: str | None = None

    def step(self) -> None:
        item = self._inp.get(self._get_timeout_s)
        if item is None:
            if self._inp.closed:
                self.finish()  # the producer finished and everything was drained
            return
        frame, dropped = item
        trace = frame.trace
        now = self.clock.now_ns
        trace.t_dequeue = now()
        trace.dropped_before = dropped
        try:
            tensor, meta = self.detector.preprocess(frame.image)
            trace.t_pre_done = now()
            raw = self.detector.infer(tensor)
            trace.t_infer_done = now()
            detections = self.detector.postprocess(raw, meta)
            trace.t_post_done = now()
            tracks = self._tracker.update(detections, frame.frame_id) if self._tracker else None
            trace.t_track_done = now()
            trace.t_rules_done = now()  # zone rules: Sprint 6
        except Exception as exc:
            self._frame_failed(exc)
            return
        self._consecutive_errors = 0
        trace.n_detections = len(detections)
        trace.n_tracks = 0 if tracks is None else len(tracks)
        self.frames += 1
        self._traces.record(trace)
        if self._forensics is not None:
            try:
                self._forensics.offer(trace, frame.image)
            except Exception:
                self.forensics_errors += 1
        if self._out is not None:
            self._out.put(InferenceResult(frame, detections, tracks))

    def _frame_failed(self, exc: Exception) -> None:
        self.frame_errors += 1
        self._consecutive_errors += 1
        self.last_error = f"{type(exc).__name__}: {exc}"
        if self._consecutive_errors < self._max_errors:
            return
        if self._factory is None:
            raise FatalWorkerError(
                f"{self._max_errors} consecutive frame errors: {self.last_error}"
            )
        now = self.clock.now_ns()
        while self._rebuilds and now - self._rebuilds[0] > 60 * _NS_PER_S:
            self._rebuilds.popleft()
        if len(self._rebuilds) >= self._max_rebuilds:
            raise FatalWorkerError(
                f"detector rebuilt {len(self._rebuilds)} times in a minute, still failing: "
                f"{self.last_error}"
            )
        try:
            self.detector = self._factory()
        except Exception as exc2:
            raise FatalWorkerError(f"detector rebuild failed: {exc2}") from exc2
        self._rebuilds.append(now)
        self._consecutive_errors = 0
        self._events.emit(
            Event(
                kind=EventKind.WORKER_RESTARTED,
                t_ns=now,
                data={
                    "worker": self.name,
                    "action": "detector_rebuilt",
                    "reason": f"{self._max_errors} consecutive frame errors",
                    "last_error": self.last_error,
                },
            )
        )
