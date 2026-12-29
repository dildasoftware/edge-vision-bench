"""Moves frames from a `FrameSource` into the input channel and handles reconnects (plan §2.2).

* live mode: `put` replaces an unconsumed frame (counted as dropped);
* offline mode: `put_blocking` waits for the consumer, so no frame is dropped.

A source that raises `SourceLostError`, fails to open, or delivers no frame for
``read_timeout_s`` is closed and reopened with exponential backoff (0.5 s -> 8 s, +-20 %).
`SOURCE_LOST` is emitted once per outage and `SOURCE_RECOVERED` (with the downtime) when frames
flow again (REQ-REL-001). A read call that never returns is the supervisor's job: it abandons
this worker and starts a new one with a fresh source (`abandon()`, `id_offset`).
"""

from __future__ import annotations

from edgevision.domain.errors import EndOfStream, SourceLostError, SourceOpenError
from edgevision.domain.events import Event, EventKind
from edgevision.domain.frame import Frame, FrameTrace
from edgevision.pipeline.backoff import ExponentialBackoff
from edgevision.pipeline.channel import Channel
from edgevision.pipeline.latest_slot import SlotClosedError
from edgevision.pipeline.worker import Worker
from edgevision.ports.interfaces import Clock, EventSink, FrameSource

_NS_PER_S = 1_000_000_000
_NS_PER_MS = 1_000_000


class CaptureWorker(Worker):
    def __init__(
        self,
        source: FrameSource,
        out: Channel[Frame],
        *,
        live: bool,
        events: EventSink,
        clock: Clock | None = None,
        backoff: ExponentialBackoff | None = None,
        read_timeout_s: float = 5.0,
        max_reconnects: int | None = None,
        put_timeout_s: float = 0.5,
        id_offset: int = 0,
        outage_since_ns: int | None = None,
        name: str = "capture",
    ) -> None:
        super().__init__(name, clock)
        if read_timeout_s <= 0 or put_timeout_s <= 0:
            raise ValueError("timeouts must be positive")
        self.source = source
        self._out = out
        self._live = live
        self._events = events
        self._backoff = backoff or ExponentialBackoff()
        self._read_timeout_ns = round(read_timeout_s * _NS_PER_S)
        self._max_reconnects = max_reconnects
        self._put_timeout_s = put_timeout_s
        self._id_offset = id_offset
        self._connected = False
        self._outage_since_ns = outage_since_ns  # set while SOURCE_LOST is unanswered
        self._last_frame_ns = 0
        self._failed_attempts = 0
        self._abandoned = False
        self._gave_up = False
        self.frames = 0
        self.reconnects = 0
        self.last_frame_id = id_offset - 1

    # -- state for the supervisor ---------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def in_outage(self) -> bool:
        return self._outage_since_ns is not None

    @property
    def outage_since_ns(self) -> int | None:
        return self._outage_since_ns

    @property
    def gave_up(self) -> bool:
        return self._gave_up

    def abandon(self) -> None:
        """Stop forwarding frames; the thread may stay blocked inside `read()` forever."""
        self._abandoned = True
        self.stop()

    # -- worker -------------------------------------------------------------------------------

    def step(self) -> None:
        if not self._connected:
            self._try_open()
            return
        try:
            frame = self.source.read()
        except EndOfStream:
            self.finish()
            return
        except SourceLostError as exc:
            self._lost(str(exc))
            return
        if self._abandoned:
            return
        now = self.clock.now_ns()
        if frame is None:
            if now - self._last_frame_ns > self._read_timeout_ns:
                self._lost(f"no frame for {self._read_timeout_ns / _NS_PER_S:g} s")
            else:
                self.wait(0.001)
            return
        self._last_frame_ns = now
        if self._outage_since_ns is not None:
            self._recovered(now)
        self._forward(self._renumber(frame))

    def on_stop(self) -> None:
        self.source.close()
        if self.finished and not self._abandoned:
            self._out.close()  # end of a finite source: let the consumer drain and finish

    # -- helpers ------------------------------------------------------------------------------

    def _try_open(self) -> None:
        try:
            self.source.open()
        except (SourceOpenError, SourceLostError) as exc:
            if self._outage_since_ns is None:
                self._start_outage(f"open failed: {exc}")
            self._failed_attempts += 1
            if self._max_reconnects is not None and self._failed_attempts > self._max_reconnects:
                self._gave_up = True
                self.finish()
                return
            self._sleep(self._backoff.next_delay())
            return
        self._connected = True
        self._last_frame_ns = self.clock.now_ns()

    def _sleep(self, seconds: float) -> None:
        """Backoff wait in short slices with heartbeats, so it never looks like a stuck read."""
        deadline = self.clock.now_ns() + round(seconds * _NS_PER_S)
        while not self.stopping:
            remaining = (deadline - self.clock.now_ns()) / _NS_PER_S
            if remaining <= 0:
                return
            self.wait(min(0.25, remaining))
            self.heartbeat()

    def _start_outage(self, reason: str) -> None:
        self._outage_since_ns = self.clock.now_ns()
        self._events.emit(
            Event(
                kind=EventKind.SOURCE_LOST,
                t_ns=self._outage_since_ns,
                data={"source": self.source.name, "reason": reason},
            )
        )

    def _lost(self, reason: str) -> None:
        self.source.close()
        self._connected = False
        if self._outage_since_ns is None:
            self._start_outage(reason)

    def _recovered(self, now: int) -> None:
        since = self._outage_since_ns if self._outage_since_ns is not None else now
        self._outage_since_ns = None
        if self._failed_attempts or since != now:
            self.reconnects += 1
        self._events.emit(
            Event(
                kind=EventKind.SOURCE_RECOVERED,
                t_ns=now,
                data={
                    "source": self.source.name,
                    "downtime_ms": (now - since) / _NS_PER_MS,
                    "attempts": self._failed_attempts,
                },
            )
        )
        self._failed_attempts = 0
        self._backoff.reset()

    def _renumber(self, frame: Frame) -> Frame:
        if self._id_offset == 0:
            self.last_frame_id = frame.frame_id
            return frame
        frame_id = frame.frame_id + self._id_offset
        self.last_frame_id = frame_id
        trace = FrameTrace(frame_id=frame_id, t_capture=frame.trace.t_capture)
        return Frame(
            frame_id=frame_id, image=frame.image, trace=trace, source_pos_ms=frame.source_pos_ms
        )

    def _forward(self, frame: Frame) -> None:
        try:
            if self._live:
                self._out.put(frame)
            else:
                while not self.stopping:
                    if self._out.put_blocking(frame, self._put_timeout_s):
                        break
                    self.heartbeat()  # waiting for a slow consumer is not a stuck read
        except SlotClosedError:
            self.stop()
            return
        self.frames += 1
