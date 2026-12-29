"""Bounded in-memory sinks for tests and the live dashboard buffers (plan §2.3)."""

from __future__ import annotations

import threading
from collections import deque

from edgevision.domain.events import Event
from edgevision.domain.frame import FrameTrace


class InMemoryEventSink:
    """`EventSink` keeping the newest `capacity` events; older ones are dropped and counted."""

    def __init__(self, capacity: int = 10_000) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._events: deque[Event] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self.dropped = 0

    def emit(self, event: Event) -> None:
        with self._lock:
            if len(self._events) == self._events.maxlen:
                self.dropped += 1
            self._events.append(event)

    def events(self) -> list[Event]:
        with self._lock:
            return list(self._events)


class InMemoryTraceSink:
    """`TraceSink` keeping the newest `capacity` traces; older ones are dropped and counted."""

    def __init__(self, capacity: int = 10_000) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._traces: deque[FrameTrace] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self.dropped = 0

    def record(self, trace: FrameTrace) -> None:
        with self._lock:
            if len(self._traces) == self._traces.maxlen:
                self.dropped += 1
            self._traces.append(trace)

    def traces(self) -> list[FrameTrace]:
        with self._lock:
            return list(self._traces)
