"""Bounded in-memory sinks (plan §2.1, principle 3: no unbounded structures)."""

from __future__ import annotations

import pytest

from edgevision.adapters.sinks.memory_sinks import InMemoryEventSink, InMemoryTraceSink
from edgevision.domain.events import Event, EventKind
from edgevision.domain.frame import FrameTrace
from edgevision.ports.interfaces import EventSink, TraceSink


def test_event_sink_keeps_newest_and_counts_drops() -> None:
    sink = InMemoryEventSink(capacity=3)
    assert isinstance(sink, EventSink)
    for t in range(1, 6):
        sink.emit(Event(EventKind.BUDGET_BREACH, t_ns=t))
    assert [event.t_ns for event in sink.events()] == [3, 4, 5]
    assert sink.dropped == 2


def test_trace_sink_keeps_newest_and_counts_drops() -> None:
    sink = InMemoryTraceSink(capacity=2)
    assert isinstance(sink, TraceSink)
    for frame_id in range(4):
        sink.record(FrameTrace(frame_id=frame_id))
    assert [trace.frame_id for trace in sink.traces()] == [2, 3]
    assert sink.dropped == 2


@pytest.mark.parametrize("sink_type", [InMemoryEventSink, InMemoryTraceSink])
def test_capacity_must_be_positive(sink_type: type) -> None:
    with pytest.raises(ValueError, match="positive"):
        sink_type(capacity=0)
