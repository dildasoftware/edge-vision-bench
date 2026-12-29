"""Background writers: JSONL events and CSV traces never block or raise (plan §2.2)."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import pytest

from edgevision.adapters.sinks.jsonl_event_sink import FanOutEventSink, JsonlEventSink
from edgevision.adapters.sinks.memory_sinks import InMemoryEventSink, InMemoryTraceSink
from edgevision.domain.events import Event, EventKind
from edgevision.domain.frame import STAMP_FIELDS, FrameTrace
from edgevision.telemetry.background_writer import BackgroundLineWriter
from edgevision.telemetry.trace_buffer import COLUMNS
from edgevision.telemetry.trace_writer import FanOutTraceSink, TraceCsvWriter


def _trace(i: int) -> FrameTrace:
    trace = FrameTrace(frame_id=i, n_detections=i % 3, dropped_before=i % 2)
    for k, name in enumerate(STAMP_FIELDS):
        setattr(trace, name, 1_000 + 10 * i + k)
    return trace


def test_jsonl_sink_writes_one_object_per_event(tmp_path: Path) -> None:
    sink = JsonlEventSink(tmp_path / "logs" / "events.jsonl")
    sink.emit(Event(kind=EventKind.SOURCE_LOST, t_ns=5, data={"reason": "çöğüş"}))
    sink.emit(Event(kind=EventKind.SOURCE_RECOVERED, t_ns=9, frame_id=3))
    sink.close()
    lines = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["kind"] for line in lines] == ["source_lost", "source_recovered"]
    assert json.loads(lines[0])["data"]["reason"] == "çöğüş"
    stats = sink.stats()
    assert (stats.accepted, stats.written, stats.dropped, stats.write_errors) == (2, 2, 0, 0)
    sink.emit(Event(kind=EventKind.SOURCE_LOST, t_ns=10))  # after close: dropped, no error
    assert sink.stats().dropped == 1


def test_csv_writer_has_a_header_and_one_row_per_trace(tmp_path: Path) -> None:
    writer = TraceCsvWriter(tmp_path / "trace.csv")
    for i in range(50):
        writer.record(_trace(i))
    writer.close()
    with (tmp_path / "trace.csv").open(encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == list(COLUMNS)
    assert len(rows) == 51
    assert rows[1][0] == "0"
    assert int(rows[50][COLUMNS.index("t_rules_done")]) == 1_000 + 490 + 6
    assert writer.path == tmp_path / "trace.csv"


def test_appending_to_an_existing_csv_does_not_repeat_the_header(tmp_path: Path) -> None:
    for _ in range(2):
        writer = TraceCsvWriter(tmp_path / "trace.csv")
        writer.record(_trace(1))
        writer.close()
    lines = (tmp_path / "trace.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3


def test_full_buffer_drops_and_counts_instead_of_blocking(tmp_path: Path) -> None:
    writer = BackgroundLineWriter(tmp_path / "x.log", max_buffered=1, flush_every=1)
    for i in range(5000):
        writer.write_line(f"line {i}")
    writer.close()
    stats = writer.stats()
    assert stats.accepted + stats.dropped == 5000
    assert stats.written == stats.accepted
    assert len((tmp_path / "x.log").read_text().splitlines()) == stats.written


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX permissions as non-root"
)
def test_unwritable_directory_counts_errors_and_never_raises(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        sink = JsonlEventSink(locked / "events.jsonl")
        sink.emit(Event(kind=EventKind.SOURCE_LOST, t_ns=1))
        sink.close()
    finally:
        locked.chmod(0o700)
    stats = sink.stats()
    assert stats.write_errors == 1
    assert stats.written == 0
    assert stats.last_error is not None


def test_a_path_that_is_a_directory_counts_errors_and_never_raises(tmp_path: Path) -> None:
    # Works as root too: opening a directory for appending always fails.
    sink = JsonlEventSink(tmp_path)
    sink.emit(Event(kind=EventKind.SOURCE_LOST, t_ns=1))
    sink.close()
    stats = sink.stats()
    assert stats.write_errors == 1
    assert stats.written == 0
    assert stats.dropped == 1
    assert "Error" in (stats.last_error or "")


def test_writer_rejects_bad_limits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="positive"):
        BackgroundLineWriter(tmp_path / "x", max_buffered=0)


class _Broken:
    def emit(self, event: Event) -> None:
        raise RuntimeError("boom")

    def record(self, trace: FrameTrace) -> None:
        raise RuntimeError("boom")


def test_fan_out_sinks_isolate_a_failing_sink() -> None:
    events = InMemoryEventSink()
    FanOutEventSink(_Broken(), None, events).emit(Event(kind=EventKind.SOURCE_LOST, t_ns=1))
    assert len(events.events()) == 1
    traces = InMemoryTraceSink()
    FanOutTraceSink(_Broken(), None, traces).record(_trace(0))
    assert len(traces.traces()) == 1
