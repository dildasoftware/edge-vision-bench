"""Trace ring buffer and window statistics."""

from __future__ import annotations

import threading

import pytest

from edgevision.domain.frame import STAMP_FIELDS, FrameTrace
from edgevision.telemetry.trace_buffer import COLUMNS, TraceRingBuffer

MS = 1_000_000


def trace(frame_id: int, t_capture: int, stage_ms: float = 1.0, dropped: int = 0) -> FrameTrace:
    t = FrameTrace(frame_id=frame_id, dropped_before=dropped)
    for k, name in enumerate(STAMP_FIELDS):
        setattr(t, name, t_capture + round(k * stage_ms * MS))
    return t


def test_keeps_only_the_newest_entries_and_counts_all() -> None:
    ring = TraceRingBuffer(capacity=3)
    for i in range(5):
        ring.record(trace(i, 1_000 + i))
    table = ring.table()
    assert table[:, COLUMNS.index("frame_id")].tolist() == [2, 3, 4]
    assert ring.total_recorded == 5


def test_empty_buffer() -> None:
    ring = TraceRingBuffer()
    assert ring.table().shape == (0, len(COLUMNS))
    stats = ring.window(now_ns=10**12, seconds=1)
    assert (stats.frames, stats.fps, stats.detect_e2e) == (0, 0.0, None)


def test_window_selects_by_completion_time_and_summarises() -> None:
    ring = TraceRingBuffer()
    base = 10**12
    for i in range(30):  # one frame every 100 ms, each stage 2 ms -> e2e 12 ms
        ring.record(trace(i, base + i * 100 * MS, stage_ms=2.0, dropped=1))
    now = base + 29 * 100 * MS + 12 * MS
    stats = ring.window(now_ns=now, seconds=1.0)
    assert stats.frames == 10
    assert stats.fps == pytest.approx(10.0)
    assert stats.dropped == 10
    assert stats.detect_e2e is not None
    assert stats.detect_e2e.p99 == pytest.approx(12.0)
    assert stats.stages_p95_ms["inference"] == pytest.approx(2.0)
    assert set(stats.stages_p95_ms) == {
        "queue_wait", "preprocess", "inference", "postprocess", "tracking", "rules",
    }  # fmt: skip


def test_window_rejects_non_positive_lengths_and_capacity() -> None:
    with pytest.raises(ValueError, match="positive"):
        TraceRingBuffer().window(1, 0)
    with pytest.raises(ValueError, match="positive"):
        TraceRingBuffer(0)


def test_concurrent_writers_lose_nothing() -> None:
    ring = TraceRingBuffer(capacity=100_000)

    def write(offset: int) -> None:
        for i in range(5_000):
            ring.record(trace(offset + i, 1 + i))

    threads = [threading.Thread(target=write, args=(k * 10_000,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert ring.total_recorded == 20_000
    assert ring.table().shape[0] == 20_000
