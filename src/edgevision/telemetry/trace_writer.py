"""Full per-frame trace log as CSV, for benchmarks (plan §2.3).

The inference thread only formats one line; a background thread writes it. Columns are
`telemetry.trace_buffer.COLUMNS`, stamps in nanoseconds of the monotonic clock.
"""

from __future__ import annotations

from pathlib import Path

from edgevision.domain.frame import FrameTrace
from edgevision.ports.interfaces import TraceSink
from edgevision.telemetry.background_writer import BackgroundLineWriter, WriterStats
from edgevision.telemetry.trace_buffer import COLUMNS, trace_row


class TraceCsvWriter:
    """`TraceSink` that appends one CSV row per completed frame."""

    def __init__(self, path: Path, max_buffered: int = 10_000) -> None:
        self._writer = BackgroundLineWriter(
            Path(path), header=",".join(COLUMNS), max_buffered=max_buffered, name="trace-csv"
        )

    @property
    def path(self) -> Path:
        return self._writer.path

    def record(self, trace: FrameTrace) -> None:
        self._writer.write_line(",".join(str(v) for v in trace_row(trace)))

    def stats(self) -> WriterStats:
        return self._writer.stats()

    def close(self) -> None:
        self._writer.close()


class FanOutTraceSink:
    """Send each trace to several sinks; one failing sink does not affect the others."""

    def __init__(self, *sinks: TraceSink | None) -> None:
        self._sinks = [s for s in sinks if s is not None]

    def record(self, trace: FrameTrace) -> None:
        for sink in self._sinks:
            try:
                sink.record(trace)
            except Exception:
                continue
