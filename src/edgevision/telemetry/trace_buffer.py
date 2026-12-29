"""Ring buffer of recent frame traces for live percentiles (plan §2.3, REQ-OBS-001).

`record` copies the trace's stamps into a fixed-size table under a lock (O(1), no allocation
beyond one tuple), so the inference thread never waits on readers. Readers get NumPy copies.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from edgevision.domain.frame import STAGES, STAMP_FIELDS, UNSET, FrameTrace
from edgevision.telemetry.stats import LatencySummary, summarize

#: Column order of `TraceRingBuffer.table()`.
COLUMNS: tuple[str, ...] = (
    "frame_id",
    *STAMP_FIELDS,
    "n_detections",
    "n_tracks",
    "dropped_before",
)
_T_CAPTURE = COLUMNS.index("t_capture")
_T_DONE = COLUMNS.index("t_rules_done")
_NS_PER_MS = 1_000_000.0
_NS_PER_S = 1_000_000_000


@dataclass(frozen=True, slots=True)
class WindowStats:
    """Summary of the traces whose last stamp falls inside a time window."""

    frames: int
    fps: float
    dropped: int
    detect_e2e: LatencySummary | None
    stages_p95_ms: dict[str, float]


def trace_row(trace: FrameTrace) -> tuple[int, ...]:
    return (
        trace.frame_id,
        *trace.stamps(),
        trace.n_detections,
        trace.n_tracks,
        trace.dropped_before,
    )


class TraceRingBuffer:
    """`TraceSink` keeping the newest `capacity` traces."""

    def __init__(self, capacity: int = 1000) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self._rows: deque[tuple[int, ...]] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._total = 0

    def record(self, trace: FrameTrace) -> None:
        row = trace_row(trace)
        with self._lock:
            self._rows.append(row)
            self._total += 1

    @property
    def total_recorded(self) -> int:
        with self._lock:
            return self._total

    def table(self) -> npt.NDArray[np.int64]:
        """All buffered traces as an int64 array with `COLUMNS`, oldest first."""
        with self._lock:
            rows = list(self._rows)
        if not rows:
            return np.zeros((0, len(COLUMNS)), dtype=np.int64)
        return np.asarray(rows, dtype=np.int64)

    def window(self, now_ns: int, seconds: float) -> WindowStats:
        """Stats over traces completed in ``(now - seconds, now]``."""
        if seconds <= 0:
            raise ValueError("seconds must be positive")
        table = self.table()
        done = table[:, _T_DONE]
        mask = (done != UNSET) & (done > now_ns - round(seconds * _NS_PER_S)) & (done <= now_ns)
        rows = table[mask]
        if rows.shape[0] == 0:
            return WindowStats(0, 0.0, 0, None, {})
        e2e = (rows[:, _T_DONE] - rows[:, _T_CAPTURE]) / _NS_PER_MS
        stages: dict[str, float] = {}
        for index, stage in enumerate(STAGES):
            start = rows[:, _T_CAPTURE + index]
            end = rows[:, _T_CAPTURE + index + 1]
            valid = (start != UNSET) & (end != UNSET)
            if valid.any():
                stages[stage] = float(np.percentile((end[valid] - start[valid]) / _NS_PER_MS, 95))
        return WindowStats(
            frames=int(rows.shape[0]),
            fps=rows.shape[0] / seconds,
            dropped=int(rows[:, COLUMNS.index("dropped_before")].sum()),
            detect_e2e=summarize(e2e),
            stages_p95_ms=stages,
        )
