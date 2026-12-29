"""What the measurement itself costs (plan S4: an empty interval should cost < 5 us [Hedef]).

* ``empty_interval``: two back-to-back ``Clock.now_ns()`` calls, i.e. the smallest interval the
  pipeline can report. Its distribution is the resolution plus the overhead of one stamp.
* ``stamp``: one ``trace.<field> = clock.now_ns()``, as the inference worker does seven times per
  frame.
* ``ring_record`` and ``forensics_offer``: the per-frame bookkeeping after the last stamp, on the
  common path (a frame that is not among the K slowest).

Used by `scripts/measure_overhead.py` and by a unit test with a loose bound.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from edgevision.core.clock import MonotonicClock
from edgevision.domain.frame import STAMP_FIELDS, FrameTrace
from edgevision.telemetry.forensics import TailForensics
from edgevision.telemetry.trace_buffer import TraceRingBuffer


@dataclass(frozen=True, slots=True)
class CostSummary:
    name: str
    samples: int
    p50_us: float
    p99_us: float
    max_us: float
    mean_us: float

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def _summary(name: str, samples_ns: np.ndarray) -> CostSummary:
    us = samples_ns.astype(np.float64) / 1000.0
    return CostSummary(
        name=name,
        samples=int(us.size),
        p50_us=float(np.percentile(us, 50)),
        p99_us=float(np.percentile(us, 99)),
        max_us=float(us.max()),
        mean_us=float(us.mean()),
    )


def empty_interval(n: int = 200_000) -> CostSummary:
    now = MonotonicClock().now_ns
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        a = now()
        b = now()
        out[i] = b - a
    return _summary("empty_interval", out)


def _timed_batches(name: str, op: Callable[[], object], n: int, batch: int) -> CostSummary:
    """Time `batch` calls at once and divide, so timer overhead does not dominate."""
    timer = time.perf_counter_ns
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        start = timer()
        for _ in range(batch):
            op()
        out[i] = (timer() - start) // batch
    return _summary(name, out)


def _complete_trace(frame_id: int, clock: MonotonicClock) -> FrameTrace:
    trace = FrameTrace(frame_id=frame_id)
    for name in STAMP_FIELDS:
        setattr(trace, name, clock.now_ns())
    return trace


def stamp(n: int = 20_000, batch: int = 50) -> CostSummary:
    clock = MonotonicClock()
    trace = FrameTrace(frame_id=0)

    def op() -> None:
        trace.t_pre_done = clock.now_ns()

    return _timed_batches("stamp", op, n, batch)


def ring_record(n: int = 20_000, batch: int = 50) -> CostSummary:
    clock = MonotonicClock()
    ring = TraceRingBuffer(1000)
    trace = _complete_trace(0, clock)
    return _timed_batches("ring_record", lambda: ring.record(trace), n, batch)


def forensics_offer_fast_path(n: int = 20_000, batch: int = 50) -> CostSummary:
    clock = MonotonicClock()
    forensics = TailForensics(k=20)
    slow = FrameTrace(frame_id=0, t_capture=1, t_dequeue=1)
    for name in STAMP_FIELDS[2:]:
        setattr(slow, name, 10**12)  # very slow frames fill the top K
    for i in range(20):
        slow.frame_id = i
        forensics.offer(slow)
    fast = _complete_trace(100, clock)  # microseconds end to end: never enters the top K
    return _timed_batches("forensics_offer_fast_path", lambda: forensics.offer(fast), n, batch)


def measure_all(scale: float = 1.0) -> list[CostSummary]:
    n = max(int(20_000 * scale), 100)
    return [
        empty_interval(max(int(200_000 * scale), 1000)),
        stamp(n),
        ring_record(n),
        forensics_offer_fast_path(n),
    ]
