"""How busy were the other programs during a run? (benchmark validity check)

A benchmark run is only valid on an otherwise idle machine. `LoadMeter` compares the CPU time
used by the whole system with the CPU time used by this process over the same wall-clock span:

    other_load = (system busy CPU time - this process's CPU time) / (wall time x logical CPUs)

0.0 means nothing else ran; 0.25 means other programs kept a quarter of all logical CPUs busy.
A run above `OTHER_LOAD_LIMIT` is flagged in the report (it was the cause of an 8x slowdown on
the target laptop on 30 Dec 2026, when the same model took 195 ms instead of 24 ms).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import psutil

OTHER_LOAD_LIMIT = 0.10


def _busy(times: object) -> float:
    total = float(sum(times))  # type: ignore[call-overload]
    idle = float(getattr(times, "idle", 0.0)) + float(getattr(times, "iowait", 0.0))
    return total - idle


def _own(process: psutil.Process) -> float:
    t = process.cpu_times()
    return float(t.user + t.system)


@dataclass(slots=True)
class LoadMeter:
    """Use as a context manager around the measured span; read `other_load` afterwards."""

    process: psutil.Process = field(default_factory=psutil.Process)
    other_load: float | None = None
    _start: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __enter__(self) -> LoadMeter:
        self._start = (time.perf_counter(), _busy(psutil.cpu_times()), _own(self.process))
        return self

    def __exit__(self, *exc: object) -> None:
        wall = time.perf_counter() - self._start[0]
        busy = _busy(psutil.cpu_times()) - self._start[1]
        own = _own(self.process) - self._start[2]
        cpus = psutil.cpu_count(logical=True) or 1
        if wall > 0:
            # Clamp: per-CPU counters tick at a coarse rate, so tiny negatives are noise.
            self.other_load = round(min(max((busy - own) / (wall * cpus), 0.0), 1.0), 4)
