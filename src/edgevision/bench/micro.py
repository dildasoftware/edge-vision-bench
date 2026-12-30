"""Model micro-benchmark: only ``session.run`` on a fixed, preprocessed tensor (Experiment B.1).

Protocol (from MLPerf Inference SingleStream, as written in the research report): the first
``warmup_calls`` runs are discarded; a run lasts until it has at least ``min_samples`` samples
*and* ``min_seconds`` seconds. Each run opens a fresh session, so the session-open RSS is
measured too. Samples are wall-clock milliseconds from ``time.perf_counter_ns``.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from edgevision.adapters.detectors.model_registry import verify_model
from edgevision.adapters.detectors.ort_session import ProviderChoice, SessionConfig, build_session
from edgevision.bench.load import LoadMeter

_MB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class MicroRun:
    variant: str
    model: str
    model_sha256: str
    model_bytes: int
    threads: int
    provider: str
    repetition: int
    warmup_calls: int
    seconds: float
    rss_before_open_mb: float
    rss_after_open_mb: float
    rss_after_run_mb: float
    other_load: float | None
    samples_ms: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_micro(
    model_path: Path,
    tensor: np.ndarray,
    *,
    variant: str,
    repetition: int,
    threads: int,
    provider: ProviderChoice = "cpu",
    warmup_calls: int = 50,
    min_samples: int = 1024,
    min_seconds: float = 60.0,
    max_seconds: float = 600.0,
) -> MicroRun:
    entry = verify_model(model_path)
    process = psutil.Process()
    rss_before = process.memory_info().rss / _MB
    session, active = build_session(
        model_path,
        SessionConfig(provider=provider, strict=provider != "auto", intra_op_threads=threads),
    )
    rss_open = process.memory_info().rss / _MB
    feed = {session.get_inputs()[0].name: tensor}
    for _ in range(warmup_calls):
        session.run(None, feed)
    with LoadMeter() as load:
        samples: list[float] = []
        clock = time.perf_counter_ns
        start = clock()
        deadline_min = start + int(min_seconds * 1e9)
        deadline_max = start + int(max_seconds * 1e9)
        while True:
            t0 = clock()
            session.run(None, feed)
            t1 = clock()
            samples.append((t1 - t0) / 1e6)
            if (len(samples) >= min_samples and t1 >= deadline_min) or t1 >= deadline_max:
                break
    seconds = (clock() - start) / 1e9
    rss_run = process.memory_info().rss / _MB
    del session
    return MicroRun(
        variant=variant,
        model=model_path.name,
        model_sha256=entry.sha256,
        model_bytes=entry.size_bytes,
        threads=threads,
        provider=active,
        repetition=repetition,
        warmup_calls=warmup_calls,
        seconds=round(seconds, 3),
        rss_before_open_mb=round(rss_before, 1),
        rss_after_open_mb=round(rss_open, 1),
        rss_after_run_mb=round(rss_run, 1),
        other_load=load.other_load,
        samples_ms=[round(s, 4) for s in samples],
    )
