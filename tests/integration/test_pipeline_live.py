"""Live mode: the capacity-1 slot keeps frame age bounded by dropping frames (REQ-PERF-001).

30 FPS source, 50 ms detector -> inference can take at most 20 FPS, so about 1 - 20/30 = 33 % of
the frames must be dropped, and a processed frame is never older than about one source period
plus one inference period (33 + 50 ms). The requirement is p99 frame age <= 2 x inference period.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from pipeline_helpers import PipelineHarness, config

from edgevision.adapters.detectors.fake_detector import FakeDetector
from edgevision.adapters.sources.synthetic_source import SyntheticSource

SOURCE_FPS = 30.0
INFER_MS = 50.0
RUN_S = 5.0


@pytest.mark.req("REQ-PERF-001")
def test_drop_rate_and_frame_age_with_a_slow_detector() -> None:
    harness = PipelineHarness(
        config("source.mode=live"),
        lambda: SyntheticSource(width=64, height=48, fps=SOURCE_FPS, paced=True),
        lambda: FakeDetector(latency_ms=INFER_MS),
    )
    with harness:
        time.sleep(RUN_S)
        stats = harness.runtime.channel.stats()
    traces = harness.traces.traces()[5:]  # skip start-up
    drop_rate = stats.drops / stats.puts
    age_ms = np.array([t.durations_ms()["detect_e2e"] for t in traces])
    p99 = float(np.percentile(age_ms, 99))
    print(
        f"\n[live] drop rate {drop_rate:.1%}, "
        f"frame age p50 {np.median(age_ms):.1f} p99 {p99:.1f} ms"
    )
    assert drop_rate == pytest.approx(1 - (1000 / INFER_MS) / SOURCE_FPS, abs=0.05)
    assert p99 <= 2 * INFER_MS
    # Each trace carries the drops just before it; together they account for (almost) all drops.
    reported = sum(t.dropped_before for t in harness.traces.traces())
    assert reported <= harness.runtime.channel.stats().drops
    assert reported >= stats.drops - 2


def test_snapshot_reports_live_rates() -> None:
    harness = PipelineHarness(
        config("source.mode=live"),
        lambda: SyntheticSource(width=64, height=48, fps=SOURCE_FPS, paced=True),
        lambda: FakeDetector(latency_ms=INFER_MS),
    )
    with harness:
        time.sleep(2.5)
        snap = harness.runtime.snapshot()
    assert snap.state.value == "running"
    assert snap.fps == pytest.approx(20, abs=3)
    assert snap.e2e_p99_ms is not None
    assert snap.e2e_p99_ms <= 2 * INFER_MS
    assert snap.stages_p95_ms["inference"] == pytest.approx(INFER_MS, abs=10)
    assert snap.provider == "FakeExecutionProvider"
