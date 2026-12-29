"""An injected 300 ms stall is found and explained by the tail forensics (REQ-OBS-002)."""

from __future__ import annotations

import time

import pytest
from pipeline_helpers import PipelineHarness, ScriptedSource, config

from edgevision.adapters.detectors.fake_detector import FakeDetector
from edgevision.adapters.sources.synthetic_source import SyntheticSource

STALL_CALL = 40
STALL_MS = 300.0


def _latencies(n: int, stall_at: int) -> list[float]:
    return [STALL_MS if i == stall_at else 2.0 for i in range(n)]


@pytest.mark.req("REQ-OBS-002")
def test_live_stall_is_first_with_inference_as_the_dominant_stage() -> None:
    harness = PipelineHarness(
        config("source.mode=live"),
        lambda: ScriptedSource(fps=100.0, paced=True),
        lambda: FakeDetector(latency_ms=_latencies(1000, STALL_CALL)),
    )
    with harness:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and harness.runtime.snapshot().frames_processed < 100:
            time.sleep(0.05)
    stalled = max(harness.traces.traces(), key=lambda t: t.durations_ms()["inference"])
    first = harness.forensics.entries()[0]
    print(f"\n[stall] {first.summary(1)}")
    assert first.frame_id == stalled.frame_id
    assert first.dominant_stage == "inference"
    assert first.dominant_share > 0.9
    assert first.e2e_ms >= STALL_MS
    assert len(harness.forensics.entries()) == 20


def test_offline_stall_is_inherited_by_queued_frames_which_point_back_to_it() -> None:
    harness = PipelineHarness(
        config("source.mode=offline"),
        lambda: SyntheticSource(width=64, height=48, n_frames=80),
        lambda: FakeDetector(latency_ms=_latencies(80, STALL_CALL)),
    )
    with harness:
        assert harness.runtime.wait(timeout=20)
    top = {e.frame_id: e for e in harness.forensics.entries()[:3]}
    # The culprit plus the two frames queued behind it (one in the slot, one held by capture).
    assert set(top) == {STALL_CALL, STALL_CALL + 1, STALL_CALL + 2}
    assert top[STALL_CALL].dominant_stage == "inference"
    for victim in (STALL_CALL + 1, STALL_CALL + 2):
        assert top[victim].dominant_stage == "queue_wait"
        assert top[victim].blocked_by == STALL_CALL
