"""Offline mode end to end: every frame is processed and fully stamped (REQ-OBS-001)."""

from __future__ import annotations

import numpy as np
import pytest
from pipeline_helpers import PipelineHarness, config

from edgevision.adapters.detectors.fake_detector import FakeDetector
from edgevision.adapters.sources.synthetic_source import SyntheticSource
from edgevision.domain.frame import STAMP_FIELDS
from edgevision.domain.health import HealthState


@pytest.mark.req("REQ-OBS-001")
def test_300_frames_give_300_complete_monotonic_traces_and_no_drops() -> None:
    cfg = config("source.mode=offline")
    harness = PipelineHarness(
        cfg,
        lambda: SyntheticSource(width=64, height=48, n_frames=300, seed=1),
        lambda: FakeDetector(latency_ms=0.5),
    )
    with harness:
        assert harness.runtime.wait(timeout=30), "offline run did not finish"
    traces = harness.traces.traces()
    assert [t.frame_id for t in traces] == list(range(300))
    assert all(t.is_complete() for t in traces)
    assert all(t.is_monotonic() for t in traces)
    assert sum(t.dropped_before for t in traces) == 0
    assert harness.runtime.channel.stats().drops == 0
    assert harness.runtime.health.state is HealthState.STOPPED
    assert len(STAMP_FIELDS) == 7

    snap = harness.runtime.snapshot()
    assert snap.frames_processed == 300
    assert snap.frames_captured == 300
    assert snap.drop_rate == 0.0


def test_offline_stage_durations_reflect_the_detector_latency() -> None:
    cfg = config("source.mode=offline")
    harness = PipelineHarness(
        cfg,
        lambda: SyntheticSource(width=64, height=48, n_frames=40),
        lambda: FakeDetector(latency_ms=10),
    )
    with harness:
        assert harness.runtime.wait(timeout=30)
    inference_ms = np.array([t.durations_ms()["inference"] for t in harness.traces.traces()])
    assert np.median(inference_ms) == pytest.approx(10, abs=3)
    states = [step.new for step in harness.runtime.health.history()]
    assert states == [HealthState.RUNNING, HealthState.STOPPING, HealthState.STOPPED]
