"""Frame errors, detector rebuilds and worker crashes (plan §2.2 failure table)."""

from __future__ import annotations

import time

from pipeline_helpers import PipelineHarness, ScriptedSource, config

from edgevision.adapters.detectors.fake_detector import FakeDetector
from edgevision.adapters.sources.synthetic_source import SyntheticSource
from edgevision.domain.detections import Detections
from edgevision.domain.events import EventKind
from edgevision.domain.health import HealthState


def _offline_source(n: int = 50) -> SyntheticSource:
    return SyntheticSource(width=64, height=48, n_frames=n)


def test_isolated_frame_errors_skip_frames_without_restarts() -> None:
    harness = PipelineHarness(
        config("source.mode=offline"), _offline_source, lambda: FakeDetector(fail_at=[3, 10, 11])
    )
    with harness:
        assert harness.runtime.wait(timeout=20)
    assert len(harness.traces.traces()) == 47
    assert harness.runtime.snapshot().frame_errors == 3
    assert EventKind.WORKER_RESTARTED.value not in harness.kinds()
    assert harness.runtime.health.state is HealthState.STOPPED


def test_five_consecutive_errors_rebuild_the_detector() -> None:
    built: list[FakeDetector] = []

    def factory() -> FakeDetector:
        detector = FakeDetector(fail_at=range(10, 15)) if not built else FakeDetector()
        built.append(detector)
        return detector

    harness = PipelineHarness(config("source.mode=offline"), _offline_source, factory)
    with harness:
        assert harness.runtime.wait(timeout=20)
    restarts = [e for e in harness.events.events() if e.kind is EventKind.WORKER_RESTARTED]
    assert [e.data["action"] for e in restarts] == ["detector_rebuilt"]
    assert len(built) == 2
    assert len(harness.traces.traces()) == 45
    assert harness.runtime.health.state is HealthState.STOPPED


def test_failed_rebuild_marks_the_run_failed() -> None:
    calls = {"n": 0}

    def factory() -> FakeDetector:
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("model file disappeared")
        return FakeDetector(fail_at=range(1000))

    harness = PipelineHarness(config("source.mode=offline"), _offline_source, factory)
    with harness:
        assert harness.runtime.wait(timeout=20)
    assert harness.runtime.health.state is HealthState.FAILED
    assert "rebuild failed" in (harness.runtime.health.failure or "")


def test_capture_crash_restarts_the_worker_with_a_new_source() -> None:
    made: list[ScriptedSource] = []

    def factory() -> ScriptedSource:
        source = ScriptedSource(crash_at=[15] if not made else [], fps=100.0, paced=True)
        made.append(source)
        return source

    harness = PipelineHarness(config("source.mode=live"), factory)
    with harness:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and harness.runtime.snapshot().frames_processed < 40:
            time.sleep(0.05)
    restarts = [e for e in harness.events.events() if e.kind is EventKind.WORKER_RESTARTED]
    assert [e.data["worker"] for e in restarts] == ["capture"]
    assert "scripted crash" in str(restarts[0].data["reason"])
    assert len(made) == 2
    ids = [t.frame_id for t in harness.traces.traces()]
    assert len(set(ids)) == len(ids)


def test_repeated_crashes_beyond_the_restart_budget_fail_the_run() -> None:
    def factory() -> ScriptedSource:
        return ScriptedSource(crash_at=[2], fps=100.0, paced=True)

    harness = PipelineHarness(
        config("source.mode=live", "supervisor.max_restarts_per_minute=2"), factory
    )
    with harness:
        assert harness.runtime.wait(timeout=10)
    assert harness.runtime.health.state is HealthState.FAILED
    assert "crashed too often" in (harness.runtime.health.failure or "")
    assert harness.kinds().count("worker_restarted") == 2


class _NoLen:
    """A postprocess result that breaks the worker outside the per-frame error handling."""


def _crashing_detector() -> FakeDetector:
    return FakeDetector(script=lambda i: _NoLen() if i == 5 else Detections.empty())  # type: ignore[arg-type, return-value]


def test_inference_worker_crash_is_restarted_by_the_supervisor() -> None:
    built: list[FakeDetector] = []

    def factory() -> FakeDetector:
        built.append(_crashing_detector() if not built else FakeDetector())
        return built[-1]

    harness = PipelineHarness(
        config("source.mode=live"), lambda: ScriptedSource(fps=100.0, paced=True), factory
    )
    with harness:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and harness.runtime.snapshot().frames_processed < 30:
            time.sleep(0.05)
    restarts = [e for e in harness.events.events() if e.kind is EventKind.WORKER_RESTARTED]
    assert [e.data["worker"] for e in restarts] == ["inference"]
    assert harness.runtime.health.state is HealthState.STOPPED
    assert harness.runtime.snapshot().restarts == 1


def test_inference_restart_that_cannot_load_the_detector_fails_the_run() -> None:
    calls = {"n": 0}

    def factory() -> FakeDetector:
        calls["n"] += 1
        if calls["n"] > 2:  # start-up instance + first worker are fine, the restart is not
            raise RuntimeError("model gone")
        return _crashing_detector()

    harness = PipelineHarness(
        config("source.mode=live"), lambda: ScriptedSource(fps=100.0, paced=True), factory
    )
    with harness:
        assert harness.runtime.wait(timeout=10)
    assert harness.runtime.health.state is HealthState.FAILED
    assert "inference restart failed" in (harness.runtime.health.failure or "")
