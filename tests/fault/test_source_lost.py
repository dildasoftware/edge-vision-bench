"""Source disconnects: RECONNECTING -> RUNNING, SOURCE_LOST then SOURCE_RECOVERED (REQ-REL-001)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import rtsp_server
from pipeline_helpers import PipelineHarness, ScriptedSource, config

from edgevision.domain.events import EventKind
from edgevision.domain.health import HealthState

_NS_PER_S = 1e9


def _wait_until(predicate: object, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():  # type: ignore[operator]
            return True
        time.sleep(0.02)
    return False


@pytest.mark.req("REQ-REL-001")
def test_lost_source_reconnects_and_reports_both_events_in_order() -> None:
    source = ScriptedSource(lose_at=[30], open_failures=3, fps=100.0, paced=True)
    harness = PipelineHarness(config("source.mode=live"), lambda: source)
    with harness:
        assert _wait_until(lambda: harness.runtime.snapshot().frames_processed > 60, 10)
    kinds = harness.kinds()
    assert kinds.index("source_lost") < kinds.index("source_recovered")
    assert kinds.count("source_lost") == 1
    assert kinds.count("source_recovered") == 1
    recovered = next(e for e in harness.events.events() if e.kind is EventKind.SOURCE_RECOVERED)
    assert recovered.data["attempts"] == 3
    assert float(recovered.data["downtime_ms"]) > 0
    states = [t.new for t in harness.runtime.health.history()]
    assert states[:3] == [HealthState.RUNNING, HealthState.RECONNECTING, HealthState.RUNNING]
    ids = [t.frame_id for t in harness.traces.traces()]
    assert ids == sorted(ids)
    assert len(set(ids)) == len(ids)
    assert harness.runtime.snapshot().reconnects == 1


def test_unreachable_live_source_at_start_waits_in_reconnecting() -> None:
    source = ScriptedSource(fps=100.0, paced=True)
    source._pending_failures = 4  # unreachable for the first four attempts
    harness = PipelineHarness(config("source.mode=live"), lambda: source)
    with harness:
        assert _wait_until(lambda: harness.runtime.snapshot().frames_processed > 5, 10)
    states = [t.new for t in harness.runtime.health.history()]
    assert states[0] is HealthState.RECONNECTING
    assert HealthState.RUNNING in states
    assert harness.kinds()[:2] == ["source_lost", "source_recovered"]


def test_reconnect_limit_fails_a_benchmark_run() -> None:
    source = ScriptedSource(lose_at=[5], open_failures=100, fps=100.0, paced=True)
    harness = PipelineHarness(config("source.mode=live", "source.max_reconnects=2"), lambda: source)
    with harness:
        assert harness.runtime.wait(timeout=10)
    assert harness.runtime.health.state is HealthState.FAILED
    assert "reconnect limit" in (harness.runtime.health.failure or "")


@pytest.mark.rtsp
@pytest.mark.req("REQ-REL-001")
@pytest.mark.skipif(not rtsp_server.available(), reason="needs MediaMTX and ffmpeg")
def test_real_mediamtx_restart_recovers_within_10_seconds(tmp_path: Path) -> None:
    from edgevision.bootstrap import build_runtime

    server = rtsp_server.RtspTestServer(tmp_path)
    server.start()
    try:
        cfg = config(
            f"source.uri={server.url}",
            "source.read_timeout_s=2",
            "source.open_timeout_s=2",
            f"telemetry.events_jsonl={tmp_path / 'events.jsonl'}",
            "detector.fake_latency_ms=20",
            "source.reconnect_base_s=0.5",
            "source.reconnect_cap_s=8",
        )
        runtime = build_runtime(cfg)
        runtime.start()
        try:
            assert _wait_until(lambda: runtime.snapshot().frames_processed > 30, 20)
            server.stop_server()
            assert _wait_until(lambda: runtime.health.state is HealthState.RECONNECTING, 10)
            time.sleep(2)
            server.start_server()
            server.start_publisher()
            back = time.monotonic()
            assert _wait_until(lambda: runtime.health.state is HealthState.RUNNING, 15)
            recovery_s = time.monotonic() - back
        finally:
            runtime.stop()
        events = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
        kinds = [e["kind"] for e in events]
        print(f"\n[rtsp] recovered {recovery_s:.1f} s after MediaMTX came back; events {kinds}")
        assert kinds == ["source_lost", "source_recovered"]
        assert recovery_s <= 10
    finally:
        server.stop()
