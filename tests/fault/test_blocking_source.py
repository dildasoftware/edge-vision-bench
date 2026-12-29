"""A read call that never returns: the supervisor starts a new capture worker (plan S3)."""

from __future__ import annotations

import threading
import time

from pipeline_helpers import PipelineHarness, ScriptedSource, config

from edgevision.domain.events import EventKind
from edgevision.domain.health import HealthState


def test_supervisor_replaces_a_stuck_capture_worker_and_the_pipeline_continues() -> None:
    release = threading.Event()
    made: list[ScriptedSource] = []

    def factory() -> ScriptedSource:
        # The first source blocks forever at frame 20; replacements work normally.
        source = ScriptedSource(
            block_at=20 if not made else None, release=release, fps=100.0, paced=True
        )
        made.append(source)
        return source

    cfg = config("source.mode=live", "source.read_timeout_s=0.2", "source.open_timeout_s=0.2")
    harness = PipelineHarness(cfg, factory)
    try:
        with harness:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and harness.runtime.snapshot().frames_processed < 60:
                time.sleep(0.05)
            snap = harness.runtime.snapshot()
            state = harness.runtime.health.state
    finally:
        release.set()  # let the abandoned thread end

    assert snap.frames_processed >= 60, "pipeline did not continue after the stuck read"
    assert snap.stuck_threads == 1
    assert len(made) == 2
    assert state is HealthState.RUNNING
    events = harness.events.events()
    kinds = [e.kind for e in events]
    assert kinds.index(EventKind.SOURCE_LOST) < kinds.index(EventKind.WORKER_RESTARTED)
    assert kinds.index(EventKind.WORKER_RESTARTED) < kinds.index(EventKind.SOURCE_RECOVERED)
    lost = next(e for e in events if e.kind is EventKind.SOURCE_LOST)
    assert "stuck" in str(lost.data["reason"])
    ids = [t.frame_id for t in harness.traces.traces()]
    assert len(set(ids)) == len(ids), "frame ids must stay unique across the replacement"
    assert ids == sorted(ids)
