"""Worker base class, unbounded queue, capture and inference workers, health tracker."""

from __future__ import annotations

import threading
import time
from itertools import pairwise

import pytest
from pipeline_helpers import ScriptedSource

from edgevision.adapters.detectors.fake_detector import FakeDetector
from edgevision.adapters.sinks.memory_sinks import InMemoryEventSink, InMemoryTraceSink
from edgevision.adapters.sources.synthetic_source import SyntheticSource
from edgevision.core.clock import MonotonicClock
from edgevision.domain.events import EventKind
from edgevision.domain.frame import Frame
from edgevision.domain.health import HealthState
from edgevision.pipeline.backoff import ExponentialBackoff
from edgevision.pipeline.capture_worker import CaptureWorker
from edgevision.pipeline.inference_worker import InferenceResult, InferenceWorker
from edgevision.pipeline.latest_slot import LatestSlot, SlotClosedError
from edgevision.pipeline.supervisor import HealthTracker
from edgevision.pipeline.unbounded_queue import UnboundedQueue
from edgevision.pipeline.worker import FatalWorkerError, Worker


class _Counter(Worker):
    def __init__(
        self, fail_at: int | None = None, fatal: bool = False, stop_fail: bool = False
    ) -> None:
        super().__init__("counter")
        self.count = 0
        self._fail_at = fail_at
        self._fatal = fatal
        self._stop_fail = stop_fail

    def step(self) -> None:
        self.count += 1
        if self.count == self._fail_at:
            raise (FatalWorkerError if self._fatal else ValueError)("boom")
        if self.count == 50:
            self.finish()
        self.wait(0.001)

    def on_stop(self) -> None:
        if self._stop_fail:
            raise OSError("close failed")


def test_worker_runs_until_finished_and_heartbeats() -> None:
    worker = _Counter()
    worker.start()
    assert worker.join(5)
    assert worker.finished
    assert worker.steps == 50
    assert worker.crash is None
    assert not worker.alive
    assert worker.heartbeat_ns > 0
    with pytest.raises(RuntimeError, match="already started"):
        worker.start()


@pytest.mark.parametrize("fatal", [False, True])
def test_worker_crash_is_recorded_not_raised(fatal: bool) -> None:
    worker = _Counter(fail_at=3, fatal=fatal)
    worker.start()
    assert worker.join(5)
    assert worker.crash is not None
    assert worker.crash.fatal is fatal
    assert "boom" in worker.crash.error


def test_a_failing_on_stop_is_recorded() -> None:
    worker = _Counter(stop_fail=True)
    worker.start()
    worker.join(5)
    assert worker.crash is not None
    assert "close failed" in worker.crash.error


def test_unstarted_worker_joins_immediately_and_stop_is_idempotent() -> None:
    worker = _Counter()
    assert worker.join(0)
    worker.stop()
    worker.stop()
    assert worker.stopping


def test_unbounded_queue_is_fifo_and_never_drops() -> None:
    queue: UnboundedQueue[int] = UnboundedQueue()
    for i in range(10):
        assert queue.put(i) is False
    assert queue.put_blocking(10, timeout=0) is True
    assert queue.depth == 11
    assert queue.max_depth == 11
    assert [queue.get(0)[0] for _ in range(11)] == list(range(11))  # type: ignore[index]
    assert queue.get(0.01) is None
    stats = queue.stats()
    assert (stats.puts, stats.gets, stats.drops, stats.pending) == (11, 11, 0, False)
    queue.put(1)
    queue.close()
    assert queue.closed
    assert queue.get(0) == (1, 0)  # drains after close
    with pytest.raises(SlotClosedError):
        queue.put(2)


def _capture(
    source: SyntheticSource, slot: LatestSlot[Frame], live: bool, **kw: object
) -> CaptureWorker:
    return CaptureWorker(
        source,
        slot,
        live=live,
        events=kw.pop("events", InMemoryEventSink()),  # type: ignore[arg-type]
        backoff=ExponentialBackoff(base_s=0.01, cap_s=0.02),
        **kw,  # type: ignore[arg-type]
    )


def test_offline_capture_blocks_instead_of_dropping_and_closes_at_the_end() -> None:
    slot: LatestSlot[Frame] = LatestSlot()
    worker = _capture(SyntheticSource(width=32, height=32, n_frames=20), slot, live=False)
    worker.start()
    got = []
    while (item := slot.get(2)) is not None:
        got.append(item[0].frame_id)
        time.sleep(0.002)
    assert got == list(range(20))
    assert worker.join(5)
    assert slot.closed
    assert slot.stats().drops == 0


def test_capture_renumbers_frames_after_an_offset() -> None:
    slot: LatestSlot[Frame] = LatestSlot()
    worker = _capture(
        SyntheticSource(width=32, height=32, n_frames=3), slot, live=False, id_offset=100
    )
    worker.start()
    ids = []
    while (item := slot.get(2)) is not None:
        ids.append(item[0].frame_id)
        assert item[0].trace.frame_id == item[0].frame_id
    assert ids == [100, 101, 102]


def test_capture_declares_a_silent_source_lost_after_the_read_timeout() -> None:
    class Silent(SyntheticSource):
        def read(self) -> Frame | None:
            return None

    events = InMemoryEventSink()
    slot: LatestSlot[Frame] = LatestSlot()
    worker = _capture(
        Silent(width=32, height=32), slot, live=True, events=events, read_timeout_s=0.05
    )
    worker.start()
    time.sleep(0.3)
    worker.stop()
    worker.join(2)
    assert [e.kind for e in events.events()][:1] == [EventKind.SOURCE_LOST]
    assert "no frame" in str(events.events()[0].data["reason"])


def test_capture_stops_when_the_slot_is_closed() -> None:
    slot: LatestSlot[Frame] = LatestSlot()
    slot.close()
    worker = _capture(SyntheticSource(width=32, height=32), slot, live=True)
    worker.start()
    assert worker.join(2)
    assert worker.crash is None


def test_capture_rejects_bad_timeouts() -> None:
    with pytest.raises(ValueError, match="positive"):
        _capture(SyntheticSource(), LatestSlot(), live=True, read_timeout_s=0)


def test_inference_worker_forwards_results_and_finishes_after_drain() -> None:
    inp: LatestSlot[Frame] = LatestSlot()
    out: LatestSlot[InferenceResult] = LatestSlot()
    traces = InMemoryTraceSink()
    worker = InferenceWorker(
        FakeDetector(), inp, traces=traces, events=InMemoryEventSink(), out=out, get_timeout_s=0.05
    )
    worker.start()
    source = SyntheticSource(width=32, height=32)
    source.open()
    frame = source.read()
    assert frame is not None
    inp.put(frame)
    result = out.get(2)
    assert result is not None
    assert result[0].frame is frame
    assert result[0].tracks is None
    inp.close()
    assert worker.join(2)
    assert worker.finished
    assert traces.traces()[0].is_complete()


def test_inference_without_factory_fails_fatally_after_consecutive_errors() -> None:
    inp: LatestSlot[Frame] = LatestSlot()
    worker = InferenceWorker(
        FakeDetector(fail_at=range(100)),
        inp,
        traces=InMemoryTraceSink(),
        events=InMemoryEventSink(),
        max_consecutive_errors=2,
        get_timeout_s=0.05,
    )
    worker.start()
    source = ScriptedSource()
    source.open()
    for _ in range(3):
        inp.put_blocking(source.read(), 1)  # type: ignore[arg-type]
    assert worker.join(3)
    assert worker.crash is not None
    assert worker.crash.fatal
    with pytest.raises(ValueError, match="limits"):
        InferenceWorker(
            FakeDetector(),
            inp,
            traces=InMemoryTraceSink(),
            events=InMemoryEventSink(),
            get_timeout_s=0,
        )


def test_health_tracker_allows_only_the_planned_transitions() -> None:
    health = HealthTracker(MonotonicClock())
    assert health.state is HealthState.STARTING
    assert not health.transition(HealthState.DEGRADED)  # not allowed from STARTING
    assert health.transition(HealthState.RUNNING, "first frame")
    assert not health.transition(HealthState.RUNNING)  # no-op
    assert health.transition(HealthState.DEGRADED, "cpu_fallback")
    assert health.transition(HealthState.RECONNECTING)
    assert not health.transition(HealthState.DEGRADED)  # must pass through RUNNING
    assert health.transition(HealthState.FAILED, "gave up")
    assert health.failure == "gave up"
    assert not health.transition(HealthState.RUNNING)  # terminal
    assert [t.new for t in health.history()] == [
        HealthState.RUNNING, HealthState.DEGRADED, HealthState.RECONNECTING, HealthState.FAILED,
    ]  # fmt: skip
    health.set_reasons({"budget"})
    assert health.reasons == frozenset({"budget"})


def test_health_tracker_is_thread_safe() -> None:
    health = HealthTracker(MonotonicClock())
    barrier = threading.Barrier(8)

    def flip() -> None:
        barrier.wait()
        for _ in range(200):
            health.transition(HealthState.RUNNING)
            health.transition(HealthState.RECONNECTING)

    threads = [threading.Thread(target=flip) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    history = health.history()
    assert all(step.old is not step.new for step in history)
    assert all(a.new is b.old for a, b in pairwise(history))  # no lost or interleaved update
