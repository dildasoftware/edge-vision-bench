"""Tail forensics: the K slowest frames and their dominant stage (REQ-OBS-002)."""

from __future__ import annotations

import base64
import threading

import cv2
import numpy as np
import pytest

from edgevision.domain.frame import STAMP_FIELDS, FrameTrace
from edgevision.telemetry.forensics import TailForensics

MS = 1_000_000


def trace(
    frame_id: int, stages_ms: list[float], t0: int = 10**9, detections: int = 0
) -> FrameTrace:
    """A complete trace whose six stages last `stages_ms` (queue_wait first)."""
    assert len(stages_ms) == len(STAMP_FIELDS) - 1
    t = FrameTrace(frame_id=frame_id, n_detections=detections)
    now = t0
    t.t_capture = now
    for name, ms in zip(STAMP_FIELDS[1:], stages_ms, strict=True):
        now += round(ms * MS)
        setattr(t, name, now)
    return t


def stages(inference: float, queue: float = 0.5, post: float = 0.5) -> list[float]:
    return [queue, 1.0, inference, post, 0.0, 0.0]


def test_keeps_the_k_slowest_sorted_slowest_first() -> None:
    forensics = TailForensics(k=3)
    for i, inference in enumerate([5, 50, 10, 300, 20, 7, 40]):
        forensics.offer(trace(i, stages(inference)))
    entries = forensics.entries()
    assert [e.frame_id for e in entries] == [3, 1, 6]
    assert entries[0].e2e_ms == pytest.approx(302.0)
    assert forensics.offered == 7


def test_fast_frames_take_the_cheap_path() -> None:
    forensics = TailForensics(k=2)
    assert forensics.offer(trace(0, stages(100)))
    assert forensics.offer(trace(1, stages(90)))
    assert not forensics.offer(trace(2, stages(5)))  # not slower than the slowest two


def test_dominant_stage_and_share() -> None:
    forensics = TailForensics(k=5)
    forensics.offer(trace(7, stages(inference=2, post=80), detections=143))
    (entry,) = forensics.entries()
    assert entry.dominant_stage == "postprocess"
    assert entry.dominant_share == pytest.approx(80 / 83.5)
    assert entry.blocked_by is None
    assert entry.summary(1) == "#1: frame 7, 83.5 ms, 96 % postprocess, 143 detections"


def test_queue_wait_names_the_frame_whose_processing_it_waited_for() -> None:
    forensics = TailForensics(k=5)
    t0 = 10**9
    # Frame 20 is processed from t0 to t0 + 300 ms; frame 21 waits from t0 + 1 ms;
    # frame 22 waits from t0 + 2 ms and also behind 21's short processing.
    forensics.offer(trace(20, [0.0, 1.0, 298.0, 1.0, 0.0, 0.0], t0=t0))
    forensics.offer(trace(21, [299.0, 0.5, 1.0, 0.5, 0.0, 0.0], t0=t0 + 1 * MS))
    forensics.offer(trace(22, [300.0, 0.5, 1.0, 0.5, 0.0, 0.0], t0=t0 + 2 * MS))
    by_id = {e.frame_id: e for e in forensics.entries()}
    assert by_id[21].dominant_stage == "queue_wait"
    assert by_id[21].blocked_by == 20
    assert by_id[22].blocked_by == 20  # not 21, which only overlapped ~2 ms of the wait
    assert "waiting behind frame 20" in by_id[22].summary(1)
    assert by_id[20].blocked_by is None


def test_incomplete_traces_are_ignored() -> None:
    forensics = TailForensics()
    assert not forensics.offer(FrameTrace(frame_id=1, t_capture=5))
    assert forensics.entries() == []


def test_thumbnails_are_small_and_survive_the_json_report() -> None:
    forensics = TailForensics(k=2, thumb_width=40)
    big = np.zeros((720, 1280, 3), np.uint8)
    big[:, :640] = 255
    forensics.offer(trace(1, stages(100)), big)
    small = np.full((10, 20, 3), 7, np.uint8)
    forensics.offer(trace(2, stages(90)), small)
    first, second = forensics.entries()
    assert first.thumbnail is not None
    assert first.thumbnail.shape == (22, 40, 3)
    assert second.thumbnail is not None
    assert second.thumbnail.shape == small.shape
    assert second.thumbnail is not small  # a copy, not a reference to the frame
    report = forensics.report()
    jpeg = base64.b64decode(report["frames"][0]["thumbnail_jpeg_base64"])
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape == (22, 40, 3)
    assert "thumbnail_jpeg_base64" not in forensics.report(thumbnails=False)["frames"][0]


def test_report_counts_dominant_stages_and_lists_lines() -> None:
    forensics = TailForensics(k=4)
    forensics.offer(trace(0, stages(100)))
    forensics.offer(trace(1, stages(2, queue=200)))
    forensics.offer(trace(2, stages(50)))
    report = forensics.report(thumbnails=False)
    assert report["dominant_stage_counts"] == {"inference": 2, "queue_wait": 1}
    assert report["lines"][0].startswith("#1: frame 1, 203.5 ms")
    assert report["frames_seen"] == 3


def test_context_provider_is_recorded_and_its_failures_ignored() -> None:
    forensics = TailForensics(context=lambda: {"rss_mb": 123.0})
    forensics.offer(trace(0, stages(10)))
    assert forensics.entries()[0].context == {"rss_mb": 123.0}

    def broken() -> dict[str, float]:
        raise RuntimeError("no sample yet")

    forensics = TailForensics(context=broken)
    forensics.offer(trace(0, stages(10)))
    assert forensics.entries()[0].context == {}


def test_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError, match="positive"):
        TailForensics(k=0)


def test_concurrent_offers_keep_exactly_k() -> None:
    forensics = TailForensics(k=20)

    def offer(offset: int) -> None:
        for i in range(2000):
            forensics.offer(trace(offset + i, stages(float((offset + i) % 997))))

    threads = [threading.Thread(target=offer, args=(k * 10_000,)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    entries = forensics.entries()
    assert len(entries) == 20
    values = [e.e2e_ms for e in entries]
    assert values == sorted(values, reverse=True)
    assert values[0] == pytest.approx(996 + 2)
