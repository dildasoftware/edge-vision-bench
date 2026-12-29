"""Frame and FrameTrace invariants (plan §2.1)."""

from __future__ import annotations

import numpy as np
import pytest

from edgevision.domain.frame import DETECT_E2E, STAGES, Frame, FrameTrace

MS = 1_000_000  # nanoseconds per millisecond


def _complete_trace() -> FrameTrace:
    base = 10_000 * MS
    return FrameTrace(
        frame_id=5,
        t_capture=base,
        t_dequeue=base + 2 * MS,
        t_pre_done=base + 3 * MS,
        t_infer_done=base + 13 * MS,
        t_post_done=base + 15 * MS,
        t_track_done=base + 16 * MS,
        t_rules_done=base + 16 * MS + 500_000,
    )


def test_durations_of_a_complete_trace() -> None:
    trace = _complete_trace()
    assert trace.is_complete()
    assert trace.is_monotonic()
    assert trace.durations_ms() == pytest.approx(
        {
            "queue_wait": 2.0,
            "preprocess": 1.0,
            "inference": 10.0,
            "postprocess": 2.0,
            "tracking": 1.0,
            "rules": 0.5,
            DETECT_E2E: 16.5,
        }
    )
    assert set(trace.durations_ms()) == {*STAGES, DETECT_E2E}


def test_unset_stamps_are_left_out_of_durations() -> None:
    trace = FrameTrace(frame_id=0, t_capture=100 * MS, t_dequeue=101 * MS)
    assert not trace.is_complete()
    assert trace.durations_ms() == pytest.approx({"queue_wait": 1.0})


def test_out_of_order_stamps_are_not_monotonic() -> None:
    trace = _complete_trace()
    trace.t_infer_done = trace.t_dequeue - 1
    assert not trace.is_monotonic()


def _image(height: int = 4, width: int = 6) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def test_frame_exposes_capture_time_and_size() -> None:
    frame = Frame(frame_id=3, image=_image(), trace=FrameTrace(frame_id=3, t_capture=42))
    assert (frame.t_capture_ns, frame.height, frame.width) == (42, 4, 6)


@pytest.mark.parametrize(
    ("image", "trace", "error"),
    [
        (np.zeros((4, 6, 3), dtype=np.float32), FrameTrace(0, t_capture=1), TypeError),
        (np.zeros((4, 6), dtype=np.uint8), FrameTrace(0, t_capture=1), ValueError),
        (np.zeros((4, 6, 3), dtype=np.uint8), FrameTrace(1, t_capture=1), ValueError),
        (np.zeros((4, 6, 3), dtype=np.uint8), FrameTrace(0), ValueError),
    ],
)
def test_invalid_frames_are_rejected(
    image: np.ndarray, trace: FrameTrace, error: type[Exception]
) -> None:
    with pytest.raises(error):
        Frame(frame_id=0, image=image, trace=trace)
