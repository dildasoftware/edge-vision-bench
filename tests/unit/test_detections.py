"""Detections, Tracks and PreprocessMeta invariants (plan §2.1)."""

from __future__ import annotations

import numpy as np
import pytest

from edgevision.domain.detections import Detections, PreprocessMeta, Tracks


def test_from_arrays_converts_dtypes_and_freezes_copies() -> None:
    boxes = [[0, 0, 10, 10], [5, 5, 20, 30]]
    dets = Detections.from_arrays(boxes, [0.9, 0.5], [1, 2])
    assert len(dets) == 2
    assert dets.boxes.dtype == np.float32
    assert dets.scores.dtype == np.float32
    assert dets.class_ids.dtype == np.int32
    with pytest.raises(ValueError, match="read-only"):
        dets.boxes[0, 0] = 1.0


def test_empty_detections_and_tracks() -> None:
    assert len(Detections.empty()) == 0
    assert Detections.empty().boxes.shape == (0, 4)
    assert len(Tracks.empty()) == 0


@pytest.mark.parametrize(
    ("boxes", "scores", "class_ids", "error"),
    [
        (np.zeros((1, 4), np.float64), np.ones(1, np.float32), np.zeros(1, np.int32), TypeError),
        (np.zeros((2, 4), np.float32), np.ones(1, np.float32), np.zeros(1, np.int32), ValueError),
        (np.zeros((1, 4), np.float32), np.ones(1, np.float32), np.zeros(2, np.int32), ValueError),
        (
            np.array([[10, 0, 5, 5]], np.float32),
            np.ones(1, np.float32),
            np.zeros(1, np.int32),
            ValueError,
        ),
        (
            np.array([[0, 0, np.inf, 5]], np.float32),
            np.ones(1, np.float32),
            np.zeros(1, np.int32),
            ValueError,
        ),
    ],
)
def test_invalid_detections_are_rejected(
    boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, error: type[Exception]
) -> None:
    with pytest.raises(error):
        Detections(boxes=boxes, scores=scores, class_ids=class_ids)


def test_tracks_reject_duplicate_ids_in_one_frame() -> None:
    with pytest.raises(ValueError, match="unique"):
        Tracks.from_arrays([[0, 0, 1, 1], [2, 2, 3, 3]], [0.9, 0.8], [0, 0], [7, 7])


def test_tracks_from_arrays() -> None:
    tracks = Tracks.from_arrays([[0, 0, 1, 1]], [0.9], [0], [42])
    assert tracks.track_ids.dtype == np.int64
    assert tracks.track_ids.tolist() == [42]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": 0.0},
        {"pad_x": -1.0},
        {"src_w": 0},
    ],
)
def test_invalid_preprocess_meta_is_rejected(kwargs: dict[str, float]) -> None:
    values: dict[str, float] = {
        "scale": 0.5,
        "pad_x": 0.0,
        "pad_y": 80.0,
        "src_w": 1280,
        "src_h": 720,
        "input_w": 640,
        "input_h": 640,
    }
    values.update(kwargs)
    with pytest.raises(ValueError, match=r"positive|non-negative"):
        PreprocessMeta(**values)  # type: ignore[arg-type]
