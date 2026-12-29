"""SyntheticSource specifics: determinism, exact ground truth, pacing."""

from __future__ import annotations

import numpy as np
import pytest

from edgevision.adapters.sources.synthetic_source import SyntheticSource
from edgevision.core.clock import FakeClock


def test_same_seed_renders_identical_frames() -> None:
    first = SyntheticSource(width=160, height=120, n_objects=4, seed=11)
    second = SyntheticSource(width=160, height=120, n_objects=4, seed=11)
    for frame_id in (0, 1, 57, 400):
        assert np.array_equal(first.render(frame_id), second.render(frame_id))


def test_different_seeds_render_different_frames() -> None:
    a = SyntheticSource(width=160, height=120, n_objects=3, seed=1).render(0)
    b = SyntheticSource(width=160, height=120, n_objects=3, seed=2).render(0)
    assert not np.array_equal(a, b)


def test_ground_truth_boxes_lie_inside_the_image_and_cover_object_pixels() -> None:
    source = SyntheticSource(width=200, height=150, n_objects=1, seed=3)
    (color,) = source.object_colors()
    for frame_id in range(0, 300, 7):
        gt = source.ground_truth(frame_id)
        x1, y1, x2, y2 = (int(v) for v in gt.boxes[0])
        assert 0 <= x1 < x2 <= 200
        assert 0 <= y1 < y2 <= 150
        image = source.render(frame_id)
        assert tuple(image[y1, x1]) == color
        assert tuple(image[y2 - 1, x2 - 1]) == color
        mask = np.all(image == np.array(color, dtype=np.uint8), axis=2)
        assert int(mask.sum()) == (x2 - x1) * (y2 - y1)


def test_objects_move_between_frames() -> None:
    source = SyntheticSource(width=320, height=240, n_objects=2, seed=5)
    assert not np.array_equal(source.ground_truth(0).boxes, source.ground_truth(10).boxes)


def test_paced_mode_stamps_frames_on_the_nominal_schedule() -> None:
    clock = FakeClock(start_ns=1_000_000_000)
    source = SyntheticSource(width=64, height=48, fps=25.0, paced=True, clock=clock, n_frames=5)
    source.open()
    stamps = [frame.t_capture_ns for frame in (source.read() for _ in range(5)) if frame]
    period = 1_000_000_000 // 25
    assert stamps == [1_000_000_000 + i * period for i in range(5)]
    assert source.is_live


@pytest.mark.parametrize(
    "kwargs",
    [{"width": 16}, {"fps": 0.0}, {"n_objects": -1}, {"n_frames": -1}],
)
def test_invalid_parameters_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must"):
        SyntheticSource(**kwargs)  # type: ignore[arg-type]
