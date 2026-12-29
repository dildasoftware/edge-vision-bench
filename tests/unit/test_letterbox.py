"""Letterbox geometry, tensor layout and the inverse box mapping (plan S2)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from edgevision.domain.detections import PreprocessMeta
from edgevision.vision.letterbox import (
    PAD_VALUE,
    letterbox,
    letterbox_geometry,
    to_input_tensor,
    unletterbox_boxes,
)


def _image(width: int, height: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def test_portrait_geometry_matches_hand_computation() -> None:
    # bus.jpg is 810x1080: scale = 640/1080, resized to 480x640, 80 px on each side.
    geo = letterbox_geometry(810, 1080, 640, 640)
    assert geo.scale == pytest.approx(640 / 1080)
    assert (geo.new_w, geo.new_h) == (480, 640)
    assert (geo.left, geo.right, geo.top, geo.bottom) == (80, 80, 0, 0)


def test_odd_padding_puts_the_extra_pixel_after_the_image() -> None:
    # 100x33 -> scale 6.4 -> 640x211, vertical padding 429 = 214 above + 215 below.
    geo = letterbox_geometry(100, 33, 640, 640)
    assert (geo.new_w, geo.new_h) == (640, 211)
    assert (geo.top, geo.bottom) == (214, 215)
    assert (geo.left, geo.right) == (0, 0)


def test_thin_images_keep_at_least_one_pixel() -> None:
    geo = letterbox_geometry(5000, 1, 640, 640)
    assert geo.new_h == 1
    assert geo.top + geo.new_h + geo.bottom == 640


@pytest.mark.parametrize("seed", range(200))
def test_geometry_always_fills_the_input_exactly(seed: int) -> None:
    rng = np.random.default_rng(seed)
    src_w, src_h = (int(v) for v in rng.integers(1, 4000, size=2))
    input_w, input_h = (int(v) * 32 for v in rng.integers(1, 41, size=2))
    geo = letterbox_geometry(src_w, src_h, input_w, input_h)
    assert geo.left + geo.new_w + geo.right == input_w
    assert geo.top + geo.new_h + geo.bottom == input_h
    assert min(geo.left, geo.right, geo.top, geo.bottom) >= 0
    assert abs(geo.left - geo.right) <= 1
    assert abs(geo.top - geo.bottom) <= 1


def test_letterbox_output_is_resized_image_inside_grey_border() -> None:
    image = _image(200, 100)
    padded, meta = letterbox(image, (320, 320))
    assert padded.shape == (320, 320, 3)
    assert padded.dtype == np.uint8
    assert (meta.scale, meta.pad_x, meta.pad_y) == (1.6, 0.0, 80.0)
    expected = cv2.resize(image, (320, 160), interpolation=cv2.INTER_LINEAR)
    np.testing.assert_array_equal(padded[80:240], expected)
    assert np.all(padded[:80] == PAD_VALUE)
    assert np.all(padded[240:] == PAD_VALUE)


def test_image_already_at_input_size_is_returned_unchanged() -> None:
    image = _image(64, 48)
    padded, meta = letterbox(image, (64, 48))
    np.testing.assert_array_equal(padded, image)
    assert (meta.scale, meta.pad_x, meta.pad_y) == (1.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((10, 10), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((10, 10, 3), dtype=np.float32),
    ],
)
def test_letterbox_rejects_non_bgr_uint8_images(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="uint8"):
        letterbox(bad, (64, 64))


def test_geometry_rejects_empty_sizes() -> None:
    with pytest.raises(ValueError, match="positive"):
        letterbox_geometry(0, 10, 64, 64)


def test_input_tensor_is_rgb_nchw_float32_divided_by_255() -> None:
    bgr = np.zeros((2, 3, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # pure blue in BGR
    bgr[0, 0] = (10, 20, 30)
    tensor = to_input_tensor(bgr)
    assert tensor.shape == (1, 3, 2, 3)
    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    np.testing.assert_array_equal(
        tensor[0, 2, 1], np.ones(3, dtype=np.float32)
    )  # blue -> channel 2
    assert tuple(tensor[0, :, 0, 0]) == (
        np.float32(30) / np.float32(255),
        np.float32(20) / np.float32(255),
        np.float32(10) / np.float32(255),
    )


def _forward(boxes: np.ndarray, meta: PreprocessMeta) -> np.ndarray:
    """Source -> model-input coordinates (the inverse of unletterbox_boxes)."""
    new_w = max(round(meta.src_w * meta.scale), 1)
    new_h = max(round(meta.src_h * meta.scale), 1)
    out = boxes.astype(np.float64).copy()
    out[:, 0::2] = out[:, 0::2] * (new_w / meta.src_w) + meta.pad_x
    out[:, 1::2] = out[:, 1::2] * (new_h / meta.src_h) + meta.pad_y
    return out


@pytest.mark.parametrize("seed", range(100))
def test_round_trip_error_is_far_below_half_a_pixel(seed: int) -> None:
    rng = np.random.default_rng(seed)
    src_w, src_h = (int(v) for v in rng.integers(16, 3000, size=2))
    _, meta = letterbox(np.zeros((src_h, src_w, 3), dtype=np.uint8), (640, 640))
    x1 = rng.uniform(0, src_w, 50)
    y1 = rng.uniform(0, src_h, 50)
    boxes = np.stack([x1, y1, rng.uniform(x1, src_w), rng.uniform(y1, src_h)], axis=1).astype(
        np.float32
    )
    back = unletterbox_boxes(_forward(boxes, meta), meta)
    assert float(np.abs(back - boxes).max()) < 0.5
    assert float(np.abs(back - boxes).max() / max(src_w, src_h)) < 1e-5


def test_unletterbox_clips_to_the_source_image() -> None:
    _, meta = letterbox(np.zeros((100, 200, 3), dtype=np.uint8), (320, 320))
    boxes = np.array([[-50.0, 0.0, 400.0, 330.0]], dtype=np.float32)
    out = unletterbox_boxes(boxes, meta)
    np.testing.assert_array_equal(out, [[0.0, 0.0, 200.0, 100.0]])


def test_unletterbox_does_not_modify_its_input_and_accepts_empty() -> None:
    _, meta = letterbox(np.zeros((100, 200, 3), dtype=np.uint8), (320, 320))
    boxes = np.array([[10.0, 90.0, 20.0, 100.0]], dtype=np.float32)
    before = boxes.copy()
    unletterbox_boxes(boxes, meta)
    np.testing.assert_array_equal(boxes, before)
    assert unletterbox_boxes(np.zeros((0, 4)), meta).shape == (0, 4)
