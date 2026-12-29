"""Letterbox preprocessing and its inverse, matching Ultralytics 8.4.265 exactly.

Reference (read from the installed source, not from documentation):

* ``ultralytics/data/augment.py`` -- ``LetterBox.get_params`` / ``apply_image`` with the settings
  the predictor uses for a static ONNX model: ``auto=False``, ``center=True``, ``scaleup=True``,
  ``padding_value=114``, ``cv2.INTER_LINEAR``.
* ``ultralytics/engine/predictor.py`` -- ``_normalize_batch``: BGR to RGB, HWC to CHW, float32,
  divided by 255.
* ``ultralytics/utils/ops.py`` -- ``letterbox_span``, ``scale_boxes`` and ``clip_boxes``.

The rounding rules are reproduced literally (Python ``round``, the ``-0.1``/``+0.1`` split of
odd padding, per-axis gains when mapping back) because a one-pixel offset is enough to fail the
golden comparison against Ultralytics.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from edgevision.domain.detections import PreprocessMeta

PAD_VALUE = 114
INTERPOLATION = cv2.INTER_LINEAR

UInt8Image = npt.NDArray[np.uint8]
FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class LetterboxGeometry:
    """Resize target and padding for one source size."""

    scale: float
    new_w: int
    new_h: int
    left: int
    top: int
    right: int
    bottom: int


def letterbox_geometry(src_w: int, src_h: int, input_w: int, input_h: int) -> LetterboxGeometry:
    """Compute the letterbox parameters exactly as ``LetterBox.get_params`` does."""
    if min(src_w, src_h, input_w, input_h) <= 0:
        raise ValueError("image sizes must be positive")
    scale = min(input_h / src_h, input_w / src_w)
    new_w = max(round(src_w * scale), 1)
    new_h = max(round(src_h * scale), 1)
    dw = (input_w - new_w) / 2
    dh = (input_h - new_h) / 2
    return LetterboxGeometry(
        scale=scale,
        new_w=new_w,
        new_h=new_h,
        left=round(dw - 0.1),
        top=round(dh - 0.1),
        right=round(dw + 0.1),
        bottom=round(dh + 0.1),
    )


def letterbox(image: UInt8Image, input_size: tuple[int, int]) -> tuple[UInt8Image, PreprocessMeta]:
    """Resize ``image`` (BGR, HxWx3, uint8) into ``input_size`` = (width, height) with padding.

    Returns the padded BGR image and the metadata needed to map boxes back.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be a uint8 array of shape (H, W, 3)")
    input_w, input_h = input_size
    src_h, src_w = int(image.shape[0]), int(image.shape[1])
    geo = letterbox_geometry(src_w, src_h, input_w, input_h)

    resized = image
    if (src_w, src_h) != (geo.new_w, geo.new_h):
        resized = np.asarray(
            cv2.resize(image, (geo.new_w, geo.new_h), interpolation=INTERPOLATION), dtype=np.uint8
        )
    padded = cv2.copyMakeBorder(
        resized,
        geo.top,
        geo.bottom,
        geo.left,
        geo.right,
        cv2.BORDER_CONSTANT,
        value=(PAD_VALUE, PAD_VALUE, PAD_VALUE),
    )
    if padded.shape[:2] != (input_h, input_w):  # pragma: no cover - guards the arithmetic above
        raise AssertionError(
            f"letterbox produced {padded.shape[:2]}, expected {(input_h, input_w)}"
        )
    meta = PreprocessMeta(
        scale=geo.scale,
        pad_x=float(geo.left),
        pad_y=float(geo.top),
        src_w=src_w,
        src_h=src_h,
        input_w=input_w,
        input_h=input_h,
    )
    return np.asarray(padded, dtype=np.uint8), meta


def to_input_tensor(letterboxed: UInt8Image) -> FloatArray:
    """BGR HWC uint8 -> RGB NCHW float32 in [0, 1], C-contiguous, shape (1, 3, H, W).

    Division by 255 (not multiplication by 1/255) matches Ultralytics bit for bit.
    """
    chw = letterboxed[..., ::-1].transpose(2, 0, 1)
    tensor = np.divide(chw, np.float32(255.0), dtype=np.float32)
    return np.ascontiguousarray(tensor[np.newaxis])


def unletterbox_boxes(boxes: npt.ArrayLike, meta: PreprocessMeta) -> FloatArray:
    """Map ``xyxy`` boxes from model-input pixels back to source pixels, then clip to the image.

    Uses per-axis gains computed from the rounded resize size, as ``scale_boxes`` does.
    """
    out = np.array(boxes, dtype=np.float32, copy=True).reshape(-1, 4)
    if out.shape[0] == 0:
        return out
    new_w = max(round(meta.src_w * meta.scale), 1)
    new_h = max(round(meta.src_h * meta.scale), 1)
    gain_x = new_w / meta.src_w
    gain_y = new_h / meta.src_h
    for column in (0, 2):
        _undo(out[:, column], meta.pad_x, gain_x)
    for column in (1, 3):
        _undo(out[:, column], meta.pad_y, gain_y)
    np.clip(out[:, 0::2], 0, meta.src_w, out=out[:, 0::2])
    np.clip(out[:, 1::2], 0, meta.src_h, out=out[:, 1::2])
    return out


def _undo(column: FloatArray, pad: float, gain: float) -> None:
    if pad:
        column -= pad
    if gain != 1:
        column /= gain
