"""Decode YOLO26 ONNX outputs into boxes in model-input pixels.

Two heads are exported from the same weights (ADR-0004); the shapes below were read back from the
exported files with ONNX Runtime (``models/manifest.json``):

* ``raw``     -- ``(1, 4 + nc, A)`` = ``(1, 84, 8400)`` at 640: ``cx, cy, w, h`` then per-class
  scores (already sigmoid). Needs NMS.
* ``end2end`` -- ``(1, K, 6)`` = ``(1, 1000, 6)``: ``x1, y1, x2, y2, score, class`` from the
  NMS-free one-to-one head, sorted by score. No NMS.

Both decoders reproduce ``ultralytics.utils.nms.non_max_suppression`` (8.4.265) for one image:
a candidate must have a score strictly greater than ``conf_threshold``. Prediction uses
``multi_label=False`` (one class per anchor, the best one). Ultralytics' *validator* uses
``multi_label=True`` for the raw head (every class above the threshold becomes its own candidate
box), so accuracy evaluation sets ``DecodeParams(multi_label=True)`` to follow the published
protocol. The end-to-end head is unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import numpy.typing as npt

from edgevision.vision.nms import batched_nms

FloatArray = npt.NDArray[np.float32]
Int32Array = npt.NDArray[np.int32]


class HeadKind(StrEnum):
    RAW = "raw"
    END2END = "end2end"


@dataclass(frozen=True, slots=True)
class DecodeParams:
    """Postprocess thresholds; defaults are the Ultralytics predict defaults (read from source)."""

    conf_threshold: float = 0.25
    iou_threshold: float = 0.5
    max_det: int = 1000
    max_nms: int = 30000
    agnostic: bool = False
    multi_label: bool = False  # raw head only; Ultralytics validation uses True

    def __post_init__(self) -> None:
        if not 0.0 <= self.conf_threshold <= 1.0:
            raise ValueError("conf_threshold must be in [0, 1]")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in [0, 1]")
        if self.max_det <= 0 or self.max_nms <= 0:
            raise ValueError("max_det and max_nms must be positive")


@dataclass(frozen=True, slots=True, eq=False)
class DecodedBoxes:
    """Boxes in model-input pixels (``xyxy``), sorted by descending score."""

    boxes: FloatArray
    scores: FloatArray
    class_ids: Int32Array

    def __len__(self) -> int:
        return int(self.scores.shape[0])


def _single_image(output: npt.NDArray[Any], ndim_last: int | None = None) -> npt.NDArray[Any]:
    array = np.asarray(output)
    if array.ndim != 3 or array.shape[0] != 1:
        raise ValueError(f"expected an output of shape (1, ..., ...), got {array.shape}")
    if ndim_last is not None and array.shape[2] != ndim_last:
        raise ValueError(f"expected last dimension {ndim_last}, got {array.shape}")
    first: npt.NDArray[Any] = array[0]
    return first


def decode_raw(output: npt.NDArray[Any], params: DecodeParams) -> DecodedBoxes:
    """Decode the one-to-many head: threshold, ``xywh -> xyxy``, class-aware NMS."""
    pred = _single_image(output)  # (4 + nc, A)
    if pred.shape[0] <= 4:
        raise ValueError(f"raw head needs at least one class row, got {pred.shape[0]} rows")
    class_scores = pred[4:]
    best = class_scores.max(axis=0)
    candidates = np.flatnonzero(best > params.conf_threshold)
    xywh = pred[:4, candidates].T.astype(np.float32)
    half = xywh[:, 2:] / 2
    boxes = np.concatenate((xywh[:, :2] - half, xywh[:, :2] + half), axis=1)
    if params.multi_label:
        # Row-major (anchor, class) pairs above the threshold, as torch.where in Ultralytics.
        rows, cols = np.nonzero(np.greater(class_scores[:, candidates].T, params.conf_threshold))
        boxes = boxes[rows]
        scores = class_scores[cols, candidates[rows]].astype(np.float32)
        class_ids = cols.astype(np.int32)
    else:
        scores = best[candidates].astype(np.float32)
        class_ids = class_scores[:, candidates].argmax(axis=0).astype(np.int32)

    if scores.size > params.max_nms:
        top = np.argsort(-scores, kind="stable")[: params.max_nms]
        boxes, scores, class_ids = boxes[top], scores[top], class_ids[top]
    keep = batched_nms(
        boxes, scores, class_ids, params.iou_threshold, params.max_det, agnostic=params.agnostic
    )
    return DecodedBoxes(boxes=boxes[keep], scores=scores[keep], class_ids=class_ids[keep])


def decode_end2end(output: npt.NDArray[Any], params: DecodeParams) -> DecodedBoxes:
    """Decode the NMS-free head: keep rows with score > threshold, at most ``max_det``."""
    pred = _single_image(output, ndim_last=6)  # (K, 6)
    rows = pred[pred[:, 4] > params.conf_threshold][: params.max_det]
    return DecodedBoxes(
        boxes=rows[:, :4].astype(np.float32),
        scores=rows[:, 4].astype(np.float32),
        class_ids=rows[:, 5].astype(np.int32),
    )


def decode(output: npt.NDArray[Any], head: HeadKind, params: DecodeParams) -> DecodedBoxes:
    if head is HeadKind.RAW:
        return decode_raw(output, params)
    return decode_end2end(output, params)


def infer_head(
    output_shape: tuple[int | str | None, ...], end2end_metadata: str | None
) -> HeadKind:
    """Choose the decoder from ONNX metadata, falling back to the output shape.

    Ultralytics writes ``end2end`` ("True"/"False") into the model metadata; without it, a last
    dimension of 6 means the end-to-end head (the rule ``non_max_suppression`` uses).
    """
    if end2end_metadata is not None:
        if end2end_metadata not in ("True", "False"):
            raise ValueError(f"unexpected end2end metadata {end2end_metadata!r}")
        return HeadKind.END2END if end2end_metadata == "True" else HeadKind.RAW
    if len(output_shape) != 3:
        raise ValueError(f"cannot infer the head from output shape {output_shape}")
    return HeadKind.END2END if output_shape[-1] == 6 else HeadKind.RAW
