"""Greedy non-maximum suppression in NumPy.

Semantics follow ``torchvision.ops.nms`` (which Ultralytics 8.4.265 calls for more than 128
candidates, and whose behaviour its own ``TorchNMS.nms`` reproduces for fewer):

* boxes are ``xyxy``; area is ``(x2 - x1) * (y2 - y1)`` with no ``+1``;
* candidates are visited in descending score order; a box is suppressed only when its IoU with an
  already kept box is strictly greater than the threshold (so an undefined 0/0 IoU between two
  empty boxes never suppresses);
* class-aware NMS offsets each class into its own coordinate range (``max_wh``, Ultralytics uses
  7680) so one pass handles every class.

Arithmetic is done in float64. Ultralytics works in float32, so the two can disagree only when an
IoU lies within float32 rounding of the threshold.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Int64Array = npt.NDArray[np.int64]
Float64Array = npt.NDArray[np.float64]

MAX_WH = 7680.0


def _as_boxes(boxes: npt.ArrayLike) -> Float64Array:
    array = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return array


def box_area(boxes: npt.ArrayLike) -> Float64Array:
    """Area of each ``xyxy`` box (negative extents count as zero)."""
    b = _as_boxes(boxes)
    return np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)


def iou_matrix(a: npt.ArrayLike, b: npt.ArrayLike) -> Float64Array:
    """Pairwise IoU, shape ``(len(a), len(b))``. Pairs with zero union get IoU 0."""
    boxes_a, boxes_b = _as_boxes(a), _as_boxes(b)
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.clip(bottom_right - top_left, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = box_area(boxes_a)[:, None] + box_area(boxes_b)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return np.asarray(iou, dtype=np.float64)


def nms(
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    iou_threshold: float,
    max_det: int | None = None,
) -> Int64Array:
    """Indices of kept boxes, in descending score order (ties keep input order)."""
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}")
    if max_det is not None and max_det < 0:
        raise ValueError("max_det must be non-negative")
    b = _as_boxes(boxes)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if b.shape[0] != s.shape[0]:
        raise ValueError(f"{b.shape[0]} boxes but {s.shape[0]} scores")
    limit = b.shape[0] if max_det is None else max_det
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = np.argsort(-s, kind="stable")
    keep: list[int] = []
    while order.size and len(keep) < limit:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        inter = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None) * (
            np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[~(iou > iou_threshold)]
    return np.asarray(keep, dtype=np.int64)


def batched_nms(
    boxes: npt.ArrayLike,
    scores: npt.ArrayLike,
    class_ids: npt.ArrayLike,
    iou_threshold: float,
    max_det: int | None = None,
    *,
    agnostic: bool = False,
    max_wh: float = MAX_WH,
) -> Int64Array:
    """Class-aware NMS: boxes of different classes never suppress each other.

    Box coordinates must span less than ``max_wh`` (model-input pixels always do).
    """
    b = _as_boxes(boxes)
    c = np.asarray(class_ids, dtype=np.float64).reshape(-1)
    if b.shape[0] != c.shape[0]:
        raise ValueError(f"{b.shape[0]} boxes but {c.shape[0]} class ids")
    if b.shape[0] and float(np.ptp(b)) >= max_wh:
        raise ValueError(f"box coordinates span {np.ptp(b)}, must be < max_wh={max_wh}")
    offset = np.zeros_like(c) if agnostic else c * max_wh
    return nms(b + offset[:, None], scores, iou_threshold, max_det)
