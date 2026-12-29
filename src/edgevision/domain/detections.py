"""Detections, tracks and preprocessing metadata (plan §2.1).

Detections are stored as a struct of arrays so IoU and NMS can be vectorised. Boxes are `xyxy`
in source-image pixel coordinates (origin top-left), `float32`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]
Int32Array = npt.NDArray[np.int32]
Int64Array = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class PreprocessMeta:
    """Everything needed to map model-input coordinates back to the source image."""

    scale: float
    pad_x: float
    pad_y: float
    src_w: int
    src_h: int
    input_w: int
    input_h: int

    def __post_init__(self) -> None:
        if self.scale <= 0:
            raise ValueError(f"scale must be positive, got {self.scale}")
        if self.pad_x < 0 or self.pad_y < 0:
            raise ValueError("padding must be non-negative")
        if min(self.src_w, self.src_h, self.input_w, self.input_h) <= 0:
            raise ValueError("image sizes must be positive")


def _check_boxes(boxes: FloatArray, n: int) -> None:
    if boxes.dtype != np.float32:
        raise TypeError(f"boxes must be float32, got {boxes.dtype}")
    if boxes.shape != (n, 4):
        raise ValueError(f"boxes must have shape ({n}, 4), got {boxes.shape}")
    if n and not np.all(np.isfinite(boxes)):
        raise ValueError("boxes must be finite")
    if n and (np.any(boxes[:, 2] < boxes[:, 0]) or np.any(boxes[:, 3] < boxes[:, 1])):
        raise ValueError("boxes must satisfy x2 >= x1 and y2 >= y1")


def _check_vector(name: str, values: npt.NDArray[np.generic], dtype: type, n: int) -> None:
    if values.dtype != dtype:
        raise TypeError(f"{name} must be {np.dtype(dtype).name}, got {values.dtype}")
    if values.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {values.shape}")


def _as_float32(values: npt.ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    array = np.array(values, dtype=np.float32, copy=True).reshape(shape)
    array.flags.writeable = False
    return array


def _as_int32(values: npt.ArrayLike, n: int) -> Int32Array:
    array = np.array(values, dtype=np.int32, copy=True).reshape(n)
    array.flags.writeable = False
    return array


def _as_int64(values: npt.ArrayLike, n: int) -> Int64Array:
    array = np.array(values, dtype=np.int64, copy=True).reshape(n)
    array.flags.writeable = False
    return array


@dataclass(frozen=True, slots=True, eq=False)
class Detections:
    """Detections for one frame. Use `from_arrays` to build validated read-only copies."""

    boxes: FloatArray
    scores: FloatArray
    class_ids: Int32Array

    def __post_init__(self) -> None:
        n = int(self.scores.shape[0]) if self.scores.ndim == 1 else -1
        _check_vector("scores", self.scores, np.float32, n)
        _check_vector("class_ids", self.class_ids, np.int32, n)
        _check_boxes(self.boxes, n)

    def __len__(self) -> int:
        return int(self.scores.shape[0])

    @classmethod
    def empty(cls) -> Detections:
        return cls.from_arrays(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)))

    @classmethod
    def from_arrays(
        cls, boxes: npt.ArrayLike, scores: npt.ArrayLike, class_ids: npt.ArrayLike
    ) -> Detections:
        """Copy, convert dtypes and freeze the arrays."""
        score_array = np.asarray(scores).reshape(-1)
        n = int(score_array.shape[0])
        return cls(
            boxes=_as_float32(boxes, (n, 4)),
            scores=_as_float32(score_array, (n,)),
            class_ids=_as_int32(class_ids, n),
        )


@dataclass(frozen=True, slots=True, eq=False)
class Tracks:
    """Tracked objects for one frame; `track_ids` are unique within the frame."""

    boxes: FloatArray
    scores: FloatArray
    class_ids: Int32Array
    track_ids: Int64Array

    def __post_init__(self) -> None:
        n = int(self.track_ids.shape[0]) if self.track_ids.ndim == 1 else -1
        _check_vector("track_ids", self.track_ids, np.int64, n)
        _check_vector("scores", self.scores, np.float32, n)
        _check_vector("class_ids", self.class_ids, np.int32, n)
        _check_boxes(self.boxes, n)
        if np.unique(self.track_ids).shape[0] != n:
            raise ValueError("track_ids must be unique within a frame")

    def __len__(self) -> int:
        return int(self.track_ids.shape[0])

    @classmethod
    def empty(cls) -> Tracks:
        return cls.from_arrays(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)), np.zeros((0,)))

    @classmethod
    def from_arrays(
        cls,
        boxes: npt.ArrayLike,
        scores: npt.ArrayLike,
        class_ids: npt.ArrayLike,
        track_ids: npt.ArrayLike,
    ) -> Tracks:
        """Copy, convert dtypes and freeze the arrays."""
        id_array = np.asarray(track_ids).reshape(-1)
        n = int(id_array.shape[0])
        return cls(
            boxes=_as_float32(boxes, (n, 4)),
            scores=_as_float32(scores, (n,)),
            class_ids=_as_int32(class_ids, n),
            track_ids=_as_int64(id_array, n),
        )
