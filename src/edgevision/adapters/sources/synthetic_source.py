"""Deterministic synthetic frame source for tests and CI (plan §2.3).

Rectangles move at constant velocity and bounce off the image borders. Positions are a closed-form
function of the frame index, so `ground_truth(frame_id)` is exact and independent of read order.
Uses NumPy only (no OpenCV), so it can run anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from edgevision.core.clock import MonotonicClock
from edgevision.domain.detections import Detections
from edgevision.domain.errors import EndOfStream, SourceOpenError
from edgevision.domain.frame import Frame, FrameTrace
from edgevision.ports.interfaces import Clock

_NS_PER_S = 1_000_000_000
_BACKGROUND = 30


@dataclass(frozen=True, slots=True)
class _MovingBox:
    x0: float
    y0: float
    vx: float
    vy: float
    w: int
    h: int
    class_id: int
    color: tuple[int, int, int]


def _bounce(start: float, velocity: float, t: int, span: int) -> float:
    """Position on [0, span] of a point moving at `velocity` and reflecting at both ends."""
    if span <= 0:
        return 0.0
    period = 2 * span
    raw = (start + velocity * t) % period
    return raw if raw <= span else period - raw


class SyntheticSource:
    """`FrameSource` that renders moving rectangles deterministically from a seed."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        n_objects: int = 3,
        seed: int = 0,
        n_frames: int | None = None,
        paced: bool = False,
        clock: Clock | None = None,
        name: str = "synthetic",
    ) -> None:
        if width < 32 or height < 32:
            raise ValueError("width and height must be at least 32 pixels")
        if fps <= 0:
            raise ValueError("fps must be positive")
        if n_objects < 0:
            raise ValueError("n_objects must be non-negative")
        if n_frames is not None and n_frames < 0:
            raise ValueError("n_frames must be non-negative")
        self._width = width
        self._height = height
        self._fps = fps
        self._n_frames = n_frames
        self._paced = paced
        self._clock: Clock = clock if clock is not None else MonotonicClock()
        self._name = name
        self._boxes = self._make_boxes(np.random.default_rng(seed), n_objects)
        self._next_id = 0
        self._opened = False
        self._t0_ns = 0

    def _make_boxes(self, rng: np.random.Generator, n: int) -> list[_MovingBox]:
        boxes: list[_MovingBox] = []
        for index in range(n):
            w = int(rng.integers(self._width // 20, self._width // 5))
            h = int(rng.integers(self._height // 20, self._height // 5))
            speed = rng.uniform(1.0, 8.0, size=2) * rng.choice([-1.0, 1.0], size=2)
            color = tuple(int(c) for c in rng.integers(80, 256, size=3))
            boxes.append(
                _MovingBox(
                    x0=float(rng.uniform(0, self._width - w)),
                    y0=float(rng.uniform(0, self._height - h)),
                    vx=float(speed[0]),
                    vy=float(speed[1]),
                    w=w,
                    h=h,
                    class_id=index % 3,
                    color=(color[0], color[1], color[2]),
                )
            )
        return boxes

    # -- FrameSource properties -------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def nominal_fps(self) -> float:
        return self._fps

    @property
    def is_live(self) -> bool:
        return self._paced

    # -- FrameSource methods ----------------------------------------------------------------

    def open(self) -> None:
        self._opened = True
        self._t0_ns = self._clock.now_ns()

    def read(self) -> Frame | None:
        if not self._opened:
            raise SourceOpenError(f"{self._name}: read() before open()")
        frame_id = self._next_id
        if self._n_frames is not None and frame_id >= self._n_frames:
            raise EndOfStream(f"{self._name}: {self._n_frames} frames delivered")
        if self._paced:
            self._clock.sleep_until_ns(self._t0_ns + round(frame_id * _NS_PER_S / self._fps))
        image = self.render(frame_id)
        image.flags.writeable = False
        trace = FrameTrace(frame_id=frame_id, t_capture=self._clock.now_ns())
        self._next_id += 1
        return Frame(
            frame_id=frame_id,
            image=image,
            trace=trace,
            source_pos_ms=frame_id * 1000.0 / self._fps,
        )

    def close(self) -> None:
        self._opened = False

    # -- Test helpers -----------------------------------------------------------------------

    def _positions(self, frame_id: int) -> list[tuple[int, int]]:
        return [
            (
                round(_bounce(box.x0, box.vx, frame_id, self._width - box.w)),
                round(_bounce(box.y0, box.vy, frame_id, self._height - box.h)),
            )
            for box in self._boxes
        ]

    def render(self, frame_id: int) -> npt.NDArray[np.uint8]:
        """Render the image for `frame_id` (writeable copy)."""
        image = np.full((self._height, self._width, 3), _BACKGROUND, dtype=np.uint8)
        for box, (x, y) in zip(self._boxes, self._positions(frame_id), strict=True):
            image[y : y + box.h, x : x + box.w] = box.color
        return image

    def ground_truth(self, frame_id: int) -> Detections:
        """Exact boxes (xyxy, pixels) of every object in `frame_id`, score 1.0."""
        positions = self._positions(frame_id)
        boxes = [
            [x, y, x + box.w, y + box.h] for box, (x, y) in zip(self._boxes, positions, strict=True)
        ]
        return Detections.from_arrays(
            np.array(boxes, dtype=np.float32).reshape(-1, 4),
            np.ones(len(boxes), dtype=np.float32),
            np.array([box.class_id for box in self._boxes], dtype=np.int32),
        )

    def object_colors(self) -> list[tuple[int, int, int]]:
        """BGR colour of each object, in ground-truth order."""
        return [box.color for box in self._boxes]
