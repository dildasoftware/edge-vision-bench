"""Frames from a local camera (plan §2.3). Not available inside Docker.

OpenCV picks the backend (MSMF or DirectShow on Windows, V4L2 on Linux) unless one is given.
Requested width, height and FPS are hints: the driver may choose other values, and the actual
ones are read back after opening.
"""

from __future__ import annotations

import cv2

from edgevision.adapters.sources.opencv_capture import (
    CaptureFactory,
    OpenCvSourceBase,
    VideoCaptureLike,
    as_bgr_image,
)
from edgevision.domain.errors import SourceLostError
from edgevision.domain.frame import Frame
from edgevision.ports.interfaces import Clock


class WebcamSource(OpenCvSourceBase):
    """`FrameSource` for ``webcam:<index>``; always live."""

    def __init__(
        self,
        index: int = 0,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        backend: int | None = None,
        clock: Clock | None = None,
        name: str | None = None,
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        if index < 0:
            raise ValueError("camera index must be non-negative")
        self._index = index
        self._backend = cv2.CAP_ANY if backend is None else backend
        self._requested = {
            cv2.CAP_PROP_FRAME_WIDTH: width,
            cv2.CAP_PROP_FRAME_HEIGHT: height,
            cv2.CAP_PROP_FPS: fps,
        }
        super().__init__(
            name=name or f"webcam:{index}",
            clock=clock,
            capture_factory=capture_factory or self._opencv_capture,
            fps_hint=fps or 30.0,
        )

    def _opencv_capture(self) -> VideoCaptureLike:
        cap = cv2.VideoCapture(self._index, self._backend)
        for prop, value in self._requested.items():
            if value is not None:
                cap.set(prop, float(value))
        return cap

    @property
    def is_live(self) -> bool:
        return True

    def open(self) -> None:
        self._open_capture(cv2.CAP_PROP_FPS)

    def read(self) -> Frame | None:
        cap = self._require_open()
        ok, raw = cap.read()
        image = as_bgr_image(raw) if ok else None
        if image is None:
            raise SourceLostError(f"{self.name}: camera read failed")
        return self._frame(image, None)
