"""Shared plumbing for sources backed by ``cv2.VideoCapture`` (file, RTSP, webcam).

The capture object is created by an injectable factory, so tests can replace OpenCV with a
scripted fake and exercise reconnect and end-of-stream paths without a camera or a server.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import numpy.typing as npt

from edgevision.core.clock import MonotonicClock
from edgevision.domain.errors import SourceOpenError
from edgevision.domain.frame import Frame, FrameTrace
from edgevision.ports.interfaces import Clock


class VideoCaptureLike(Protocol):
    """The subset of ``cv2.VideoCapture`` the sources use."""

    def isOpened(self) -> bool: ...  # noqa: N802 - OpenCV's name

    def read(self) -> tuple[bool, Any]: ...

    def get(self, prop_id: int) -> float: ...

    def set(self, prop_id: int, value: float) -> bool: ...

    def release(self) -> None: ...


CaptureFactory = Callable[[], VideoCaptureLike]


def redact_url(url: str) -> str:
    """Hide the password in ``scheme://user:password@host/...`` so it never reaches logs."""
    parts = urlsplit(url)
    if parts.password is None:
        return url
    host = parts.hostname or ""
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    netloc = f"{parts.username}:***@{host}" if parts.username else f"***@{host}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


class OpenCvSourceBase:
    """Frame numbering, capture lifecycle and frame construction common to OpenCV sources."""

    def __init__(
        self, *, name: str, clock: Clock | None, capture_factory: CaptureFactory, fps_hint: float
    ) -> None:
        if fps_hint <= 0:
            raise ValueError("fps_hint must be positive")
        self._name = name
        self._clock: Clock = clock if clock is not None else MonotonicClock()
        self._factory = capture_factory
        self._fps = fps_hint
        self._cap: VideoCaptureLike | None = None
        self._next_id = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def nominal_fps(self) -> float:
        return self._fps

    def _open_capture(self, prop_fps: int) -> VideoCaptureLike:
        self.close()
        cap = self._factory()
        if not cap.isOpened():
            cap.release()
            raise SourceOpenError(f"{self._name}: could not be opened")
        fps = float(cap.get(prop_fps))
        if np.isfinite(fps) and 0 < fps <= 1000:
            self._fps = fps
        self._cap = cap
        return cap

    def _require_open(self) -> VideoCaptureLike:
        if self._cap is None:
            raise SourceOpenError(f"{self._name}: read() before open()")
        return self._cap

    def _frame(self, image: npt.NDArray[np.uint8], pos_ms: float | None) -> Frame:
        frame_id = self._next_id
        self._next_id += 1
        image.flags.writeable = False
        trace = FrameTrace(frame_id=frame_id, t_capture=self._clock.now_ns())
        return Frame(frame_id=frame_id, image=image, trace=trace, source_pos_ms=pos_ms)

    def close(self) -> None:
        cap, self._cap = self._cap, None
        if cap is not None:
            cap.release()


def as_bgr_image(image: Any) -> npt.NDArray[np.uint8] | None:
    """Accept only what a Frame can hold: a uint8 (H, W, 3) array."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        return None
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        return None
    return image
