"""Frames from a video file (plan §2.3).

* ``paced=False`` (offline/benchmark): frames as fast as they decode.
* ``paced=True`` (live demo): each frame is released at ``t_open + index / fps``, i.e. at the
  file's nominal frame rate. A constant frame rate is assumed; variable-frame-rate files are paced
  by their nominal rate.
* ``loop=True``: seek back to the start at the end; frame ids keep increasing.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from edgevision.adapters.sources.opencv_capture import (
    CaptureFactory,
    OpenCvSourceBase,
    VideoCaptureLike,
    as_bgr_image,
)
from edgevision.domain.errors import EndOfStream, SourceOpenError
from edgevision.domain.frame import Frame
from edgevision.ports.interfaces import Clock

_NS_PER_MS = 1_000_000


class FileSource(OpenCvSourceBase):
    """`FrameSource` over a video file decoded with OpenCV's FFmpeg backend."""

    def __init__(
        self,
        path: Path | str,
        *,
        paced: bool = False,
        loop: bool = False,
        clock: Clock | None = None,
        name: str | None = None,
        capture_factory: CaptureFactory | None = None,
        fps_hint: float = 30.0,
    ) -> None:
        self._path = Path(path)
        factory = capture_factory or (lambda: cv2.VideoCapture(str(self._path), cv2.CAP_FFMPEG))
        super().__init__(
            name=name or f"file:{self._path.name}",
            clock=clock,
            capture_factory=factory,
            fps_hint=fps_hint,
        )
        self._paced = paced
        self._loop = loop
        self._t0_ns = 0
        self._played = 0  # frames delivered since open(), across loops

    @property
    def is_live(self) -> bool:
        return self._paced

    def open(self) -> None:
        if not self._path.is_file():
            raise SourceOpenError(f"{self.name}: file not found: {self._path}")
        self._open_capture(cv2.CAP_PROP_FPS)
        self._t0_ns = self._clock.now_ns()
        self._played = 0

    def _read_image(self, cap: VideoCaptureLike) -> Frame | None:
        ok, raw = cap.read()
        image = as_bgr_image(raw) if ok else None
        if image is None:
            return None
        pos_ms = self._played * 1000.0 / self.nominal_fps
        if self._paced:
            self._clock.sleep_until_ns(self._t0_ns + round(pos_ms * _NS_PER_MS))
        self._played += 1
        return self._frame(image, pos_ms)

    def read(self) -> Frame | None:
        cap = self._require_open()
        frame = self._read_image(cap)
        if frame is None and self._loop and self._played > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame = self._read_image(cap)
        if frame is None:
            raise EndOfStream(f"{self.name}: end of file after {self._played} frames")
        return frame
