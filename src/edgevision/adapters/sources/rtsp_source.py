"""Frames from an RTSP stream with open and read timeouts (plan §2.3, ADR-0007).

Behaviour observed with OpenCV 5.1 (FFmpeg backend) against MediaMTX v1.23.0 on Linux:

* publisher stops or server closes the connection -> ``read()`` returns False at once;
* server stalls (connection open, no data) -> ``read()`` returns False after about 1-2x
  ``read_timeout_ms`` (2 s configured -> 4.0 s for the first failing read, 2.0 s after that);
* ``open`` against an unreachable stream returns within ``open_timeout_ms``;
* ``get(CAP_PROP_READ_TIMEOUT_MSEC)`` returns -1, so the value cannot be read back.

Every failed read raises `SourceLostError`; the capture worker reconnects with backoff. The
Windows behaviour of the read timeout is still to be verified (scripts/probe_rtsp_timeout.py).
"""

from __future__ import annotations

import os

import cv2

from edgevision.adapters.sources.opencv_capture import (
    CaptureFactory,
    OpenCvSourceBase,
    VideoCaptureLike,
    as_bgr_image,
    redact_url,
)
from edgevision.domain.errors import SourceLostError
from edgevision.domain.frame import Frame
from edgevision.ports.interfaces import Clock

#: OpenCV reads FFmpeg demuxer options from this variable ("key;value|key;value").
FFMPEG_OPTIONS_ENV = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
TCP_TRANSPORT = "rtsp_transport;tcp"


class RtspSource(OpenCvSourceBase):
    """`FrameSource` for ``rtsp://`` / ``rtsps://`` URLs; always live."""

    def __init__(
        self,
        url: str,
        *,
        open_timeout_ms: int = 5000,
        read_timeout_ms: int = 5000,
        clock: Clock | None = None,
        name: str | None = None,
        capture_factory: CaptureFactory | None = None,
        fps_hint: float = 30.0,
        force_tcp: bool = True,
    ) -> None:
        if open_timeout_ms <= 0 or read_timeout_ms <= 0:
            raise ValueError("timeouts must be positive")
        self._url = url
        self._open_timeout_ms = open_timeout_ms
        self._read_timeout_ms = read_timeout_ms
        self._force_tcp = force_tcp
        super().__init__(
            name=name or redact_url(url),
            clock=clock,
            capture_factory=capture_factory or self._opencv_capture,
            fps_hint=fps_hint,
        )

    def _opencv_capture(self) -> VideoCaptureLike:
        if self._force_tcp:
            # Only set when the user has not chosen their own FFmpeg options.
            os.environ.setdefault(FFMPEG_OPTIONS_ENV, TCP_TRANSPORT)
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            self._open_timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            self._read_timeout_ms,
        ]
        return cv2.VideoCapture(self._url, cv2.CAP_FFMPEG, params)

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
            raise SourceLostError(f"{self.name}: read failed (stream ended, stalled or dropped)")
        return self._frame(image, None)
