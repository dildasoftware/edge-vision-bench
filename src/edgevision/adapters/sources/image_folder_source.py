"""Frames from a folder of still images, in sorted file-name order (benchmarks, Sprint 5).

Used for the pipeline benchmark and the H3 experiment on COCO val2017 images: real scenes with
0 to 100+ objects, unlike the synthetic source. Images are decoded with OpenCV; unreadable files
are skipped and counted. ``paced=True`` releases them at ``fps``, like a video.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from edgevision.core.clock import MonotonicClock
from edgevision.domain.errors import EndOfStream, SourceOpenError
from edgevision.domain.frame import Frame, FrameTrace
from edgevision.ports.interfaces import Clock

SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
_NS_PER_S = 1_000_000_000


class ImageFolderSource:
    def __init__(
        self,
        folder: Path | str,
        *,
        limit: int | None = None,
        paced: bool = False,
        fps: float = 30.0,
        loop: bool = False,
        clock: Clock | None = None,
        name: str | None = None,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive")
        self._folder = Path(folder)
        self._limit = limit
        self._paced = paced
        self._fps = fps
        self._loop = loop
        self._clock: Clock = clock if clock is not None else MonotonicClock()
        self._name = name or f"images:{self._folder.name}"
        self._files: list[Path] | None = None
        self._pos = 0
        self._next_id = 0
        self._t0_ns = 0
        self.skipped = 0

    @property
    def name(self) -> str:
        return self._name

    @property
    def nominal_fps(self) -> float:
        return self._fps

    @property
    def is_live(self) -> bool:
        return self._paced

    def open(self) -> None:
        if not self._folder.is_dir():
            raise SourceOpenError(f"{self._name}: folder not found: {self._folder}")
        files = sorted(p for p in self._folder.iterdir() if p.suffix.lower() in SUFFIXES)
        if self._limit is not None:
            files = files[: self._limit]
        if not files:
            raise SourceOpenError(f"{self._name}: no images in {self._folder}")
        self._files = files
        self._pos = 0
        self._t0_ns = self._clock.now_ns()

    def read(self) -> Frame | None:
        if self._files is None:
            raise SourceOpenError(f"{self._name}: read() before open()")
        while True:
            if self._pos >= len(self._files):
                if not self._loop:
                    raise EndOfStream(f"{self._name}: {len(self._files)} images delivered")
                self._pos = 0
            path = self._files[self._pos]
            self._pos += 1
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is not None and image.ndim == 3:
                break
            self.skipped += 1
        frame_id = self._next_id
        if self._paced:
            self._clock.sleep_until_ns(self._t0_ns + round(frame_id * _NS_PER_S / self._fps))
        self._next_id += 1
        pixels = np.asarray(image, dtype=np.uint8)
        pixels.flags.writeable = False
        trace = FrameTrace(frame_id=frame_id, t_capture=self._clock.now_ns())
        return Frame(frame_id=frame_id, image=pixels, trace=trace, source_pos_ms=None)

    def close(self) -> None:
        self._files = None
