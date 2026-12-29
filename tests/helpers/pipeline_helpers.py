"""Building blocks for pipeline tests: scripted sources, fake OpenCV captures, a test runtime."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from edgevision.adapters.detectors.fake_detector import FakeDetector
from edgevision.adapters.sinks.memory_sinks import InMemoryEventSink, InMemoryTraceSink
from edgevision.adapters.sources.synthetic_source import SyntheticSource
from edgevision.config import AppConfig, load_config
from edgevision.core.clock import MonotonicClock
from edgevision.domain.errors import SourceLostError, SourceOpenError
from edgevision.domain.frame import Frame
from edgevision.pipeline.runtime import Runtime, RuntimeParts
from edgevision.ports.interfaces import Detector, FrameSource
from edgevision.telemetry.forensics import TailForensics
from edgevision.telemetry.trace_buffer import TraceRingBuffer
from edgevision.telemetry.trace_writer import FanOutTraceSink


def config(*overrides: str) -> AppConfig:
    """Fake detector, no files, fast supervisor; extra ``key=value`` overrides on top."""
    base = [
        "detector.kind=fake",
        "detector.warmup_runs=0",
        "telemetry.events_jsonl=null",
        "supervisor.tick_hz=20",
        "source.reconnect_base_s=0.05",
        "source.reconnect_cap_s=0.2",
    ]
    return load_config(None, [*base, *overrides])


class PipelineHarness:
    """A `Runtime` plus direct access to its in-memory events and traces."""

    def __init__(
        self,
        cfg: AppConfig,
        source_factory: Callable[[], FrameSource],
        detector_factory: Callable[[], Detector] | None = None,
    ) -> None:
        self.events = InMemoryEventSink()
        self.traces = InMemoryTraceSink(capacity=100_000)
        self.ring = TraceRingBuffer(cfg.telemetry.ring_capacity)
        self.forensics = TailForensics(cfg.telemetry.forensics_k)
        self.runtime = Runtime(
            cfg,
            RuntimeParts(
                source_factory=source_factory,
                detector_factory=detector_factory or (lambda: FakeDetector()),
                events=self.events,
                traces=FanOutTraceSink(self.ring, self.traces),
                ring=self.ring,
                clock=MonotonicClock(),
                forensics=self.forensics,
            ),
        )

    def kinds(self) -> list[str]:
        return [e.kind.value for e in self.events.events()]

    def __enter__(self) -> PipelineHarness:
        self.runtime.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.runtime.stop()


class ScriptedSource(SyntheticSource):
    """Synthetic frames with scripted failures.

    * ``lose_at``: frame ids at which `read` raises `SourceLostError` (once each);
    * ``open_failures``: how many `open` calls fail after each loss;
    * ``block_at``: frame id at which `read` blocks until `release` is set;
    * ``crash_at``: frame ids at which `read` raises an unexpected `RuntimeError`.
    """

    def __init__(
        self,
        *,
        lose_at: Iterable[int] = (),
        open_failures: int = 0,
        block_at: int | None = None,
        crash_at: Iterable[int] = (),
        release: threading.Event | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("width", 64)
        kwargs.setdefault("height", 48)
        super().__init__(**kwargs)
        self._lose_at = set(lose_at)
        self._crash_at = set(crash_at)
        self._open_failures = open_failures
        self._pending_failures = 0
        self._block_at = block_at
        self.release = release or threading.Event()
        self.opens = 0

    def open(self) -> None:
        self.opens += 1
        if self._pending_failures > 0:
            self._pending_failures -= 1
            raise SourceOpenError(f"{self.name}: scripted open failure")
        super().open()

    def read(self) -> Frame | None:
        next_id = self._next_id
        if next_id in self._lose_at:
            self._lose_at.discard(next_id)
            self._pending_failures = self._open_failures
            raise SourceLostError(f"{self.name}: scripted loss at frame {next_id}")
        if next_id in self._crash_at:
            raise RuntimeError(f"scripted crash at frame {next_id}")
        if next_id == self._block_at:
            self._block_at = None
            self.release.wait()
        return super().read()


class FakeVideoCapture:
    """Stands in for ``cv2.VideoCapture``: a list of frames, then read failures."""

    def __init__(
        self,
        n_frames: int = 5,
        *,
        opened: bool = True,
        fps: float = 25.0,
        size: tuple[int, int] = (32, 24),
    ) -> None:
        width, height = size
        self._frames = [
            np.full((height, width, 3), i % 256, dtype=np.uint8) for i in range(n_frames)
        ]
        self._opened = opened
        self._fps = fps
        self._pos = 0
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened and not self.released

    def read(self) -> tuple[bool, Any]:
        if self.released or self._pos >= len(self._frames):
            return False, None
        frame = self._frames[self._pos].copy()
        self._pos += 1
        return True, frame

    def get(self, prop_id: int) -> float:
        import cv2

        return self._fps if prop_id == cv2.CAP_PROP_FPS else self.props.get(prop_id, 0.0)

    def set(self, prop_id: int, value: float) -> bool:
        import cv2

        if prop_id == cv2.CAP_PROP_POS_FRAMES:
            self._pos = int(value)
        self.props[prop_id] = value
        return True

    def release(self) -> None:
        self.released = True
