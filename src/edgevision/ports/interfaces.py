"""Port contracts (plan §2.1, "Port sözleşmeleri").

Every adapter must pass the shared contract tests in `tests/contract/`. Protocols are
`runtime_checkable` so contract tests can assert conformance; note that `isinstance` only checks
that the members exist, not their signatures (mypy checks those).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

from edgevision.domain.detections import Detections, PreprocessMeta, Tracks
from edgevision.domain.events import Event
from edgevision.domain.frame import Frame, FrameTrace


@runtime_checkable
class Clock(Protocol):
    """Monotonic time source in nanoseconds."""

    def now_ns(self) -> int: ...

    def sleep_until_ns(self, deadline_ns: int) -> None: ...


@runtime_checkable
class FrameSource(Protocol):
    """Produces frames.

    Contract:
    * `read()` before `open()` raises `SourceOpenError`.
    * `read()` returns `None` when no frame is available right now.
    * A disconnect raises `SourceLostError`; the end of a finite source raises `EndOfStream`.
    * `frame_id` strictly increases for the lifetime of the source object, across reconnects.
    * `close()` may be called more than once.
    """

    @property
    def name(self) -> str: ...

    @property
    def nominal_fps(self) -> float: ...

    @property
    def is_live(self) -> bool: ...

    def open(self) -> None: ...

    def read(self) -> Frame | None: ...

    def close(self) -> None: ...


@runtime_checkable
class Detector(Protocol):
    """Object detector split into three steps so the pipeline can time each one uniformly.

    Contract:
    * `preprocess` returns a C-contiguous float32 NCHW tensor of shape (1, 3, H, W) with values in
      [0, 1], where (W, H) == `input_size`, plus the metadata to undo the resize.
    * `postprocess` returns boxes in source-image coordinates.
    * One detector instance is used from one thread.
    """

    @property
    def name(self) -> str: ...

    @property
    def precision(self) -> str: ...

    @property
    def input_size(self) -> tuple[int, int]:
        """Model input size as (width, height)."""
        ...

    @property
    def active_provider(self) -> str: ...

    def warmup(self, n: int) -> None: ...

    def preprocess(
        self, image: npt.NDArray[np.uint8]
    ) -> tuple[npt.NDArray[np.float32], PreprocessMeta]: ...

    def infer(self, tensor: npt.NDArray[np.float32]) -> Sequence[npt.NDArray[Any]]: ...

    def postprocess(self, raw: Sequence[npt.NDArray[Any]], meta: PreprocessMeta) -> Detections: ...


@runtime_checkable
class Tracker(Protocol):
    """Multi-object tracker. Lost tracks are removed after a configurable time."""

    def update(self, detections: Detections, frame_id: int) -> Tracks: ...

    def predict_only(self, frame_id: int) -> Tracks:
        """Advance tracks without detections (degradation level L3 skips inference)."""
        ...

    def reset(self) -> None: ...


@runtime_checkable
class EventSink(Protocol):
    """Receives events. Must not block and must not raise into the pipeline."""

    def emit(self, event: Event) -> None: ...


@runtime_checkable
class TraceSink(Protocol):
    """Receives completed frame traces. Must not block; capacity is bounded."""

    def record(self, trace: FrameTrace) -> None: ...
