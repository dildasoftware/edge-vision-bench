"""Frames and per-frame latency traces (plan §2.1 and §2.2).

All timestamps are integers in nanoseconds from the injected monotonic `Clock`. The value 0
means "not stamped yet", so clocks must start above zero (`FakeClock` enforces this; the real
clock uses `time.perf_counter_ns`, which is positive).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt

UNSET = 0

#: Stamp fields in pipeline order (plan §2.2, timestamps table).
STAMP_FIELDS: tuple[str, ...] = (
    "t_capture",
    "t_dequeue",
    "t_pre_done",
    "t_infer_done",
    "t_post_done",
    "t_track_done",
    "t_rules_done",
)

#: Stage names; stage i lasts from STAMP_FIELDS[i] to STAMP_FIELDS[i + 1].
STAGES: tuple[str, ...] = (
    "queue_wait",
    "preprocess",
    "inference",
    "postprocess",
    "tracking",
    "rules",
)

#: Name of the end-to-end detection latency (t_capture -> t_rules_done).
DETECT_E2E = "detect_e2e"

_NS_PER_MS = 1_000_000.0


@dataclass(slots=True)
class FrameTrace:
    """Mutable timestamp record that travels with one frame through the pipeline."""

    frame_id: int
    t_capture: int = UNSET
    t_dequeue: int = UNSET
    t_pre_done: int = UNSET
    t_infer_done: int = UNSET
    t_post_done: int = UNSET
    t_track_done: int = UNSET
    t_rules_done: int = UNSET
    n_detections: int = 0
    n_tracks: int = 0
    dropped_before: int = 0

    def stamps(self) -> tuple[int, ...]:
        """Return the stamps in pipeline order (UNSET for missing ones)."""
        return tuple(int(getattr(self, name)) for name in STAMP_FIELDS)

    def is_complete(self) -> bool:
        """True when every stamp is set."""
        return all(stamp != UNSET for stamp in self.stamps())

    def is_monotonic(self) -> bool:
        """True when the stamps that are set never go backwards."""
        present = [stamp for stamp in self.stamps() if stamp != UNSET]
        return all(earlier <= later for earlier, later in pairwise(present))

    def durations_ms(self) -> dict[str, float]:
        """Stage durations in milliseconds.

        A stage is included only when both of its bounding stamps are set. `detect_e2e` is
        included when `t_capture` and `t_rules_done` are both set.
        """
        stamps = self.stamps()
        durations: dict[str, float] = {}
        for index, stage in enumerate(STAGES):
            start, end = stamps[index], stamps[index + 1]
            if start != UNSET and end != UNSET:
                durations[stage] = (end - start) / _NS_PER_MS
        if self.t_capture != UNSET and self.t_rules_done != UNSET:
            durations[DETECT_E2E] = (self.t_rules_done - self.t_capture) / _NS_PER_MS
        return durations


@dataclass(frozen=True, slots=True)
class Frame:
    """One decoded image plus its trace. The image must not be modified after capture."""

    frame_id: int
    image: npt.NDArray[np.uint8]
    trace: FrameTrace
    source_pos_ms: float | None = None

    def __post_init__(self) -> None:
        if self.frame_id < 0:
            raise ValueError(f"frame_id must be non-negative, got {self.frame_id}")
        if not isinstance(self.image, np.ndarray) or self.image.dtype != np.uint8:
            raise TypeError("image must be a numpy uint8 array")
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError(f"image must have shape (H, W, 3), got {self.image.shape}")
        if self.trace.frame_id != self.frame_id:
            raise ValueError(
                f"trace.frame_id {self.trace.frame_id} does not match frame_id {self.frame_id}"
            )
        if self.trace.t_capture == UNSET:
            raise ValueError("trace.t_capture must be stamped when the frame is created")

    @property
    def t_capture_ns(self) -> int:
        """Capture timestamp (ns), taken when the decoded frame became available."""
        return self.trace.t_capture

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])
