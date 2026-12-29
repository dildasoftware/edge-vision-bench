"""The K slowest frames and why they were slow (plan idea 2, REQ-OBS-002).

`TailForensics.offer(trace, image)` is called by the inference worker after each frame. It keeps
the K frames with the largest end-to-end detection latency (``t_rules_done - t_capture``) in a
min-heap. The common case, a frame that is not among the K slowest, costs one comparison.

Each kept frame records:

* its stage breakdown and **dominant stage**, the stage with the largest share of the end-to-end
  time;
* the detection count, the drops just before it, and a small system context (CPU, RSS) from the
  context provider;
* a thumbnail no wider than ``thumb_width`` pixels, downscaled immediately. Keeping a reference
  to a full 1080p frame would hold about 6 MB per entry.

A frame that is slow only because it **waited** gets dominant stage ``queue_wait`` and
``blocked_by``: of the recently processed frames, the one whose processing overlapped most of the
wait, i.e. the culprit. In offline mode a stall is inherited by the frames queued behind it (the
one in the slot and the one the capture thread holds), so those victims can rank above the
culprit by end-to-end time; ``blocked_by`` points back to it.
"""

from __future__ import annotations

import base64
import heapq
import threading
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from edgevision.domain.frame import DETECT_E2E, STAGES, UNSET, FrameTrace

ContextProvider = Callable[[], Mapping[str, float | int | str | None]]


@dataclass(frozen=True, slots=True)
class TailEntry:
    frame_id: int
    e2e_ms: float
    stages_ms: dict[str, float]
    dominant_stage: str
    dominant_share: float
    n_detections: int
    dropped_before: int
    blocked_by: int | None
    context: dict[str, float | int | str | None] = field(default_factory=dict)
    thumbnail: npt.NDArray[np.uint8] | None = field(default=None, repr=False, compare=False)

    def summary(self, rank: int) -> str:
        """One line in the style of the plan: ``#1: 212 ms, 81 % postprocess, 143 detections``."""
        text = (
            f"#{rank}: frame {self.frame_id}, {self.e2e_ms:.1f} ms, "
            f"{self.dominant_share * 100:.0f} % {self.dominant_stage}, "
            f"{self.n_detections} detections"
        )
        if self.blocked_by is not None:
            text += f", waiting behind frame {self.blocked_by}"
        return text

    def to_dict(self, *, thumbnails: bool = True, jpeg_quality: int = 80) -> dict[str, Any]:
        data: dict[str, Any] = {
            "frame_id": self.frame_id,
            "e2e_ms": round(self.e2e_ms, 3),
            "stages_ms": {k: round(v, 3) for k, v in self.stages_ms.items()},
            "dominant_stage": self.dominant_stage,
            "dominant_share": round(self.dominant_share, 4),
            "n_detections": self.n_detections,
            "dropped_before": self.dropped_before,
            "blocked_by": self.blocked_by,
            "context": dict(self.context),
        }
        if thumbnails and self.thumbnail is not None:
            ok, jpeg = cv2.imencode(
                ".jpg", self.thumbnail, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            )
            if ok:
                data["thumbnail_jpeg_base64"] = base64.b64encode(jpeg.tobytes()).decode("ascii")
        return data


def _culprit(trace: FrameTrace, recent: tuple[tuple[int, int, int], ...]) -> int | None:
    """The recent frame whose processing overlapped this frame's wait the most."""
    if trace.t_dequeue == UNSET:
        return None
    best, best_overlap = None, 0
    for frame_id, start, end in recent:
        overlap = min(end, trace.t_dequeue) - max(start, trace.t_capture)
        if overlap > best_overlap:
            best, best_overlap = frame_id, overlap
    return best


def _thumbnail(image: npt.NDArray[np.uint8], width: int) -> npt.NDArray[np.uint8]:
    h, w = image.shape[:2]
    if w <= width:
        return np.array(image, copy=True)
    height = max(round(h * width / w), 1)
    return np.asarray(cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA), np.uint8)


class TailForensics:
    def __init__(
        self,
        k: int = 20,
        *,
        thumb_width: int = 160,
        context: ContextProvider | None = None,
        history: int = 16,
    ) -> None:
        if k <= 0 or thumb_width <= 0 or history <= 0:
            raise ValueError("k, thumb_width and history must be positive")
        self.k = k
        self._thumb_width = thumb_width
        self._context = context
        self._heap: list[tuple[float, int, TailEntry]] = []  # (e2e, frame_id, entry), min-heap
        self._lock = threading.Lock()
        # (frame_id, t_dequeue, t_rules_done) of recent frames, to find what a frame waited for.
        self._recent: deque[tuple[int, int, int]] = deque(maxlen=history)
        self.offered = 0

    def offer(self, trace: FrameTrace, image: npt.NDArray[np.uint8] | None = None) -> bool:
        """Consider a completed frame; True if it is now among the K slowest."""
        self.offered += 1
        if trace.t_capture == UNSET or trace.t_rules_done == UNSET:
            return False
        recent = tuple(self._recent)
        self._recent.append((trace.frame_id, trace.t_dequeue, trace.t_rules_done))
        e2e_ms = (trace.t_rules_done - trace.t_capture) / 1e6
        with self._lock:
            if len(self._heap) >= self.k and e2e_ms <= self._heap[0][0]:
                return False  # the common, cheap path
        entry = self._entry(trace, e2e_ms, recent, image)
        with self._lock:
            item = (e2e_ms, trace.frame_id, entry)
            if len(self._heap) < self.k:
                heapq.heappush(self._heap, item)
            elif e2e_ms > self._heap[0][0]:
                heapq.heapreplace(self._heap, item)
            else:  # pragma: no cover - another thread filled the slot in between
                return False
        return True

    def _entry(
        self,
        trace: FrameTrace,
        e2e_ms: float,
        recent: tuple[tuple[int, int, int], ...],
        image: npt.NDArray[np.uint8] | None,
    ) -> TailEntry:
        durations = trace.durations_ms()
        stages = {s: durations[s] for s in STAGES if s in durations}
        dominant = max(stages, key=lambda s: stages[s]) if stages else DETECT_E2E
        share = stages.get(dominant, e2e_ms) / e2e_ms if e2e_ms > 0 else 0.0
        context: dict[str, float | int | str | None] = {}
        if self._context is not None:
            try:
                context = dict(self._context())
            except Exception:
                context = {}
        return TailEntry(
            frame_id=trace.frame_id,
            e2e_ms=e2e_ms,
            stages_ms=stages,
            dominant_stage=dominant,
            dominant_share=share,
            n_detections=trace.n_detections,
            dropped_before=trace.dropped_before,
            blocked_by=_culprit(trace, recent) if dominant == "queue_wait" else None,
            context=context,
            thumbnail=None if image is None else _thumbnail(image, self._thumb_width),
        )

    def entries(self) -> list[TailEntry]:
        """Kept frames, slowest first."""
        with self._lock:
            items = list(self._heap)
        return [entry for _, _, entry in sorted(items, key=lambda i: (-i[0], i[1]))]

    def report(self, *, thumbnails: bool = True) -> dict[str, Any]:
        entries = self.entries()
        dominant_counts: dict[str, int] = {}
        for entry in entries:
            dominant_counts[entry.dominant_stage] = dominant_counts.get(entry.dominant_stage, 0) + 1
        return {
            "k": self.k,
            "frames_seen": self.offered,
            "dominant_stage_counts": dominant_counts,
            "lines": [entry.summary(rank) for rank, entry in enumerate(entries, start=1)],
            "frames": [entry.to_dict(thumbnails=thumbnails) for entry in entries],
        }
