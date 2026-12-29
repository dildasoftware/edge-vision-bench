"""Scripted fake detector for tests (plan §2.3).

* `script`: per-call detections, either a sequence (calls beyond its end return no detections)
  or a function of the call index.
* `latency_ms`: simulated inference time per call, a constant or a per-call sequence; the sleep
  function is injectable so tests can avoid real waiting.
* `fail_at`: call indices at which `infer` raises, to exercise failure handling.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from edgevision.domain.detections import Detections, PreprocessMeta

ScriptFn = Callable[[int], Detections]


class InjectedFailureError(RuntimeError):
    """Raised by `FakeDetector.infer` at the configured call indices."""


class FakeDetector:
    """`Detector` whose outputs and timing are fully scripted."""

    def __init__(
        self,
        *,
        script: Sequence[Detections] | ScriptFn | None = None,
        latency_ms: float | Sequence[float] = 0.0,
        fail_at: Iterable[int] = (),
        input_size: tuple[int, int] = (640, 640),
        sleep: Callable[[float], None] = time.sleep,
        name: str = "fake",
    ) -> None:
        width, height = input_size
        if width <= 0 or height <= 0:
            raise ValueError("input_size must be positive")
        self._script = script
        self._latency_ms = latency_ms
        self._fail_at = frozenset(fail_at)
        self._input_size = (width, height)
        self._sleep = sleep
        self._name = name
        self._tensor = np.zeros((1, 3, height, width), dtype=np.float32)
        self.calls = 0
        self.warmup_calls = 0

    # -- Detector properties ----------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def precision(self) -> str:
        return "fp32"

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    @property
    def active_provider(self) -> str:
        return "FakeExecutionProvider"

    # -- Detector methods -------------------------------------------------------------------

    def warmup(self, n: int) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self.warmup_calls += n

    def preprocess(
        self, image: npt.NDArray[np.uint8]
    ) -> tuple[npt.NDArray[np.float32], PreprocessMeta]:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("image must be a uint8 array of shape (H, W, 3)")
        width, height = self._input_size
        meta = PreprocessMeta(
            scale=1.0,
            pad_x=0.0,
            pad_y=0.0,
            src_w=int(image.shape[1]),
            src_h=int(image.shape[0]),
            input_w=width,
            input_h=height,
        )
        return self._tensor, meta

    def infer(self, tensor: npt.NDArray[np.float32]) -> Sequence[npt.NDArray[Any]]:
        index = self.calls
        self.calls += 1
        if index in self._fail_at:
            raise InjectedFailureError(f"{self._name}: injected failure at call {index}")
        latency = self._latency_for(index)
        if latency > 0:
            self._sleep(latency / 1000.0)
        # The raw output carries the call index so postprocess returns the matching script entry.
        return [np.array([index], dtype=np.int64)]

    def postprocess(self, raw: Sequence[npt.NDArray[Any]], meta: PreprocessMeta) -> Detections:
        index = int(raw[0][0])
        if self._script is None:
            return Detections.empty()
        if callable(self._script):
            return self._script(index)
        return self._script[index] if index < len(self._script) else Detections.empty()

    def _latency_for(self, index: int) -> float:
        if isinstance(self._latency_ms, int | float):
            return float(self._latency_ms)
        return float(self._latency_ms[index]) if index < len(self._latency_ms) else 0.0
