"""FakeDetector specifics: scripting, latency, injected failures."""

from __future__ import annotations

import numpy as np
import pytest

from edgevision.adapters.detectors.fake_detector import FakeDetector, InjectedFailureError
from edgevision.domain.detections import Detections

IMAGE = np.zeros((48, 64, 3), dtype=np.uint8)


def _run(detector: FakeDetector) -> Detections:
    tensor, meta = detector.preprocess(IMAGE)
    return detector.postprocess(detector.infer(tensor), meta)


def test_sequence_script_is_followed_then_empty() -> None:
    first = Detections.from_arrays([[1, 2, 3, 4]], [0.9], [0])
    second = Detections.from_arrays([[5, 6, 7, 8]], [0.8], [1])
    detector = FakeDetector(script=[first, second])
    assert _run(detector) is first
    assert _run(detector) is second
    assert len(_run(detector)) == 0
    assert detector.calls == 3


def test_callable_script_receives_the_call_index() -> None:
    def script(index: int) -> Detections:
        return Detections.from_arrays([[0, 0, index + 1, index + 1]], [0.5], [index])

    detector = FakeDetector(script=script)
    for index in range(3):
        assert _run(detector).class_ids.tolist() == [index]


def test_latency_uses_the_injected_sleep() -> None:
    slept: list[float] = []
    detector = FakeDetector(latency_ms=[5.0, 0.0, 12.5], sleep=slept.append)
    for _ in range(4):
        _run(detector)
    assert slept == [0.005, 0.0125]


def test_constant_latency() -> None:
    slept: list[float] = []
    detector = FakeDetector(latency_ms=50, sleep=slept.append)
    _run(detector)
    assert slept == [0.05]


def test_injected_failure_at_given_calls() -> None:
    detector = FakeDetector(fail_at={1})
    _run(detector)
    with pytest.raises(InjectedFailureError, match="call 1"):
        _run(detector)
    _run(detector)  # later calls work again
    assert detector.calls == 3


def test_preprocess_rejects_bad_images_and_reports_meta() -> None:
    detector = FakeDetector(input_size=(320, 256))
    tensor, meta = detector.preprocess(IMAGE)
    assert tensor.shape == (1, 3, 256, 320)
    assert (meta.src_w, meta.src_h, meta.input_w, meta.input_h) == (64, 48, 320, 256)
    with pytest.raises(ValueError, match="shape"):
        detector.preprocess(np.zeros((48, 64), dtype=np.uint8))


def test_warmup_counts_and_rejects_negative() -> None:
    detector = FakeDetector()
    detector.warmup(3)
    assert detector.warmup_calls == 3
    assert detector.calls == 0
    with pytest.raises(ValueError, match="non-negative"):
        detector.warmup(-1)
