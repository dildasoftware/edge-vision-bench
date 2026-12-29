"""Detector contract (plan §2.1). Every detector adapter is added to DETECTORS."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from tiny_onnx import write_manifest, yolo_like_model

from edgevision.adapters.detectors.fake_detector import FakeDetector
from edgevision.adapters.detectors.ort_yolo_detector import OrtYoloDetector
from edgevision.domain.detections import Detections
from edgevision.ports.interfaces import Detector

DetectorFactory = Callable[[Path], Detector]


def _tiny_ort_detector(head: str, folder: Path) -> Detector:
    """OrtYoloDetector on a synthetic ONNX model with a verified manifest (no real weights)."""
    if head == "raw":
        pred = np.zeros((1, 6, 3), dtype=np.float32)
        pred[0, :, 0] = (32, 32, 20, 20, 0.9, 0.0)
        pred[0, :, 1] = (-5, 60, 30, 30, 0.0, 0.6)  # partly outside: must be clipped
    else:
        pred = np.zeros((1, 3, 6), dtype=np.float32)
        pred[0, 0] = (22, 22, 42, 42, 0.9, 0)
        pred[0, 1] = (-10, 50, 20, 70, 0.6, 1)
    path = yolo_like_model(folder / f"tiny_{head}.onnx", pred, input_size=(64, 48))
    write_manifest(path, head=head, class_names=["a", "b"])
    return OrtYoloDetector(path)


DETECTORS: dict[str, DetectorFactory] = {
    "fake": lambda _: FakeDetector(
        script=[Detections.from_arrays([[10, 20, 50, 60], [0, 0, 159, 119]], [0.9, 0.4], [0, 2])],
        input_size=(320, 256),
    ),
    "ort_raw": lambda folder: _tiny_ort_detector("raw", folder),
    "ort_end2end": lambda folder: _tiny_ort_detector("end2end", folder),
}

IMAGE = np.random.default_rng(0).integers(0, 256, size=(120, 160, 3), dtype=np.uint8)


@pytest.fixture(params=sorted(DETECTORS))
def detector(request: pytest.FixtureRequest, tmp_path: Path) -> Detector:
    return DETECTORS[request.param](tmp_path)


def test_conforms_to_the_port(detector: Detector) -> None:
    assert isinstance(detector, Detector)
    assert detector.name
    assert detector.precision
    assert detector.active_provider
    width, height = detector.input_size
    assert width > 0
    assert height > 0


def test_preprocess_returns_contiguous_nchw_float_tensor_in_unit_range(detector: Detector) -> None:
    tensor, meta = detector.preprocess(IMAGE)
    width, height = detector.input_size
    assert tensor.dtype == np.float32
    assert tensor.shape == (1, 3, height, width)
    assert tensor.flags.c_contiguous
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0
    assert (meta.src_w, meta.src_h) == (160, 120)
    assert (meta.input_w, meta.input_h) == (width, height)


def test_full_cycle_returns_detections_inside_the_source_image(detector: Detector) -> None:
    detector.warmup(2)
    tensor, meta = detector.preprocess(IMAGE)
    raw = detector.infer(tensor)
    assert len(raw) >= 1
    assert all(isinstance(output, np.ndarray) for output in raw)
    detections = detector.postprocess(raw, meta)
    assert isinstance(detections, Detections)
    if len(detections):
        assert float(detections.boxes[:, [0, 2]].min()) >= 0.0
        assert float(detections.boxes[:, [1, 3]].min()) >= 0.0
        assert float(detections.boxes[:, [0, 2]].max()) <= meta.src_w
        assert float(detections.boxes[:, [1, 3]].max()) <= meta.src_h
        assert float(detections.scores.min()) >= 0.0
        assert float(detections.scores.max()) <= 1.0
