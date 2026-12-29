"""Golden test: our pipeline vs Ultralytics on the same ONNX file and pixels (REQ-FUN-002).

The golden file is produced by ``scripts/make_golden.py`` in the tools environment, i.e. by
``YOLO(<onnx>).predict`` with the Ultralytics predict defaults. Here the same model file goes
through our own letterbox, ONNX Runtime call, decoding, NMS and box mapping.

Acceptance (plan S2): matched boxes have IoU >= 0.98 and score difference <= 0.01. We check this
per box, which is stricter than the plan's mean IoU, and also require identical counts and
classes. On the build machine the match was exact (0 px, 0 score difference).

Deviation from the plan: the 20 inputs are ``bus.jpg`` (bundled with Ultralytics) and
deterministic variants of it (tests/helpers/golden_inputs.py), not 20 COCO images, because the
COCO image host is not reachable from the build workspace.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from golden_inputs import golden_inputs, image_sha256
from scipy.optimize import linear_sum_assignment

from edgevision.adapters.detectors.model_registry import sha256_file
from edgevision.adapters.detectors.ort_yolo_detector import OrtYoloDetector
from edgevision.domain.detections import Detections
from edgevision.vision.nms import iou_matrix

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "fixtures" / "golden" / "yolo26n_640.json"
MODELS = ROOT / "models"
MIN_IOU = 0.98
MAX_SCORE_DIFF = 0.01

pytestmark = [pytest.mark.model, pytest.mark.req("REQ-FUN-002")]


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(GOLDEN.read_text(encoding="utf-8"))
    return data


@pytest.fixture(scope="module")
def inputs(golden: dict[str, Any]) -> dict[str, np.ndarray]:
    images = golden_inputs()
    assert sorted(images) == sorted(golden["inputs"])
    differ = [k for k, v in golden["inputs"].items() if image_sha256(images[k]) != v["sha256"]]
    if differ:  # different JPEG decoder or resize; tolerances still apply
        warnings.warn(f"input pixels differ from the golden machine: {differ}", stacklevel=1)
    return images


def match(ours: Detections, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hungarian matching on IoU within each class; returns (our idx, ref idx, IoU)."""
    iou = iou_matrix(ours.boxes, ref[:, :4])
    iou[ours.class_ids[:, None] != ref[None, :, 5].astype(np.int32)] = 0.0
    rows, cols = linear_sum_assignment(-iou)
    return rows, cols, iou[rows, cols]


@pytest.mark.parametrize("file_name", ["yolo26n_raw_640.onnx", "yolo26n_end2end_640.onnx"])
def test_matches_ultralytics(
    file_name: str, golden: dict[str, Any], inputs: dict[str, np.ndarray]
) -> None:
    model_path = MODELS / file_name
    if not model_path.exists():
        pytest.skip(f"{model_path} not exported (scripts/export_onnx.py)")
    reference = golden["models"][file_name]
    if sha256_file(model_path) != reference["sha256"]:
        pytest.skip(f"{file_name} differs from the golden model; rerun scripts/make_golden.py")

    detector = OrtYoloDetector(model_path)
    worst_iou, worst_score, total = 1.0, 0.0, 0
    for key, image in inputs.items():
        ref = np.asarray(reference["detections"][key], dtype=np.float64).reshape(-1, 6)
        tensor, meta = detector.preprocess(image)
        ours = detector.postprocess(detector.infer(tensor), meta)
        assert len(ours) == len(ref), key
        if not len(ref):
            continue
        rows, cols, ious = match(ours, ref)
        assert len(rows) == len(ref), key
        score_diff = np.abs(ours.scores[rows] - ref[cols, 4])
        assert float(ious.min()) >= MIN_IOU, key
        assert float(score_diff.max()) <= MAX_SCORE_DIFF, key
        worst_iou = min(worst_iou, float(ious.min()))
        worst_score = max(worst_score, float(score_diff.max()))
        total += len(ref)
    print(
        f"\n[golden] {file_name}: {total} boxes, "
        f"min IoU {worst_iou:.6f}, max score diff {worst_score:.2e}"
    )
    assert total > 50  # the golden set is not trivially empty
