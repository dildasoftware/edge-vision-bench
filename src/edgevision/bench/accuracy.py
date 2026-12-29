"""COCO-style accuracy (mAP) of a detector with pycocotools (plan Experiment A, REQ-PERF-003).

* Evaluation follows Ultralytics' *validation* settings, not its predict defaults: conf 0.001,
  IoU 0.7, max_det 300 and multi-label NMS for the raw head (read from ultralytics/cfg/default.yaml
  and models/yolo/detect/val.py, 8.4.265). COCOeval then keeps the 100 best detections per image,
  as in the standard protocol.
* The model runs through our own pipeline (letterbox, ONNX Runtime, decode, NMS, box mapping), so
  this is also a correctness test of that pipeline (plan S5: FP32 must land within 1.0 point of
  the published mAP).
* Ultralytics turns rectangular batches off for static ONNX models (engine/validator.py), so its
  ONNX validation also sees a square 640x640 letterbox, like ours. The published numbers use
  Ultralytics' own metric; pycocotools scores the same detections slightly differently (about
  half a point for YOLO26n on val2017, per the Ultralytics blog).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edgevision.bench.coco import category_ids_from_annotations
from edgevision.ports.interfaces import Detector
from edgevision.vision.yolo_decode import DecodeParams

VAL_PARAMS = DecodeParams(conf_threshold=0.001, iou_threshold=0.7, max_det=300, multi_label=True)
STAT_NAMES = (
    "map50_95", "map50", "map75", "map_small", "map_medium", "map_large",
    "ar1", "ar10", "ar100", "ar_small", "ar_medium", "ar_large",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class AccuracyResult:
    model: str
    precision: str
    images: int
    detections: int
    seconds: float
    stats: dict[str, float]
    annotations_sha256: str
    params: dict[str, float | int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def detect_images(
    detector: Detector,
    images: Sequence[tuple[int, Path]],
    category_ids: Sequence[int],
) -> list[dict[str, Any]]:
    """Run the detector on each image; COCO result dicts (``bbox`` = x, y, w, h)."""
    results: list[dict[str, Any]] = []
    for image_id, path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot read {path}")
        tensor, meta = detector.preprocess(np.asarray(image, dtype=np.uint8))
        detections = detector.postprocess(detector.infer(tensor), meta)
        for (x1, y1, x2, y2), score, cls in zip(
            detections.boxes.tolist(),
            detections.scores.tolist(),
            detections.class_ids.tolist(),
            strict=True,
        ):
            results.append(
                {
                    "image_id": image_id,
                    "category_id": category_ids[cls],
                    "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)],
                    "score": round(score, 5),
                }
            )
    return results


def evaluate_coco(
    detector: Detector,
    class_names: Sequence[str],
    images_dir: Path,
    annotations: Path,
    *,
    max_images: int | None = None,
    detections_out: Path | None = None,
    precision: str = "fp32",
) -> AccuracyResult:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(annotations))
    ann_data = json.loads(annotations.read_text(encoding="utf-8"))
    category_ids = category_ids_from_annotations(ann_data, class_names)
    image_ids = sorted(gt.getImgIds())
    if max_images is not None:
        image_ids = image_ids[:max_images]
    images = [(i, images_dir / gt.loadImgs(i)[0]["file_name"]) for i in image_ids]

    start = time.perf_counter()
    results = detect_images(detector, images, category_ids)
    seconds = time.perf_counter() - start
    if detections_out is not None:
        detections_out.parent.mkdir(parents=True, exist_ok=True)
        detections_out.write_text(json.dumps(results), encoding="utf-8")

    stats = dict.fromkeys(STAT_NAMES, 0.0)
    if results:
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.loadRes(results)
            evaluator = COCOeval(gt, dt, "bbox")
            evaluator.params.imgIds = image_ids
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        stats = {name: float(v) for name, v in zip(STAT_NAMES, evaluator.stats, strict=True)}
    return AccuracyResult(
        model=detector.name,
        precision=precision,
        images=len(images),
        detections=len(results),
        seconds=round(seconds, 3),
        stats=stats,
        annotations_sha256=_sha256(annotations),
        params={
            "conf_threshold": VAL_PARAMS.conf_threshold,
            "iou_threshold": VAL_PARAMS.iou_threshold,
            "max_det": VAL_PARAMS.max_det,
            "multi_label": int(VAL_PARAMS.multi_label),
        },
    )
