"""COCO mapping and the pycocotools evaluation path, checked with an oracle detector."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from edgevision.adapters.detectors.fake_detector import FakeDetector
from edgevision.bench.accuracy import VAL_PARAMS, evaluate_coco
from edgevision.bench.coco import (
    COCO80_TO_91,
    category_ids_from_annotations,
    yolo_labels_to_coco,
)
from edgevision.domain.detections import Detections

NAMES_80 = [f"class {i}" for i in range(80)]


def test_coco80_to_91_matches_the_published_mapping() -> None:
    assert len(COCO80_TO_91) == 80
    assert len(set(COCO80_TO_91)) == 80
    unused = sorted(set(range(1, 91)) - set(COCO80_TO_91))
    assert unused == [12, 26, 29, 30, 45, 66, 68, 69, 71, 83]


def test_category_ids_match_by_name_and_reject_mismatches() -> None:
    annotations = {"categories": [{"id": 7, "name": "traffic_light"}, {"id": 1, "name": "Person"}]}
    assert category_ids_from_annotations(annotations, ["person", "traffic light"]) == [1, 7]
    with pytest.raises(ValueError, match="not in the annotation file"):
        category_ids_from_annotations(annotations, ["person", "dog"])


def test_val_params_are_the_ultralytics_validation_settings() -> None:
    assert (VAL_PARAMS.conf_threshold, VAL_PARAMS.iou_threshold, VAL_PARAMS.max_det) == (
        0.001,
        0.7,
        300,
    )
    assert VAL_PARAMS.multi_label


def write_dataset(root: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Two images with YOLO labels, converted to a COCO ground-truth file."""
    images, labels = root / "images", root / "labels"
    images.mkdir()
    labels.mkdir()
    for stem, (w, h) in {"000000000007": (200, 100), "000000000003": (120, 160)}.items():
        cv2.imwrite(str(images / f"{stem}.png"), np.full((h, w, 3), 90, np.uint8))
    (labels / "000000000007.txt").write_text(
        "0 0.25 0.5 0.2 0.4\n2 0.75 0.5 0.3 0.6\n", encoding="utf-8"
    )
    (labels / "000000000003.txt").write_text("11 0.5 0.5 0.5 0.25\n", encoding="utf-8")
    gt = yolo_labels_to_coco(images, labels, NAMES_80)
    path = root / "instances.json"
    path.write_text(json.dumps(gt), encoding="utf-8")
    return images, path, gt


def test_yolo_labels_convert_to_coco_pixels(tmp_path: Path) -> None:
    _, _, gt = write_dataset(tmp_path)
    assert sorted(i["id"] for i in gt["images"]) == [3, 7]  # ids from COCO-style file names
    boxes = {(a["image_id"], a["category_id"]): a["bbox"] for a in gt["annotations"]}
    assert boxes[(7, 1)] == pytest.approx([30, 30, 40, 40])  # cx .25, w .2 of a 200x100 image
    assert boxes[(7, 3)] == pytest.approx([120, 20, 60, 60])
    assert boxes[(3, 13)] == pytest.approx([30, 60, 60, 40])  # class 11 -> COCO id 13
    assert len(gt["categories"]) == 80


def oracle(gt: dict[str, Any], *, shift: float = 0.0) -> FakeDetector:
    """A detector that returns the ground truth (optionally shifted), images in id order."""
    to_class = {cat: index for index, cat in enumerate(COCO80_TO_91)}
    script = []
    for image in sorted(gt["images"], key=lambda i: i["id"]):
        anns = [a for a in gt["annotations"] if a["image_id"] == image["id"]]
        boxes = [[x + shift, y, x + w + shift, y + h] for x, y, w, h in (a["bbox"] for a in anns)]
        script.append(
            Detections.from_arrays(
                np.asarray(boxes, np.float32).reshape(-1, 4),
                np.full(len(anns), 0.9, np.float32),
                [to_class[a["category_id"]] for a in anns],
            )
        )
    return FakeDetector(script=script, input_size=(64, 64))


def test_a_perfect_detector_scores_map_one(tmp_path: Path) -> None:
    images, annotations, gt = write_dataset(tmp_path)
    out = tmp_path / "dets.json"
    result = evaluate_coco(oracle(gt), NAMES_80, images, annotations, detections_out=out)
    assert result.images == 2
    assert result.detections == 3
    assert result.stats["map50_95"] == pytest.approx(1.0)
    assert result.stats["map50"] == pytest.approx(1.0)
    written = json.loads(out.read_text(encoding="utf-8"))
    assert {d["category_id"] for d in written} == {1, 3, 13}
    assert all(len(d["bbox"]) == 4 for d in written)  # x, y, w, h


def test_shifted_boxes_lose_strict_ious_but_keep_map50(tmp_path: Path) -> None:
    images, annotations, gt = write_dataset(tmp_path)
    # A 6 px shift of a 40 px box: IoU about 0.74, so it counts at 0.5 but fails at 0.75.
    result = evaluate_coco(oracle(gt, shift=6.0), NAMES_80, images, annotations)
    assert result.stats["map50"] == pytest.approx(1.0)
    assert 0.2 < result.stats["map50_95"] < 0.9


def test_no_detections_scores_zero(tmp_path: Path) -> None:
    images, annotations, _ = write_dataset(tmp_path)
    result = evaluate_coco(FakeDetector(input_size=(64, 64)), NAMES_80, images, annotations)
    assert result.detections == 0
    assert result.stats["map50_95"] == 0.0


def test_max_images_limits_the_evaluated_set(tmp_path: Path) -> None:
    images, annotations, gt = write_dataset(tmp_path)
    result = evaluate_coco(oracle(gt), NAMES_80, images, annotations, max_images=1)
    assert result.images == 1
    assert result.stats["map50_95"] == pytest.approx(1.0)  # image 3 only, perfectly detected
