"""COCO helpers: class-id mapping and a YOLO-label converter for small smoke datasets.

The model predicts 80 contiguous class indices; COCO annotation files use 80 category ids out of
1..90 (ten ids are unused). The mapping below equals Ultralytics' ``coco80_to_coco91_class()``
(read from the 8.4.265 source, Sprint 5). `category_ids_from_annotations` derives the same
mapping from an annotation file, so a mismatch between the model's class names and the dataset is
caught instead of silently scoring the wrong classes.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2

COCO80_TO_91: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27,
    28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80,
    81, 82, 84, 85, 86, 87, 88, 89, 90,
)  # fmt: skip

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


def _normalise(name: str) -> str:
    return name.strip().lower().replace("_", " ")


def category_ids_from_annotations(
    annotations: dict[str, Any], class_names: Sequence[str]
) -> list[int]:
    """Category id for each model class, matched by name; raises on any mismatch."""
    by_name = {_normalise(c["name"]): int(c["id"]) for c in annotations["categories"]}
    missing = [n for n in class_names if _normalise(n) not in by_name]
    if missing:
        raise ValueError(f"model classes not in the annotation file: {missing[:5]}")
    return [by_name[_normalise(n)] for n in class_names]


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def yolo_labels_to_coco(
    images_dir: Path, labels_dir: Path, class_names: Sequence[str]
) -> dict[str, Any]:
    """Build a COCO ground-truth dict from YOLO txt labels (``cls cx cy w h``, normalised).

    Meant for small smoke sets such as Ultralytics' coco128. Image ids are taken from COCO-style
    file names (``000000000612.jpg`` -> 612) when possible, otherwise numbered from 1.
    """
    if len(class_names) != len(COCO80_TO_91):
        raise ValueError("expected the 80 COCO class names")
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for index, path in enumerate(list_images(images_dir), start=1):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"cannot read {path}")
        height, width = image.shape[:2]
        image_id = int(path.stem) if path.stem.isdigit() else index
        images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
        label = labels_dir / f"{path.stem}.txt"
        if not label.exists():
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:5])
            box = [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height]
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": COCO80_TO_91[cls],
                    "bbox": [round(v, 3) for v in box],
                    "area": round(box[2] * box[3], 3),
                    "iscrowd": 0,
                }
            )
    categories = [
        {"id": cid, "name": name} for cid, name in zip(COCO80_TO_91, class_names, strict=True)
    ]
    return {"images": images, "annotations": annotations, "categories": categories}


def write_json(data: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path
