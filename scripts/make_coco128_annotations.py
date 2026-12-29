"""Build a COCO ground-truth file for Ultralytics' coco128 smoke set (YOLO txt labels -> JSON).

    uv run python scripts/make_coco128_annotations.py --root data/coco128

coco128 is 128 COCO train2017 images with YOLO labels, published as a GitHub release asset of
ultralytics/assets (coco128.zip, GPL-3.0 per its README). It is a smoke set for the tool chain
only; official accuracy comes from COCO val2017 (docs/benchmark-protocol.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from edgevision.adapters.detectors.model_registry import MANIFEST_NAME
from edgevision.bench.coco import write_json, yolo_labels_to_coco


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/coco128"))
    parser.add_argument("--models", type=Path, default=Path("models"), help="for the class names")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    manifest = json.loads((args.models / MANIFEST_NAME).read_text(encoding="utf-8"))
    names = next(iter(manifest["models"].values()))["class_names"]
    gt = yolo_labels_to_coco(
        args.root / "images" / "train2017", args.root / "labels" / "train2017", names
    )
    out = write_json(gt, args.out or args.root / "annotations_coco128.json")
    print(f"{out}: {len(gt['images'])} images, {len(gt['annotations'])} boxes")


if __name__ == "__main__":
    main()
