"""Record Ultralytics predictions on the exported ONNX models as golden data (tools env only).

    python scripts/make_golden.py

For every model in models/manifest.json and every input from tests/helpers/golden_inputs.py this
runs ``YOLO(<onnx>).predict`` with the Ultralytics predict defaults (conf 0.25, IoU 0.5,
max_det 1000 -- read from ultralytics/cfg/default.yaml and utils/__init__.py of 8.4.265) and
writes tests/fixtures/golden/yolo26n_640.json. The golden test then runs our own pipeline on the
same model file and the same pixels and compares.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "helpers"))

from golden_inputs import golden_inputs, image_sha256  # noqa: E402

CONF, IOU, MAX_DET = 0.25, 0.5, 1000


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "tests" / "fixtures" / "golden" / "yolo26n_640.json"
    )
    args = parser.parse_args()

    import ultralytics
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    manifest = json.loads((args.models_dir / "manifest.json").read_text(encoding="utf-8"))
    inputs = golden_inputs()

    golden: dict[str, Any] = {
        "generated_by": "scripts/make_golden.py",
        "ultralytics": ultralytics.__version__,
        "params": {"conf": CONF, "iou": IOU, "max_det": MAX_DET, "imgsz": 640},
        "inputs": {
            key: {"shape": list(image.shape), "sha256": image_sha256(image)}
            for key, image in inputs.items()
        },
        "models": {},
    }
    for file_name in sorted(manifest["models"]):
        path = args.models_dir / file_name
        model = YOLO(str(path), task="detect")
        per_input: dict[str, list[list[float]]] = {}
        for key, image in inputs.items():
            result = model.predict(
                image, imgsz=640, conf=CONF, iou=IOU, max_det=MAX_DET, device="cpu", verbose=False
            )[0]
            boxes = result.boxes
            rows = [
                [*map(float, xyxy), float(score), int(cls)]
                for xyxy, score, cls in zip(
                    boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True
                )
            ]
            per_input[key] = rows
        golden["models"][file_name] = {"sha256": sha256_of(path), "detections": per_input}
        counts = [len(v) for v in per_input.values()]
        print(f"{file_name}: {sum(counts)} detections over {len(counts)} inputs")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
