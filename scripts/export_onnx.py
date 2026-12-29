"""Export YOLO26n to ONNX and write models/manifest.json (tools environment only).

Two heads are exported from the same weights (ADR-0004):

* ``raw``     -- ``nms=None``: raw one-to-many predictions, NMS is done by our postprocess.
* ``end2end`` -- ``nms=False``: NMS-free one-to-one head.

Usage (from the repository root, inside the tools environment):

    python scripts/export_onnx.py --imgsz 640

The manifest records, for every exported file, its SHA-256, size, input/output signatures read
back with ONNX Runtime, the class names and the exact tool versions. The runtime refuses to load a
model whose hash does not match (REQ-SEC-002).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
from pathlib import Path
from typing import Any

WEIGHTS_RELEASE = "v8.4.0"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/{release}/{name}"
HEADS = {"raw": None, "end2end": False}  # head name -> Ultralytics `nms` export argument
VOLATILE_METADATA = {"date"}  # export timestamp; the only field that differs between two exports


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def strip_volatile_metadata(path: Path) -> None:
    """Remove metadata that changes on every export so the file is byte-reproducible.

    Two exports of the same weights differ only in the ``date`` metadata field (graph and weights
    are identical), which would make the SHA-256 in the manifest impossible to reproduce.
    """
    import onnx

    model = onnx.load(str(path))
    kept = [prop for prop in model.metadata_props if prop.key not in VOLATILE_METADATA]
    del model.metadata_props[:]
    model.metadata_props.extend(kept)
    onnx.save(model, str(path))


def onnx_signature(path: Path) -> dict[str, Any]:
    """Read input/output names, shapes and types back from the exported file."""
    import onnx
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    model = onnx.load(str(path), load_external_data=False)
    return {
        "opset": max(op.version for op in model.opset_import if op.domain in ("", "ai.onnx")),
        "inputs": [
            {"name": i.name, "shape": i.shape, "type": i.type} for i in session.get_inputs()
        ],
        "outputs": [
            {"name": o.name, "shape": o.shape, "type": o.type} for o in session.get_outputs()
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", default="yolo26n.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    import onnx
    import onnxruntime
    import torch
    import ultralytics
    from ultralytics import YOLO, settings
    from ultralytics.utils.downloads import attempt_download_asset

    settings.update({"sync": False})  # no usage analytics from this machine

    models_dir: Path = args.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    weights = Path(attempt_download_asset(models_dir / args.weights, release=WEIGHTS_RELEASE))
    stem = Path(args.weights).stem

    manifest_path = models_dir / "manifest.json"
    manifest: dict[str, Any] = {"schema_version": 1, "models": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    for head, nms in HEADS.items():
        model = YOLO(str(weights))
        exported = Path(
            model.export(
                format="onnx",
                imgsz=args.imgsz,
                nms=nms,
                dynamic=False,
                batch=1,
                device="cpu",
            )
        )
        target = models_dir / f"{stem}_{head}_{args.imgsz}.onnx"
        shutil.move(str(exported), target)
        strip_volatile_metadata(target)
        manifest["models"][target.name] = {
            "sha256": sha256_of(target),
            "bytes": target.stat().st_size,
            "head": head,
            "imgsz": [args.imgsz, args.imgsz],
            **onnx_signature(target),
            "class_names": [model.names[i] for i in sorted(model.names)],
            "license": "AGPL-3.0 (Ultralytics YOLO26 weights)",
            "source_weights": {
                "name": weights.name,
                "url": WEIGHTS_URL.format(release=WEIGHTS_RELEASE, name=weights.name),
                "sha256": sha256_of(weights),
            },
            "export": {
                "nms": nms,
                "dynamic": False,
                "batch": 1,
                "device": "cpu",
                "ultralytics": ultralytics.__version__,
                "torch": torch.__version__,
                "onnx": onnx.__version__,
                "onnxruntime": onnxruntime.__version__,
                "python": platform.python_version(),
            },
        }
        print(f"{target}: {manifest['models'][target.name]['outputs']}")

    manifest["generated_by"] = "scripts/export_onnx.py"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )  # LF on Windows too
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
