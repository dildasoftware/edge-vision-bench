"""Quantize an exported FP32 model to INT8 and register it in models/local/manifest.json (plan S5).

    uv run python scripts/quantize.py --model models/yolo26n_end2end_640.onnx \\
        --calib data/calib/calib_300_seed42 --per-channel --calib-method minmax
    uv run python scripts/quantize.py --model models/yolo26n_end2end_640.onnx --dynamic

INT8 files depend on the local calibration images, so they and their manifest live in
``models/local/`` (git-ignored); the committed ``models/manifest.json`` stays FP32-only and the
working tree stays clean for benchmark runs. The FP32 source is checked against its manifest
first. The new entry copies the FP32 entry (head, input size, class names, licence) and adds the
precision, the quantization settings, the source hash and the calibration set's ``calib.json``
hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from edgevision.adapters.detectors.model_registry import MANIFEST_NAME, sha256_file, verify_model
from edgevision.bench.quantize import (
    ACTIVATIONS,
    CALIB_METHODS,
    RECIPES,
    quantize_dynamic_model,
    quantize_static_model,
    variant_name,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calib", type=Path, help="folder written by make_calib_set.py")
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--calib-method", choices=CALIB_METHODS, default="minmax")
    parser.add_argument("--dynamic", action="store_true", help="dynamic INT8 (negative control)")
    parser.add_argument("--full-head", action="store_true", help="ablation: quantize the head too")
    parser.add_argument(
        "--activations", choices=ACTIVATIONS, default="u8", help="u8 = U8S8 (default), s8 = S8S8"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="default: models/local next to the FP32 model"
    )
    parser.add_argument(
        "--recipe", choices=sorted(RECIPES), default=None,
        help="mixed precision: keep these parts in FP32 (see bench.quantize.RECIPES)",
    )  # fmt: skip
    args = parser.parse_args()

    verify_model(args.model)  # refuse to quantize a file that does not match its manifest
    source_manifest = json.loads((args.model.parent / MANIFEST_NAME).read_text(encoding="utf-8"))
    base = source_manifest["models"][args.model.name]
    out_dir: Path = args.out_dir or args.model.parent / "local"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_NAME
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"comment": "local INT8 variants written by scripts/quantize.py", "models": {}}
    )
    stem = args.model.stem

    if args.dynamic:
        out = out_dir / f"{stem}_int8_dynamic.onnx"
        info = quantize_dynamic_model(args.model, out, per_channel=args.per_channel)
    else:
        if args.calib is None:
            raise SystemExit("--calib is required for static quantization")
        names = (args.calib / "list.txt").read_text(encoding="utf-8").split()
        images = [args.calib / n for n in names]
        out = out_dir / variant_name(
            stem,
            per_channel=args.per_channel,
            method=args.calib_method,
            n_images=len(images),
            exclude_head=not args.full_head,
            activations=args.activations,
            recipe=args.recipe,
        )
        info = quantize_static_model(
            args.model,
            out,
            images,
            per_channel=args.per_channel,
            method=args.calib_method,
            exclude_head=not args.full_head,
            activations=args.activations,
            keep_float=RECIPES[args.recipe] if args.recipe else (),
        )
        if args.recipe:
            info["quantization"]["recipe"] = args.recipe
        calib_json = args.calib / "calib.json"
        info["quantization"]["calibration_set_sha256"] = hashlib.sha256(
            calib_json.read_bytes()
        ).hexdigest()

    entry = {
        key: base[key]
        for key in ("head", "imgsz", "opset", "inputs", "outputs", "class_names", "license")
        if key in base
    }
    entry.update(info)
    entry["sha256"] = sha256_file(out)
    entry["bytes"] = out.stat().st_size
    entry["source_sha256"] = base["sha256"]
    manifest["models"][out.name] = entry
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{out}: {entry['bytes'] / 1e6:.1f} MB, {info['quantization']}")


if __name__ == "__main__":
    main()
