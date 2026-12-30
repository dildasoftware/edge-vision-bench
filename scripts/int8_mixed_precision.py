"""INT8 accuracy recovery: which parts of YOLO26n must stay in FP32? (Sprint 5 follow-up)

Quantizes the FP32 model once per configuration (U8S8, per-channel, QDQ, head decode in FP32 as
in ADR-0009), keeping the nodes that match the configuration's regular expressions in FP32,
then scores every variant with the same COCO subset and reports the mAP drop vs FP32:

    uv run python scripts/int8_mixed_precision.py --model models/yolo26n_end2end_640.onnx \\
        --calib data/calib/calib_100_seed42 --images data/coco/val2017 \\
        --annotations data/coco/annotations/instances_val2017.json --max-images 500

Accuracy depends on the arithmetic, not on the CPU, so this screening can run anywhere; the
chosen recipe is then confirmed on full val2017 and timed on the target laptop.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from edgevision.adapters.detectors.model_registry import MANIFEST_NAME, sha256_file, verify_model
from edgevision.adapters.detectors.ort_session import SessionConfig
from edgevision.adapters.detectors.ort_yolo_detector import OrtYoloDetector
from edgevision.bench.accuracy import VAL_PARAMS, evaluate_coco
from edgevision.bench.coco import list_images
from edgevision.bench.quantize import quantize_static_model

# name -> (calibration method, regular expressions of nodes kept in FP32)
CONFIGS: dict[str, tuple[str, list[str]]] = {
    "baseline": ("minmax", []),
    "percentile": ("percentile", []),
    "fp32_stem": ("minmax", [r"^/model\.0/"]),
    "fp32_attn_10": ("minmax", [r"^/model\.10/"]),
    "fp32_attn_22": ("minmax", [r"^/model\.22/"]),
    "fp32_attn_both": ("minmax", [r"^/model\.(10|22)/"]),
    "fp32_head_box": ("minmax", [r"^/model\.23/(one2one_)?cv2\."]),
    "fp32_head_cls": ("minmax", [r"^/model\.23/(one2one_)?cv3\."]),
    "fp32_head_all": ("minmax", [r"^/model\.23/"]),
    "fp32_head_last": ("minmax", [r"^/model\.23/.*cv[23]\.\d\.2/Conv$"]),
    "fp32_neck_head": ("minmax", [r"^/model\.(1[6-9]|2[0-3])/"]),
    "stem_head_cls": ("minmax", [r"^/model\.0/", r"^/model\.23/(one2one_)?cv3\."]),
    "stem_head_all": ("minmax", [r"^/model\.0/", r"^/model\.23/"]),
    "pct_stem": ("percentile", [r"^/model\.0/"]),
    "pct_stem_head_cls": ("percentile", [r"^/model\.0/", r"^/model\.23/(one2one_)?cv3\."]),
    "pct_stem_head_all": ("percentile", [r"^/model\.0/", r"^/model\.23/"]),
}


def evaluate(model: Path, args: argparse.Namespace, precision: str) -> float:
    detector = OrtYoloDetector(
        model, params=VAL_PARAMS, session_config=SessionConfig(intra_op_threads=args.threads)
    )
    result = evaluate_coco(
        detector,
        detector.class_names,
        args.images,
        args.annotations,
        max_images=args.max_images,
        precision=precision,
    )
    return round(result.stats["map50_95"] * 100, 2)


def register(out: Path, base: dict[str, object], info: dict[str, object]) -> None:
    """Add the experimental variant to the manifest next to it, so the detector accepts it."""
    path = out.parent / MANIFEST_NAME
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"models": {}}
    manifest["models"][out.name] = {
        **base,
        **info,
        "sha256": sha256_file(out),
        "bytes": out.stat().st_size,
    }
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calib", type=Path, required=True, help="calibration set folder")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--configs", nargs="*", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--out", type=Path, default=Path("runs/int8"))
    args = parser.parse_args()

    verify_model(args.model)
    base = json.loads((args.model.parent / MANIFEST_NAME).read_text(encoding="utf-8"))
    base_entry = base["models"][args.model.name]
    calib = list_images(args.calib)
    args.out.mkdir(parents=True, exist_ok=True)
    fp32 = evaluate(args.model, args, "fp32")
    print(f"{'fp32':16s} mAP50-95 {fp32:6.2f}")
    rows = [{"config": "fp32", "map50_95": fp32, "drop": 0.0}]
    for name in args.configs:
        method, keep = CONFIGS[name]
        out = args.out / f"{args.model.stem}_{name}.onnx"
        start = time.perf_counter()
        info = quantize_static_model(args.model, out, calib, method=method, keep_float=keep)
        register(out, base_entry, info)
        score = evaluate(out, args, "int8")
        row = {
            "config": name,
            "method": method,
            "keep_float": keep,
            "kept_float_nodes": info["quantization"]["kept_float_nodes"],
            "map50_95": score,
            "drop": round(fp32 - score, 2),
            "bytes": out.stat().st_size,
            "seconds": round(time.perf_counter() - start, 1),
        }
        rows.append(row)
        print(
            f"{name:16s} mAP50-95 {score:6.2f}  drop {row['drop']:5.2f}"
            f"  fp32 nodes {row['kept_float_nodes']:3d}  {row['bytes'] / 1e6:.1f} MB"
        )
    report = {
        "model": args.model.name,
        "calibration": str(args.calib),
        "calibration_images": len(calib),
        "images": args.max_images,
        "rows": rows,
    }
    path = args.out / f"{args.model.stem}_mixed_precision.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(path)


if __name__ == "__main__":
    main()
