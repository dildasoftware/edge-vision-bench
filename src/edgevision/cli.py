"""Command-line entry point (`edgevision`).

Commands so far: `version` (Sprint 0), `verify-model` (Sprint 2), `run --headless` (Sprint 3),
`eval`, `bench` and `report` (Sprint 5). The web dashboard behind plain `run` arrives in Sprint 7
and `envelope` in Sprint 8 (plan §2.3).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from edgevision import __version__

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_INTEGRITY = 3
EXIT_BACKEND = 4


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="edgevision",
        description="Offline, low-latency edge object detection with latency profiling.",
    )
    parser.add_argument("--version", action="version", version=f"edgevision {__version__}")
    subcommands = parser.add_subparsers(dest="command", metavar="<command>")
    subcommands.add_parser("version", help="print the package version and exit")
    verify = subcommands.add_parser(
        "verify-model", help="check a model file against models/manifest.json (SHA-256)"
    )
    verify.add_argument("model", type=Path, help="path to the .onnx file")
    verify.add_argument(
        "--manifest", type=Path, default=None, help="manifest path (default: next to the model)"
    )
    run = subcommands.add_parser("run", help="run the pipeline")
    run.add_argument("--config", type=Path, default=None, help="YAML config file")
    run.add_argument("--source", default=None, help="override source.uri")
    run.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set detector.provider=cpu (repeatable)",
    )
    run.add_argument("--headless", action="store_true", help="no web UI; 1 Hz console summary")
    run.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    run.add_argument(
        "--summary-jsonl", type=Path, default=None, help="also write the 1 Hz summaries as JSONL"
    )
    run.add_argument("--quiet", action="store_true", help="print only state changes and the end")
    run.add_argument(
        "--forensics-out",
        type=Path,
        default=None,
        help="write the K slowest frames (stage breakdown, thumbnails) as JSON at the end",
    )
    evaluate = subcommands.add_parser("eval", help="COCO mAP of one model (pycocotools)")
    evaluate.add_argument("model", type=Path, help="path to the .onnx file")
    evaluate.add_argument("--images", type=Path, required=True, help="image folder")
    evaluate.add_argument("--annotations", type=Path, required=True, help="COCO instances JSON")
    evaluate.add_argument("--max-images", type=int, default=None)
    evaluate.add_argument("--threads", type=int, default=0, help="intra-op threads (0 = ORT)")
    evaluate.add_argument("--out", type=Path, default=None, help="write the result as JSON")
    bench = subcommands.add_parser("bench", help="run a benchmark plan (ABAB, manifest, report)")
    bench.add_argument("--plan", type=Path, required=True, help="benchmark plan YAML")
    bench.add_argument(
        "--out",
        type=Path,
        default=None,
        help="results root (default: results/bench, or runs/bench with --quick)",
    )
    bench.add_argument("--budgets", type=Path, default=None, help="budgets YAML (default: plan's)")
    bench.add_argument(
        "--quick", action="store_true", help="dry run with tiny limits; not a valid benchmark"
    )
    bench.add_argument(
        "--no-accuracy", action="store_true", help="timing only; skip the COCO evaluation"
    )
    report = subcommands.add_parser("report", help="rebuild report.md and figures for a result")
    report.add_argument("folder", type=Path, help="a folder written by `edgevision bench`")
    report.add_argument("--budgets", type=Path, default=None)
    return parser


def _verify_model(model: Path, manifest: Path | None) -> int:
    # Imported lazily so `edgevision version` does not load the model registry.
    from edgevision.adapters.detectors.model_registry import verify_model
    from edgevision.domain.errors import ModelIntegrityError

    try:
        entry = verify_model(model, manifest)
    except ModelIntegrityError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return EXIT_INTEGRITY
    height, width = entry.imgsz
    print(
        f"OK {entry.file_name} sha256={entry.sha256} head={entry.head} "
        f"imgsz={width}x{height} classes={len(entry.class_names)} license={entry.license!r}"
    )
    return EXIT_OK


def _eval(args: argparse.Namespace) -> int:
    import json

    from edgevision.adapters.detectors.ort_session import SessionConfig
    from edgevision.adapters.detectors.ort_yolo_detector import OrtYoloDetector
    from edgevision.bench.accuracy import VAL_PARAMS, evaluate_coco
    from edgevision.domain.errors import ModelIntegrityError

    try:
        detector = OrtYoloDetector(
            args.model,
            params=VAL_PARAMS,
            session_config=SessionConfig(intra_op_threads=args.threads),
        )
    except ModelIntegrityError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return EXIT_INTEGRITY
    result = evaluate_coco(
        detector,
        detector.class_names,
        args.images,
        args.annotations,
        max_images=args.max_images,
        precision=detector.precision,
    )
    stats = result.stats
    print(
        f"{args.model.name}: mAP50-95 {stats['map50_95'] * 100:.2f}"
        f"  mAP50 {stats['map50'] * 100:.2f}  on {result.images} images"
        f" ({result.detections} detections, {result.seconds:.0f} s)"
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return EXIT_OK


def _bench(args: argparse.Namespace) -> int:
    from edgevision.bench.plan import load_plan
    from edgevision.bench.runner import run_plan
    from edgevision.domain.errors import ConfigError, ModelIntegrityError

    try:
        plan = load_plan(args.plan)
        if args.quick:
            plan = plan.quick_version()
        out = args.out or Path("runs/bench" if args.quick else "results/bench")
        run_plan(
            plan, out_root=out, budgets=args.budgets or plan.budgets, accuracy=not args.no_accuracy
        )
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except ModelIntegrityError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return EXIT_INTEGRITY
    return EXIT_OK


def _report(args: argparse.Namespace) -> int:
    from edgevision.bench.report import build_report

    path = build_report(args.folder, args.budgets)
    print(path)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "version":
        print(f"edgevision {__version__}")
        return EXIT_OK
    if args.command == "verify-model":
        return _verify_model(args.model, args.manifest)
    if args.command == "run":
        if not args.headless:
            print("the web dashboard arrives in Sprint 7; use --headless", file=sys.stderr)
            return EXIT_USAGE
        from edgevision.headless import run_headless  # lazy: loads OpenCV and ONNX Runtime

        return run_headless(
            config=args.config,
            source=args.source,
            overrides=args.overrides,
            duration_s=args.duration,
            summary_jsonl=args.summary_jsonl,
            quiet=args.quiet,
            forensics_out=args.forensics_out,
        )
    if args.command == "eval":
        return _eval(args)
    if args.command == "bench":
        return _bench(args)
    if args.command == "report":
        return _report(args)
    parser.print_help()
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
