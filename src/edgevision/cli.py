"""Command-line entry point (`edgevision`).

Commands so far: `version` (Sprint 0), `verify-model` (Sprint 2) and `run --headless`
(Sprint 3). The web dashboard behind plain `run` arrives in Sprint 7; `bench`, `eval`, `report`
and `envelope` in later sprints (plan §2.3).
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
    parser.print_help()
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
