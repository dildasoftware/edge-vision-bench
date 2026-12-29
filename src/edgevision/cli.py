"""Command-line entry point (`edgevision`).

Commands so far: `version` (Sprint 0) and `verify-model` (Sprint 2). `run`, `bench`, `eval`,
`report` and `envelope` are added in later sprints (plan §2.3).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from edgevision import __version__

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_INTEGRITY = 3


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
    parser.print_help()
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
