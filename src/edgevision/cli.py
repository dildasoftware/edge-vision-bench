"""Command-line entry point (`edgevision`).

Sprint 0 ships only the `version` command; `run`, `bench`, `eval`, `report`, `verify-model`
and `envelope` are added in later sprints (plan §2.3).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from edgevision import __version__

EXIT_OK = 0
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="edgevision",
        description="Offline, low-latency edge object detection with latency profiling.",
    )
    parser.add_argument("--version", action="version", version=f"edgevision {__version__}")
    subcommands = parser.add_subparsers(dest="command", metavar="<command>")
    subcommands.add_parser("version", help="print the package version and exit")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "version":
        print(f"edgevision {__version__}")
        return EXIT_OK
    parser.print_help()
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
