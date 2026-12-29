"""Measure the cost of the latency instrumentation itself and write it to results/ (plan S4).

    uv run python scripts/measure_overhead.py --out results/overhead/instrumentation.json

Per frame the pipeline pays 7 stamps + one ring-buffer record + one forensics offer; the JSON
reports each and the total, with the environment, so the number can be quoted next to latency
results.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import psutil

from edgevision import __version__
from edgevision.telemetry.overhead import measure_all

TARGET_EMPTY_INTERVAL_US = 5.0  # [Hedef] plan S4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/overhead/instrumentation.json"))
    parser.add_argument("--scale", type=float, default=1.0, help="sample count multiplier")
    args = parser.parse_args()

    costs = {c.name: c for c in measure_all(args.scale)}
    per_frame_p50 = (
        7 * costs["stamp"].p50_us
        + costs["ring_record"].p50_us
        + costs["forensics_offer_fast_path"].p50_us
    )
    result = {
        "experiment": "instrumentation overhead (plan S4)",
        "costs": {name: c.to_dict() for name, c in costs.items()},
        "per_frame_p50_us": round(per_frame_p50, 3),
        "target_empty_interval_p50_us": TARGET_EMPTY_INTERVAL_US,
        "empty_interval_within_target": costs["empty_interval"].p50_us < TARGET_EMPTY_INTERVAL_US,
        "environment": {
            "edgevision": __version__,
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "cpu_logical": psutil.cpu_count(),
            "cpu_physical": psutil.cpu_count(logical=False),
            "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for c in costs.values():
        print(
            f"{c.name:28s} p50 {c.p50_us:8.3f} us   p99 {c.p99_us:8.3f} us   max {c.max_us:9.1f} us"
        )
    print(f"{'per frame (7 stamps + ring + forensics)':42s} p50 {per_frame_p50:.2f} us")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
