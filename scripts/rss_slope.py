"""RSS slope of a run from its ``--summary-jsonl`` file (plan S3: < 1 MB/min over 10 min).

    uv run python scripts/rss_slope.py runs/summary.jsonl --skip-s 60

Fits a least-squares line to RSS (MB) against uptime (min), after an optional warm-up, and prints
one JSON line. Exit code 1 if the slope is at or above ``--limit``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("summary", type=Path)
    parser.add_argument("--skip-s", type=float, default=60.0, help="ignore the warm-up period")
    parser.add_argument("--limit", type=float, default=1.0, help="MB per minute")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.summary.read_text(encoding="utf-8").splitlines()]
    points = [(r["uptime_s"], r["rss_mb"]) for r in rows if r["uptime_s"] >= args.skip_s]
    if len(points) < 10:
        print("not enough samples after the warm-up", file=sys.stderr)
        return 2
    t_min = np.array([p[0] for p in points]) / 60.0
    rss = np.array([p[1] for p in points])
    slope, _ = np.polyfit(t_min, rss, 1)
    result = {
        "samples": len(points),
        "minutes": round(float(t_min[-1] - t_min[0]), 2),
        "rss_mb_first": round(float(rss[0]), 1),
        "rss_mb_last": round(float(rss[-1]), 1),
        "rss_mb_max": round(float(rss.max()), 1),
        "slope_mb_per_min": round(float(slope), 4),
        "limit_mb_per_min": args.limit,
        "pass": bool(slope < args.limit),
    }
    print(json.dumps(result))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
