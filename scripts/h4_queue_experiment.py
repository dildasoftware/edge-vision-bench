"""H4 experiment: frame age with the capacity-1 slot vs an unbounded queue (plan S3).

Hypothesis H4 (research report): with an unbounded queue the frame age grows over time; with the
capacity-1 slot it stays constant. Both arms run the same live pipeline: a 30 FPS synthetic
source and a fake detector that takes 50 ms per frame (at most 20 FPS), for the same duration.

    uv run python scripts/h4_queue_experiment.py --duration 20 --out results/h4

Writes ``h4_frame_age.csv`` (one row per processed frame), ``h4_summary.json`` (per-arm numbers
plus the environment) and ``h4_frame_age.png``. The fake detector makes the result independent of
the CPU, so it reproduces on any machine; the absolute ages scale with the chosen latency.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from edgevision import __version__
from edgevision.bootstrap import build_runtime
from edgevision.config import load_config
from edgevision.telemetry.trace_buffer import COLUMNS

ARMS = {"latest_slot": False, "unbounded_queue": True}
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2 of the validated default palette
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
NS = 1e9


def run_arm(unbounded: bool, duration_s: float, fps: float, latency_ms: float) -> dict[str, Any]:
    cfg = load_config(
        None,
        [
            f'source.uri="synthetic:?fps={fps:g}&width=320&height=240&n_objects=3"',
            "source.mode=live",
            "detector.kind=fake",
            f"detector.fake_latency_ms={latency_ms:g}",
            "detector.warmup_runs=0",
            "telemetry.events_jsonl=null",
            "telemetry.ring_capacity=1000000",
            f"pipeline.experiment_unbounded_queue={str(unbounded).lower()}",
        ],
    )
    runtime = build_runtime(cfg)
    depth: list[tuple[float, int]] = []
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(0.1):
            snap = runtime.snapshot()
            depth.append((snap.uptime_s, snap.queue_depth))

    sampler = threading.Thread(target=sample, daemon=True)
    runtime.start()
    sampler.start()
    time.sleep(duration_s)
    stats = runtime.channel.stats()
    stop.set()
    sampler.join()
    runtime.stop()

    table = runtime.parts.ring.table()
    t_capture = table[:, COLUMNS.index("t_capture")]
    t_done = table[:, COLUMNS.index("t_rules_done")]
    t0 = t_capture.min()
    age_ms = (t_done - t_capture) / 1e6
    done_s = (t_done - t0) / NS
    slope = float(np.polyfit(done_s, age_ms, 1)[0]) if len(age_ms) > 2 else float("nan")
    first, last = age_ms[: max(len(age_ms) // 10, 1)], age_ms[-max(len(age_ms) // 10, 1) :]
    return {
        "frame_id": table[:, COLUMNS.index("frame_id")].tolist(),
        "done_s": done_s.tolist(),
        "age_ms": age_ms.tolist(),
        "depth": depth,
        "summary": {
            "frames_captured": stats.puts,
            "frames_processed": int(table.shape[0]),
            "frames_dropped": stats.drops,
            "drop_rate": stats.drops / stats.puts if stats.puts else 0.0,
            "age_ms_p50": float(np.percentile(age_ms, 50)),
            "age_ms_p99": float(np.percentile(age_ms, 99)),
            "age_ms_first_10pct_median": float(np.median(first)),
            "age_ms_last_10pct_median": float(np.median(last)),
            "age_slope_ms_per_s": slope,
            "max_queue_depth": max((d for _, d in depth), default=0),
            "config_sha256": cfg.sha256(),
        },
    }


def plot(results: dict[str, dict[str, Any]], path: Path, fps: float, latency_ms: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "text.color": INK})
    fig, (ax_age, ax_depth) = plt.subplots(
        2, 1, figsize=(8, 6.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    styles = {
        "latest_slot": (BLUE, "capacity-1 slot"),
        "unbounded_queue": (ORANGE, "unbounded queue"),
    }
    for arm, (color, label) in styles.items():
        data = results[arm]
        ax_age.plot(
            data["done_s"], np.asarray(data["age_ms"]) / 1000, color=color, lw=2, label=label
        )
        end_x, end_y = data["done_s"][-1], data["age_ms"][-1] / 1000
        unbounded = arm == "unbounded_queue"
        ax_age.annotate(
            f"{label}: {end_y * 1000:,.0f} ms",
            (end_x, end_y),
            xytext=(-40, -10) if unbounded else (-6, 6),
            textcoords="offset points",
            ha="right",
            va="top" if unbounded else "bottom",
            color=INK,
        )
        times = [t for t, _ in data["depth"]]
        ax_depth.plot(times, [d for _, d in data["depth"]], color=color, lw=2, label=label)
    ax_age.set_ylabel("frame age at output (s)", color=INK_2)
    ax_age.set_title(
        f"H4: {fps:g} FPS source, {latency_ms:g} ms detector (max {1000 / latency_ms:g} FPS)",
        loc="left",
        color=INK,
    )
    ax_depth.set_ylabel("frames waiting", color=INK_2)
    ax_depth.set_xlabel("time since start (s)", color=INK_2)
    for ax in (ax_age, ax_depth):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2)
        ax.set_ylim(bottom=0)
    ax_age.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--latency-ms", type=float, default=50.0)
    parser.add_argument("--out", type=Path, default=Path("results/h4"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = {
        arm: run_arm(flag, args.duration, args.fps, args.latency_ms) for arm, flag in ARMS.items()
    }

    with (args.out / "h4_frame_age.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["arm", "frame_id", "done_s", "age_ms"])
        for arm, data in results.items():
            for row in zip(data["frame_id"], data["done_s"], data["age_ms"], strict=True):
                writer.writerow([arm, row[0], f"{row[1]:.4f}", f"{row[2]:.3f}"])
    summary = {
        "experiment": "H4",
        "source_fps": args.fps,
        "detector_latency_ms": args.latency_ms,
        "duration_s": args.duration,
        "arms": {arm: data["summary"] for arm, data in results.items()},
        "environment": {
            "edgevision": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": "fake detector (sleep), so results do not depend on the CPU",
        },
    }
    (args.out / "h4_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    plot(results, args.out / "h4_frame_age.png", args.fps, args.latency_ms)
    for arm, data in results.items():
        s = data["summary"]
        print(
            f"{arm:16s} drop {s['drop_rate']:6.1%}  age p50 {s['age_ms_p50']:8.1f} ms  "
            f"p99 {s['age_ms_p99']:8.1f} ms  slope {s['age_slope_ms_per_s']:7.1f} ms/s  "
            f"max depth {s['max_queue_depth']}"
        )


if __name__ == "__main__":
    main()
