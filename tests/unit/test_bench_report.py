"""Report summary, hypothesis flags and figures from a synthetic result folder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from edgevision.bench.budgets import Budgets
from edgevision.bench.env_manifest import collect_manifest
from edgevision.bench.report import build_report, summarise
from edgevision.bench.results import ResultStore

REPO = Path(__file__).resolve().parents[2]
STAGES = ("queue_wait", "preprocess", "inference", "postprocess", "tracking", "rules")

MODELS: dict[str, dict[str, Any]] = {
    "e2e_fp32": {"precision": "fp32", "head": "end2end"},
    "e2e_int8": {
        "precision": "int8",
        "head": "end2end",
        "quantization": {"mode": "static", "per_channel": True, "excluded_head_nodes": 12},
    },
    "raw_fp32": {"precision": "fp32", "head": "raw"},
}


def micro(variant: str, rep: int, median: float, rng: np.random.Generator) -> dict[str, Any]:
    return {
        "variant": variant, "model": f"{variant}.onnx", "model_sha256": "x", "model_bytes": 1000,
        "threads": 4, "provider": "CPUExecutionProvider", "repetition": rep, "warmup_calls": 5,
        "seconds": 1.0, "rss_before_open_mb": 100.0, "rss_after_open_mb": 150.0,
        "rss_after_run_mb": 151.0,
        "samples_ms": (median + rng.normal(0, median * 0.02, 400)).round(4).tolist(),
    }  # fmt: skip


def offline(
    variant: str, rep: int, post_per_det: float, rng: np.random.Generator
) -> dict[str, Any]:
    n = 200
    dets = rng.integers(0, 60, n)
    stages = {s: np.full(n, 1.0) for s in STAGES}
    stages["inference"] = np.full(n, 30.0)
    stages["postprocess"] = 0.2 + post_per_det * dets
    service = np.sum([stages[s] for s in STAGES if s != "queue_wait"], axis=0)
    return {
        "variant": variant, "model": "m", "threads": 4, "repetition": rep, "mode": "offline",
        "source": "images:x", "frames": n, "dropped": 0, "wall_s": n * 0.035, "state": "stopped",
        "stages_ms": {s: v.round(4).tolist() for s, v in stages.items()},
        "service_ms": service.round(4).tolist(), "detect_e2e_ms": (service + 60).round(4).tolist(),
        "n_detections": dets.tolist(),
    }  # fmt: skip


def live(variant: str, rep: int) -> dict[str, Any]:
    e2e = np.linspace(30, 50, 100)
    return {
        "variant": variant, "model": "m", "threads": 4, "repetition": rep, "mode": "live",
        "source": "images:x?fps=30", "frames": 100, "dropped": 25, "wall_s": 4.2,
        "state": "stopped", "stages_ms": {s: [1.0] * 100 for s in STAGES},
        "service_ms": (e2e - 5).tolist(), "detect_e2e_ms": e2e.tolist(), "n_detections": [3] * 100,
    }  # fmt: skip


def accuracy(variant: str, map50_95: float) -> dict[str, Any]:
    return {
        "variant": variant, "head": MODELS[variant]["head"],
        "precision": MODELS[variant]["precision"], "images": 5000,
        "stats": {"map50_95": map50_95, "map50": map50_95 + 0.15},
    }  # fmt: skip


@pytest.fixture
def store(tmp_path: Path) -> ResultStore:
    plan = {
        "name": "synthetic",
        "variants": [
            {"name": "e2e_fp32"}, {"name": "e2e_int8", "baseline": "e2e_fp32"}, {"name": "raw_fp32"}
        ],
        "runs_per_variant": 2, "min_samples": 400, "min_seconds": 1, "warmup_calls": 5,
        "cooldown_s": 0,
    }  # fmt: skip
    manifest = collect_manifest(REPO, plan=plan, models=MODELS, quick=False, schedule=[])
    s = ResultStore.create(tmp_path, "synthetic", manifest)
    rng = np.random.default_rng(0)
    for rep in range(2):
        s.write_json(f"runs/micro/e2e_fp32_{rep}.json", micro("e2e_fp32", rep, 60.0, rng))
        s.write_json(f"runs/micro/e2e_int8_{rep}.json", micro("e2e_int8", rep, 40.0, rng))
        s.write_json(f"runs/micro/raw_fp32_{rep}.json", micro("raw_fp32", rep, 58.0, rng))
        s.write_json(f"runs/offline/e2e_{rep}.json", offline("e2e_fp32", rep, 0.0, rng))
        s.write_json(f"runs/offline/raw_{rep}.json", offline("raw_fp32", rep, 0.05, rng))
        s.write_json(f"runs/live/e2e_{rep}.json", live("e2e_fp32", rep))
    s.write_json("accuracy/e2e_fp32.json", accuracy("e2e_fp32", 0.401))
    s.write_json("accuracy/e2e_int8.json", accuracy("e2e_int8", 0.392))
    return s


def test_summary_statistics(store: ResultStore) -> None:
    summary = summarise(store)
    fp32 = summary["variants"]["e2e_fp32@4t"]
    assert fp32["micro"]["runs"] == 2
    assert fp32["micro"]["samples"] == 800
    assert fp32["micro"]["p50_ms"] == pytest.approx(60.0, abs=0.5)
    assert fp32["offline"]["throughput_fps"] == pytest.approx(1 / 0.035, rel=1e-3)
    assert fp32["live"]["drop_rate"] == pytest.approx(50 / 250)
    assert fp32["live"]["detect_e2e_p50_ms"] == pytest.approx(40.0)
    speedup = summary["speedups"]["e2e_int8@4t"]
    assert speedup["baseline"] == "e2e_fp32@4t"
    assert speedup["speedup"] == pytest.approx(1.5, rel=0.02)
    assert speedup["significant"]
    assert summary["accuracy"]["e2e_int8"]["map_drop_points"] == pytest.approx(0.9)


def test_hypothesis_flags(store: ResultStore) -> None:
    flags = summarise(store)["hypotheses"]
    assert flags["H1"]["status"] == "supported"
    assert "vnni" in flags["H1"]
    assert flags["H2"]["status"] == "supported"  # 0.9 points <= 1.5
    assert flags["H3"]["status"] == "supported"  # raw slope 0.05 ms/detection, e2e flat


def test_h2_is_refuted_by_a_large_drop(store: ResultStore) -> None:
    store.write_json("accuracy/e2e_int8.json", accuracy("e2e_int8", 0.380))
    assert summarise(store)["hypotheses"]["H2"]["status"] == "refuted"


def test_report_files(store: ResultStore, tmp_path: Path) -> None:
    budgets = tmp_path / "budgets.yaml"
    budgets.write_text("detect_e2e_p95_ms: 45\n", encoding="utf-8")
    report = build_report(store.folder, budgets)
    text = report.read_text(encoding="utf-8")
    for heading in (
        "## Environment",
        "## Model latency",
        "## Offline pipeline",
        "## Live pipeline",
        "## Accuracy",
        "## Hypotheses",
        "## Budget checks",
    ):
        assert heading in text  # fmt: skip
    assert "QUICK DRY RUN" not in text
    assert "| e2e_fp32@4t: detect e2e p95 | fail |" in text  # p95 of 30..50 ms is 49
    figures = sorted(p.name for p in (store.folder / "figures").iterdir())
    assert figures == ["h3_postprocess.png", "latency_cdf.png", "pareto.png", "stage_breakdown.png"]
    assert (store.folder / "summary.json").is_file()
    assert Budgets().detect_e2e_p95_ms is None
