"""`edgevision bench` end to end on tiny ONNX models: plan -> manifest -> runs -> report (CI)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from tiny_onnx import yolo_like_model

from edgevision.bench.pipeline_bench import with_fps
from edgevision.bench.plan import BenchmarkPlan
from edgevision.bench.runner import run_plan
from edgevision.cli import main


def write_models(folder: Path) -> tuple[Path, Path]:
    raw = np.zeros((1, 6, 3), dtype=np.float32)
    raw[0, :, 0] = (32, 32, 20, 20, 0.9, 0.0)
    raw[0, :, 1] = (10, 10, 8, 8, 0.1, 0.7)
    e2e = np.zeros((1, 4, 6), dtype=np.float32)
    e2e[0, 0] = (22, 22, 42, 42, 0.9, 0)
    raw_path = yolo_like_model(folder / "raw.onnx", raw, end2end=False)
    e2e_path = yolo_like_model(folder / "e2e.onnx", e2e, end2end=True)
    entries = {}
    for path, head in ((raw_path, "raw"), (e2e_path, "end2end")):
        data = path.read_bytes()
        entries[path.name] = {
            "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "head": head,
            "imgsz": [64, 64], "class_names": ["person", "car"], "license": "test fixture",
            "precision": "fp32",
        }  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps({"models": entries}), encoding="utf-8")
    return raw_path, e2e_path


def test_with_fps_adds_or_replaces_the_rate() -> None:
    assert with_fps("synthetic:?n_frames=40", 20) == "synthetic:?n_frames=40&fps=20"
    assert with_fps("images:data/x?fps=5&limit=3", 12.5) == "images:data/x?fps=12.5&limit=3"


def test_bench_writes_manifest_runs_and_report(tmp_path: Path) -> None:
    raw, e2e = write_models(tmp_path / "models")
    plan = BenchmarkPlan.model_validate(
        {
            "name": "tiny",
            "threads": [1],
            "runs_per_variant": 2,
            "warmup_calls": 2,
            "min_samples": 16,
            "min_seconds": 0,
            "cooldown_s": 0,
            "variants": [{"name": "e2e", "model": str(e2e)}, {"name": "raw", "model": str(raw)}],
            "pipeline": {
                "source": "synthetic:?n_frames=24&width=96&height=64",
                "frames": 24,
                "live_fps": 200,
            },
        }
    )
    lines: list[str] = []
    folder = run_plan(plan, out_root=tmp_path / "results", budgets=None, log=lines.append)

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schedule"][:4] == [
        "000 micro e2e@1t r0", "001 micro raw@1t r0", "002 micro e2e@1t r1", "003 micro raw@1t r1"
    ]  # fmt: skip
    assert manifest["models"]["raw"]["head"] == "raw"
    runs = {mode: sorted((folder / "runs" / mode).glob("*.json")) for mode in
            ("micro", "offline", "live")}  # fmt: skip
    assert [len(v) for v in runs.values()] == [4, 4, 4]
    micro = json.loads(runs["micro"][0].read_text(encoding="utf-8"))
    assert len(micro["samples_ms"]) >= 16
    assert micro["provider"] == "CPUExecutionProvider"
    offline = json.loads(runs["offline"][0].read_text(encoding="utf-8"))
    assert offline["frames"] == 24
    assert offline["dropped"] == 0
    assert offline["n_detections"][0] == 1  # the constant e2e prediction: one box above 0.25
    live = json.loads(runs["live"][0].read_text(encoding="utf-8"))
    assert live["source"].endswith("fps=200")
    assert live["frames"] + live["dropped"] == 24

    text = (folder / "report.md").read_text(encoding="utf-8")
    assert "## Model latency" in text
    assert "## Live pipeline" in text
    assert "H3" in text
    assert any("report:" in line for line in lines)


def test_cli_rebuilds_a_report_and_rejects_a_bad_plan(tmp_path: Path) -> None:
    bad = tmp_path / "plan.yaml"
    bad.write_text("name: x\nvariants: [{name: a, model: missing.onnx}]\n", encoding="utf-8")
    assert main(["bench", "--plan", str(bad), "--out", str(tmp_path / "r")]) == 3  # integrity
    bad.write_text("name: x\n", encoding="utf-8")
    assert main(["bench", "--plan", str(bad)]) == 2


@pytest.mark.model
def test_real_model_eval_cli_on_coco128(capsys: pytest.CaptureFixture[str]) -> None:
    repo = Path(__file__).resolve().parents[2]
    images = repo / "data" / "coco128" / "images" / "train2017"
    annotations = repo / "data" / "coco128" / "annotations_coco128.json"
    model = repo / "models" / "yolo26n_end2end_640.onnx"
    if not (images.is_dir() and annotations.is_file() and model.is_file()):
        pytest.skip("coco128 or the exported model is not present")
    code = main(["eval", str(model), "--images", str(images), "--annotations", str(annotations),
                 "--max-images", "20"])  # fmt: skip
    assert code == 0
    assert "mAP50-95" in capsys.readouterr().out
