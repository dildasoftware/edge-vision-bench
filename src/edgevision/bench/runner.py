"""Runs a benchmark plan end to end: manifest, ABAB runs, accuracy, report (plan S5)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from edgevision.adapters.detectors.model_registry import MANIFEST_NAME, verify_model
from edgevision.adapters.detectors.ort_session import SessionConfig
from edgevision.adapters.detectors.ort_yolo_detector import OrtYoloDetector
from edgevision.bench.accuracy import VAL_PARAMS, evaluate_coco
from edgevision.bench.env_manifest import collect_manifest
from edgevision.bench.load import OTHER_LOAD_LIMIT
from edgevision.bench.micro import run_micro
from edgevision.bench.pipeline_bench import run_pipeline
from edgevision.bench.plan import BenchmarkPlan, RunUnit, abab_schedule
from edgevision.bench.report import build_report
from edgevision.bench.results import ResultStore
from edgevision.bootstrap import default_intra_op_threads
from edgevision.vision.letterbox import letterbox, to_input_tensor

REPO_ROOT = Path(__file__).resolve().parents[3]
MICRO_IMAGE = REPO_ROOT / "tests" / "fixtures" / "images" / "bus.jpg"

Log = Callable[[str], None]


def micro_tensor(input_size: tuple[int, int] = (640, 640)) -> np.ndarray:
    """A fixed, real preprocessed image (bus.jpg) or mid-grey if the fixture is absent.

    `input_size` is (width, height), as in the Detector port.
    """
    image = cv2.imread(str(MICRO_IMAGE)) if MICRO_IMAGE.exists() else None
    if image is None:
        image = np.full((input_size[1], input_size[0], 3), 114, dtype=np.uint8)
    padded, _ = letterbox(np.asarray(image, np.uint8), input_size)
    return to_input_tensor(padded)


def _model_info(plan: BenchmarkPlan) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for variant in plan.variants:
        entry = verify_model(variant.model)  # refuse to start with a tampered or unknown model
        info[variant.name] = {
            "file": variant.model.name,
            "sha256": entry.sha256,
            "bytes": entry.size_bytes,
            "head": entry.head,
            "precision": entry.precision,
            "imgsz": list(entry.imgsz),
            "baseline": variant.baseline,
        }
        quant = _raw_entry(variant.model).get("quantization")
        if quant:
            info[variant.name]["quantization"] = quant
    return info


def _raw_entry(model: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((model.parent / MANIFEST_NAME).read_text(encoding="utf-8"))
    entry: dict[str, Any] = data["models"][model.name]
    return entry


def run_plan(
    plan: BenchmarkPlan,
    *,
    out_root: Path,
    budgets: Path | None,
    log: Log = print,
    accuracy: bool = True,
) -> Path:
    default_threads = default_intra_op_threads()
    resolved = [default_threads if t is None else t for t in plan.threads]
    plan = plan.model_copy(update={"threads": resolved})
    schedule = abab_schedule(plan)
    models = _model_info(plan)
    manifest = collect_manifest(
        REPO_ROOT,
        plan=plan.model_dump(mode="json"),
        models=models,
        quick=plan.quick,
        schedule=[f"{u.order:03d} {u.mode} {u.key} r{u.repetition}" for u in schedule],
        default_intra_op_threads=default_threads,
    )
    store = ResultStore.create(out_root, plan.name + ("-quick" if plan.quick else ""), manifest)
    log(f"results: {store.folder} ({len(schedule)} runs)")
    tensors: dict[tuple[int, int], np.ndarray] = {}
    for index, unit in enumerate(schedule):
        height, width = models[unit.variant]["imgsz"]
        if (width, height) not in tensors:
            tensors[(width, height)] = micro_tensor((width, height))
        _run_unit(store, plan, unit, tensors[(width, height)], log)
        if plan.cooldown_s and index < len(schedule) - 1:
            time.sleep(plan.cooldown_s)
    if accuracy:
        _run_accuracy(store, plan, models, log)
    else:
        log("accuracy skipped (--no-accuracy)")
    report = build_report(store.folder, budgets)
    log(f"report: {report}")
    return store.folder


def _run_unit(
    store: ResultStore, plan: BenchmarkPlan, unit: RunUnit, tensor: np.ndarray, log: Log
) -> None:
    threads = int(unit.threads) if unit.threads is not None else default_intra_op_threads()
    name = f"runs/{unit.mode}/{unit.order:03d}_{unit.variant}_{threads}t_r{unit.repetition}.json"
    started = time.perf_counter()
    if unit.mode == "micro":
        result = run_micro(
            unit.model,
            tensor,
            variant=unit.variant,
            repetition=unit.repetition,
            threads=threads,
            provider=plan.provider,
            warmup_calls=plan.warmup_calls,
            min_samples=plan.min_samples,
            min_seconds=plan.min_seconds,
        ).to_dict()
        detail = (
            f"p50 {np.median(result['samples_ms']):.2f} ms over {len(result['samples_ms'])} samples"
        )
    else:
        result = run_pipeline(
            unit.model,
            variant=unit.variant,
            repetition=unit.repetition,
            threads=threads,
            source=plan.pipeline.source,
            frames=plan.pipeline.frames,
            mode="live" if unit.mode == "live" else "offline",
            fps=plan.pipeline.live_fps,
            provider=plan.provider,
            warmup_calls=plan.warmup_calls,
        ).to_dict()
        detail = (
            f"{result['frames']} frames, {result['dropped']} dropped,"
            f" service p50 {np.median(result['service_ms']):.1f} ms,"
            f" e2e p50 {np.median(result['detect_e2e_ms']):.1f} ms"
        )
    store.write_json(name, result)
    elapsed = time.perf_counter() - started
    other = result.get("other_load")
    load = "" if other is None else f", other load {other:.0%}"
    warn = (
        "  << BUSY: other programs used the CPU"
        if other is not None and other > OTHER_LOAD_LIMIT
        else ""
    )
    head = f"[{unit.order + 1:3d}] {unit.mode:8s} {unit.key:40s}"
    log(f"{head} {detail}{load} ({elapsed:.0f} s){warn}")


def _run_accuracy(
    store: ResultStore, plan: BenchmarkPlan, models: dict[str, Any], log: Log
) -> None:
    spec = plan.accuracy
    if spec is None:
        return
    if not spec.images.is_dir() or not spec.annotations.is_file():
        log(f"accuracy skipped: {spec.images} or {spec.annotations} not found")
        return
    threads = int(plan.threads[0]) if plan.threads[0] is not None else default_intra_op_threads()
    for variant in plan.variants:
        info = models[variant.name]
        detector = OrtYoloDetector(
            variant.model,
            params=VAL_PARAMS,
            session_config=SessionConfig(
                provider=plan.provider, strict=plan.provider != "auto", intra_op_threads=threads
            ),
        )
        result = evaluate_coco(
            detector,
            detector.class_names,
            spec.images,
            spec.annotations,
            max_images=spec.max_images,
            precision=info["precision"],
        )
        store.write_json(
            f"accuracy/{variant.name}.json",
            {**result.to_dict(), "variant": variant.name, "head": info["head"]},
        )
        map_points = result.stats["map50_95"] * 100
        log(f"accuracy {variant.name:30s} mAP50-95 {map_points:.2f} on {result.images} images")
