"""Composition root and the headless CLI loop."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
from pipeline_helpers import config
from tiny_onnx import write_manifest, yolo_like_model

from edgevision.adapters.sources.file_source import FileSource
from edgevision.adapters.sources.rtsp_source import RtspSource
from edgevision.adapters.sources.synthetic_source import SyntheticSource
from edgevision.adapters.sources.webcam_source import WebcamSource
from edgevision.bootstrap import build_runtime, default_intra_op_threads, source_factory
from edgevision.cli import EXIT_USAGE, main
from edgevision.core.clock import MonotonicClock
from edgevision.domain.errors import ConfigError
from edgevision.headless import (
    EXIT_BACKEND,
    EXIT_FAILED,
    EXIT_INTEGRITY,
    EXIT_OK,
    format_summary,
    run_headless,
)


@pytest.mark.parametrize(
    ("uri", "kind"),
    [
        ("rtsp://cam/stream", RtspSource),
        ("rtsps://cam/stream", RtspSource),
        ("file:videos/a.mp4", FileSource),
        ("webcam:2", WebcamSource),
        ("webcam:", WebcamSource),
        ("synthetic:", SyntheticSource),
        ("synthetic:?fps=15&n_frames=7&width=64&height=48", SyntheticSource),
    ],
)
def test_source_uris(uri: str, kind: type) -> None:
    cfg = config(f"source.uri={json.dumps(uri)}")
    assert isinstance(source_factory(cfg.source, MonotonicClock())(), kind)


def test_synthetic_parameters_are_applied() -> None:
    cfg = config('source.uri="synthetic:?fps=15&width=64&height=48"')
    source = source_factory(cfg.source, MonotonicClock())()
    assert source.nominal_fps == 15.0


@pytest.mark.parametrize(
    ("uri", "match"),
    [
        ("http://cam/x", "expected rtsp"),
        ("webcam:front", "webcam index"),
        ("synthetic:?colour=red", "unknown synthetic"),
        ("synthetic:?fps=fast", "not a number"),
    ],
)
def test_bad_source_uris(uri: str, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        source_factory(config(f"source.uri={json.dumps(uri)}").source, MonotonicClock())


def test_trackers_are_refused_until_sprint_6() -> None:
    with pytest.raises(ConfigError, match="Sprint 6"):
        build_runtime(config("tracker.kind=bytetrack"))


def test_default_thread_count_is_at_least_one() -> None:
    assert default_intra_op_threads() >= 1


def test_onnx_detector_input_size_must_match_the_model(tmp_path: Path) -> None:
    model = yolo_like_model(
        tmp_path / "m.onnx", np.zeros((1, 6, 4), np.float32), input_size=(64, 64)
    )
    write_manifest(model, head="raw", class_names=["a", "b"])
    cfg = config(
        "detector.kind=onnx", f"detector.model_path={model}", "detector.input_size=640",
        "detector.provider=cpu",
    )  # fmt: skip
    runtime = build_runtime(cfg)
    with pytest.raises(ConfigError, match="expects 64x64"):
        runtime.start()


def test_headless_offline_run_exits_cleanly_and_writes_summaries(tmp_path: Path) -> None:
    out = io.StringIO()
    code = run_headless(
        config=None,
        source="synthetic:?n_frames=40&width=64&height=48",
        overrides=[
            "detector.kind=fake", "detector.warmup_runs=0", "source.mode=offline",
            f"telemetry.events_jsonl={tmp_path / 'events.jsonl'}",
            f"telemetry.trace_csv={tmp_path / 'trace.csv'}",
        ],
        duration_s=20,
        summary_jsonl=tmp_path / "summary.jsonl",
        out=out,
    )  # fmt: skip
    assert code == EXIT_OK
    text = out.getvalue()
    assert "state -> " in text
    assert "final state: stopped" in text
    records = [json.loads(line) for line in (tmp_path / "summary.jsonl").read_text().splitlines()]
    assert records[-1]["state"] == "stopped"
    assert records[-1]["frames_processed"] == 40
    assert records[-1]["rss_mb"] > 0
    assert len((tmp_path / "trace.csv").read_text().splitlines()) == 41


def test_headless_reports_failures_with_exit_codes(tmp_path: Path) -> None:
    out = io.StringIO()
    assert (
        run_headless(config=None, source=None, overrides=["source.mode=sometimes"],
                     duration_s=1, summary_jsonl=None, out=out)
        == EXIT_USAGE
    )  # fmt: skip
    model = tmp_path / "missing.onnx"
    assert (
        run_headless(config=None, source="synthetic:", overrides=[f"detector.model_path={model}"],
                     duration_s=1, summary_jsonl=None, out=out)
        == EXIT_INTEGRITY
    )  # fmt: skip
    failing = run_headless(
        config=None,
        source="file:/nonexistent/video.avi",
        overrides=["detector.kind=fake", "detector.warmup_runs=0", "telemetry.events_jsonl=null",
                   "source.max_reconnects=0", "source.reconnect_base_s=0.01",
                   "supervisor.tick_hz=20"],
        duration_s=10,
        summary_jsonl=None,
        quiet=True,
        out=out,
    )  # fmt: skip
    assert failing == EXIT_FAILED
    assert "reconnect limit" in out.getvalue()


def test_headless_strict_gpu_without_cuda_exits_with_backend_code(tmp_path: Path) -> None:
    from edgevision.adapters.detectors.ort_session import CUDA, available_providers

    if CUDA in available_providers():
        pytest.skip("CUDA is available here")
    model = yolo_like_model(
        tmp_path / "m.onnx", np.zeros((1, 6, 4), np.float32), input_size=(64, 64)
    )
    write_manifest(model, head="raw", class_names=["a", "b"])
    code = run_headless(
        config=None,
        source="synthetic:",
        overrides=[f"detector.model_path={model}", "detector.input_size=64",
                   "detector.provider=cuda", "detector.strict_provider=true",
                   "telemetry.events_jsonl=null"],
        duration_s=1,
        summary_jsonl=None,
        out=io.StringIO(),
    )  # fmt: skip
    assert code == EXIT_BACKEND


def test_cli_run_requires_headless_until_the_dashboard_exists() -> None:
    assert main(["run"]) == EXIT_USAGE


def test_format_summary_handles_empty_windows() -> None:
    runtime = build_runtime(config())
    line = format_summary(runtime.snapshot(), rss_mb=12.0)
    assert "STARTING" in line
    assert "-" in line
