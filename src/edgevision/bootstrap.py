"""Composition root: turns an `AppConfig` into a ready `Runtime` (plan §2.3, ``from_config``).

This is the only place, besides the CLI, that knows the concrete adapters. It sits in the outer
ring, so the pipeline never imports adapters (dependency rule, plan §2.1).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import psutil

from edgevision.adapters.detectors.fake_detector import FakeDetector
from edgevision.adapters.detectors.ort_session import CUDA, SessionConfig, available_providers
from edgevision.adapters.detectors.ort_yolo_detector import OrtYoloDetector
from edgevision.adapters.sinks.jsonl_event_sink import FanOutEventSink, JsonlEventSink
from edgevision.adapters.sinks.memory_sinks import InMemoryEventSink
from edgevision.adapters.sources.file_source import FileSource
from edgevision.adapters.sources.image_folder_source import ImageFolderSource
from edgevision.adapters.sources.rtsp_source import RtspSource
from edgevision.adapters.sources.synthetic_source import SyntheticSource
from edgevision.adapters.sources.webcam_source import WebcamSource
from edgevision.config import AppConfig, DetectorConfig, SourceConfig
from edgevision.core.clock import MonotonicClock
from edgevision.domain.errors import ConfigError
from edgevision.pipeline.runtime import Runtime, RuntimeParts
from edgevision.ports.interfaces import Clock, Detector, FrameSource
from edgevision.telemetry.forensics import TailForensics
from edgevision.telemetry.system_monitor import SystemMonitor
from edgevision.telemetry.trace_buffer import TraceRingBuffer
from edgevision.telemetry.trace_writer import FanOutTraceSink, TraceCsvWriter
from edgevision.vision.yolo_decode import DecodeParams

#: OpenCV's own worker threads for resize/decode; keeps them from fighting ONNX Runtime for
#: cores (plan §2.2: function verified, value [Hedef]).
OPENCV_THREADS = 2
RECENT_EVENTS = 1000

_SYNTHETIC_INT = {"width", "height", "n_objects", "seed", "n_frames"}


def default_intra_op_threads() -> int:
    """Physical cores minus two, at least one (plan §2.2 [Hedef]; Sprint 5 sweeps it)."""
    physical = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    return max(1, physical - 2)


def source_factory(cfg: SourceConfig, clock: Clock) -> Callable[[], FrameSource]:
    """Parse ``source.uri`` once and return a factory for fresh source objects."""
    uri = cfg.uri.strip()
    live = cfg.mode == "live"
    if uri.startswith(("rtsp://", "rtsps://")):
        open_ms, read_ms = round(cfg.open_timeout_s * 1000), round(cfg.read_timeout_s * 1000)
        return lambda: RtspSource(
            uri, open_timeout_ms=open_ms, read_timeout_ms=read_ms, clock=clock
        )
    if uri.startswith("file:"):
        path = Path(uri.removeprefix("file:"))
        return lambda: FileSource(path, paced=live, loop=cfg.loop, clock=clock)
    if uri.startswith("images:"):
        parts = urlsplit(uri.removeprefix("images:"))
        folder = Path(parts.path)
        query = parse_qs(parts.query)
        try:
            limit = int(query["limit"][-1]) if "limit" in query else None
            fps = float(query["fps"][-1]) if "fps" in query else 30.0
        except ValueError as exc:
            raise ConfigError(f"source.uri: limit and fps must be numbers in {uri!r}") from exc
        if fps <= 0:
            raise ConfigError(f"source.uri: fps must be positive in {uri!r}")
        return lambda: ImageFolderSource(
            folder, limit=limit, paced=live, fps=fps, loop=cfg.loop, clock=clock
        )
    if uri.startswith("webcam:"):
        index_text = uri.removeprefix("webcam:") or "0"
        if not index_text.isdigit():
            raise ConfigError(f"source.uri: webcam index must be a number, got {uri!r}")
        index = int(index_text)
        return lambda: WebcamSource(index, clock=clock)
    if uri.startswith("synthetic:"):
        return _synthetic(uri, live, clock)
    raise ConfigError(
        f"source.uri {uri!r}: expected rtsp://, rtsps://, file:<path>, images:<dir>, webcam:<n> "
        "or synthetic:"
    )


def _synthetic(uri: str, live: bool, clock: Clock) -> Callable[[], FrameSource]:
    query = parse_qs(urlsplit(uri.removeprefix("synthetic:")).query)
    kwargs: dict[str, int | float] = {}
    for key, values in query.items():
        if key not in {*_SYNTHETIC_INT, "fps"}:
            raise ConfigError(f"source.uri: unknown synthetic parameter {key!r}")
        try:
            kwargs[key] = int(values[-1]) if key in _SYNTHETIC_INT else float(values[-1])
        except ValueError as exc:
            raise ConfigError(f"source.uri: {key}={values[-1]!r} is not a number") from exc
    return lambda: SyntheticSource(paced=live, clock=clock, **kwargs)  # type: ignore[arg-type]


def detector_factory(
    cfg: DetectorConfig, events: FanOutEventSink, clock: Clock
) -> Callable[[], Detector]:
    size = (cfg.input_size, cfg.input_size)
    if cfg.kind == "fake":
        return lambda: FakeDetector(latency_ms=cfg.fake_latency_ms, input_size=size)
    if cfg.model_path is None:  # pragma: no cover - rejected by DetectorConfig validation
        raise ConfigError("detector.model_path is required")
    model_path = cfg.model_path
    threads = (
        cfg.intra_op_threads if cfg.intra_op_threads is not None else default_intra_op_threads()
    )
    session = SessionConfig(
        provider=cfg.provider,
        strict=cfg.strict_provider,
        intra_op_threads=threads,
    )
    params = DecodeParams(
        conf_threshold=cfg.conf_threshold, iou_threshold=cfg.iou_threshold, max_det=cfg.max_det
    )

    def build() -> Detector:
        detector = OrtYoloDetector(
            model_path,
            session_config=session,
            params=params,
            verify=cfg.verify_model,
            events=events,
            clock=clock,
        )
        if detector.input_size != size:
            raise ConfigError(
                f"detector.input_size is {cfg.input_size} but {model_path.name} expects "
                f"{detector.input_size[0]}x{detector.input_size[1]}"
            )
        return detector

    return build


def _system_context(monitor: SystemMonitor) -> dict[str, float | None]:
    sample = monitor.latest()
    if sample is None:
        return {}
    return {
        "process_cpu_percent": sample.process_cpu_percent,
        "system_cpu_percent": sample.system_cpu_percent,
        "rss_mb": round(sample.rss_mb, 1),
        "gpu_util_percent": sample.gpu_util_percent,
    }


def build_runtime(cfg: AppConfig, *, clock: Clock | None = None) -> Runtime:
    """Create sinks, factories and the `Runtime` for `cfg` (nothing is started yet)."""
    if cfg.tracker.kind != "none":
        raise ConfigError(f"tracker.kind {cfg.tracker.kind!r} arrives in Sprint 6; use 'none'")
    clock = clock or MonotonicClock()
    cv2.setNumThreads(OPENCV_THREADS)

    recent = InMemoryEventSink(capacity=RECENT_EVENTS)
    jsonl = JsonlEventSink(cfg.telemetry.events_jsonl) if cfg.telemetry.events_jsonl else None
    events = FanOutEventSink(recent, jsonl)
    ring = TraceRingBuffer(cfg.telemetry.ring_capacity)
    csv = (
        TraceCsvWriter(cfg.telemetry.trace_csv, cfg.telemetry.max_buffered_records)
        if cfg.telemetry.trace_csv
        else None
    )
    closers = [w.close for w in (jsonl, csv) if w is not None]
    tel = cfg.telemetry
    monitor = (
        SystemMonitor(tel.system_monitor_interval_s, use_nvml=tel.use_nvml, clock=clock)
        if tel.system_monitor
        else None
    )
    forensics = TailForensics(
        tel.forensics_k,
        thumb_width=tel.forensics_thumb_width,
        context=(lambda: _system_context(monitor)) if monitor is not None else None,
    )
    parts = RuntimeParts(
        source_factory=source_factory(cfg.source, clock),
        detector_factory=detector_factory(cfg.detector, events, clock),
        events=events,
        traces=FanOutTraceSink(ring, csv),
        ring=ring,
        clock=clock,
        closers=closers,
        requested_provider=cfg.detector.provider if cfg.detector.kind == "onnx" else "fake",
        gpu_provider_available=CUDA in available_providers(),
        forensics=forensics,
        monitor=monitor,
        extra={"recent_events": recent, "events_jsonl": jsonl, "trace_csv": csv},
    )
    return Runtime(cfg, parts)
