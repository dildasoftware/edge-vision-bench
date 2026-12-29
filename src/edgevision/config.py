"""Configuration schema and loading (plan §2.3, configuration table).

Precedence: defaults in this file < YAML file < command-line overrides (``key.path=value``).
Unknown keys are rejected so a typo cannot silently fall back to a default. The SHA-256 of the
effective configuration identifies a run (written to every run manifest).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from edgevision.domain.errors import ConfigError


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceConfig(_Section):
    #: ``file:<path>``, ``rtsp://...``, ``rtsps://...``, ``webcam:<index>``,
    #: ``images:<dir>`` (optional ``?limit=N&fps=F``; fps paces live mode, default 30),
    #: ``synthetic:`` (optional query, e.g. ``synthetic:?fps=30&n_frames=300``).
    uri: str = "synthetic:"
    mode: Literal["live", "offline"] = "live"
    read_timeout_s: float = Field(5.0, gt=0)  # [Hedef] no frame for this long = source lost
    open_timeout_s: float = Field(5.0, gt=0)
    loop: bool = False  # file sources only
    reconnect_base_s: float = Field(0.5, gt=0)
    reconnect_cap_s: float = Field(8.0, gt=0)
    #: None = retry forever (live default); benchmarks set a limit so a run cannot end half-done.
    max_reconnects: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _check(self) -> SourceConfig:
        if self.reconnect_cap_s < self.reconnect_base_s:
            raise ValueError("reconnect_cap_s must be >= reconnect_base_s")
        return self


DEFAULT_MODEL = Path("models/yolo26n_end2end_640.onnx")


class DetectorConfig(_Section):
    kind: Literal["onnx", "fake"] = "onnx"  # "fake" = scripted detector for tests and demos
    model_path: Path | None = DEFAULT_MODEL
    int8_model_path: Path | None = None  # degradation level L2 (Sprint 8)
    verify_model: bool = True
    provider: Literal["cpu", "cuda", "auto"] = "auto"
    strict_provider: bool = False
    input_size: int = Field(640, gt=0)
    # Ultralytics predict defaults, verified in the 8.4.265 source (Sprint 2).
    conf_threshold: float = Field(0.25, ge=0, le=1)
    iou_threshold: float = Field(0.5, ge=0, le=1)
    max_det: int = Field(1000, gt=0)
    intra_op_threads: int | None = Field(None, ge=0)  # None = physical cores - 2 (at least 1)
    warmup_runs: int = Field(5, ge=0)
    fake_latency_ms: float = Field(0.0, ge=0)

    @model_validator(mode="after")
    def _check(self) -> DetectorConfig:
        if self.kind == "onnx" and self.model_path is None:
            raise ValueError("detector.model_path is required when detector.kind is 'onnx'")
        return self


class TrackerConfig(_Section):
    # ByteTrack and the IoU tracker arrive in Sprint 6; until then only "none" runs.
    kind: Literal["bytetrack", "iou", "none"] = "none"


class PipelineConfig(_Section):
    max_ui_fps: float = Field(15.0, gt=0)  # [Hedef] Sprint 7
    jpeg_quality: int = Field(80, ge=1, le=100)  # [Hedef] Sprint 7
    get_timeout_s: float = Field(0.5, gt=0)
    #: H4 experiment only: replaces the capacity-1 slot by an unbounded FIFO queue.
    experiment_unbounded_queue: bool = False


class TelemetryConfig(_Section):
    ring_capacity: int = Field(1000, gt=0)
    forensics_k: int = Field(20, gt=0)
    forensics_thumb_width: int = Field(160, gt=0)
    system_monitor: bool = True
    system_monitor_interval_s: float = Field(1.0, gt=0)
    use_nvml: bool = True  # GPU fields stay empty when NVML is not available
    trace_csv: Path | None = None
    events_jsonl: Path | None = None
    max_buffered_records: int = Field(10_000, gt=0)


class SupervisorConfig(_Section):
    tick_hz: float = Field(2.0, gt=0)
    #: A capture heartbeat older than this many read (or open) timeouts means the call is stuck.
    #: The plan said 2; with OpenCV/FFmpeg a stalled RTSP read already takes up to ~2x the read
    #: timeout to fail (ADR-0007), so 3 leaves a margin against false "stuck" verdicts.
    stuck_read_factor: float = Field(3.0, ge=1)
    max_restarts_per_minute: int = Field(3, ge=0)
    max_consecutive_frame_errors: int = Field(5, gt=0)


class ApiConfig(_Section):
    host: str = "127.0.0.1"
    port: int = Field(8000, gt=0, lt=65536)
    max_stream_clients: int = Field(4, gt=0)


class BudgetConfig(_Section):
    detect_e2e_p95_ms: float | None = Field(None, gt=0)  # fixed with the owner in Sprint 5


class AppConfig(_Section):
    source: SourceConfig = SourceConfig()
    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    pipeline: PipelineConfig = PipelineConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    supervisor: SupervisorConfig = SupervisorConfig()
    api: ApiConfig = ApiConfig()
    budget: BudgetConfig = BudgetConfig()

    def sha256(self) -> str:
        """Hash of the effective configuration (canonical JSON)."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_override(text: str) -> tuple[list[str], Any]:
    """``"detector.provider=cpu"`` -> (["detector", "provider"], "cpu"); values are YAML scalars."""
    key, sep, raw = text.partition("=")
    if not sep or not key.strip():
        raise ConfigError(f"override must look like key.path=value, got {text!r}")
    parts = [p.strip() for p in key.split(".")]
    if any(not p for p in parts):
        raise ConfigError(f"override key has an empty part: {text!r}")
    try:
        value = yaml.safe_load(raw) if raw.strip() else None
    except yaml.YAMLError as exc:
        raise ConfigError(f"override value is not valid YAML: {text!r}: {exc}") from exc
    return parts, value


def _apply(data: dict[str, Any], parts: list[str], value: Any) -> None:
    node = data
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"cannot set {'.'.join(parts)}: {part} is not a section")
        node = child
    node[parts[-1]] = value


def load_config(path: Path | None = None, overrides: Sequence[str] = ()) -> AppConfig:
    """Load defaults, then the YAML file (if any), then ``key.path=value`` overrides."""
    data: dict[str, Any] = {}
    if path is not None:
        try:
            loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ConfigError(f"config file not found: {path}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"config file is not valid YAML: {path}: {exc}") from exc
        if loaded is not None and not isinstance(loaded, dict):
            raise ConfigError(f"config file must contain a mapping: {path}")
        data = loaded or {}
    for text in overrides:
        parts, value = parse_override(text)
        _apply(data, parts, value)
    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_errors(exc)) from exc


def _format_errors(exc: ValidationError) -> str:
    lines = [
        f"{'.'.join(str(p) for p in error['loc']) or '<root>'}: {error['msg']}"
        for error in exc.errors()
    ]
    return "invalid configuration:\n  " + "\n  ".join(lines)
