"""Runs one pipeline: channel, capture and inference workers, supervisor (plan §2.3).

`Runtime` receives ready-made factories (`RuntimeParts`) instead of building adapters itself, so
the pipeline layer never imports adapters (dependency rule, plan §2.1). The outer composition
root is `edgevision.bootstrap.build_runtime(cfg)`; the plan's ``Runtime.from_config`` lives
there.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from edgevision.config import AppConfig
from edgevision.domain.frame import Frame
from edgevision.domain.health import HealthState
from edgevision.pipeline.backoff import ExponentialBackoff
from edgevision.pipeline.capture_worker import CaptureWorker
from edgevision.pipeline.channel import Channel
from edgevision.pipeline.inference_worker import InferenceWorker
from edgevision.pipeline.latest_slot import LatestSlot
from edgevision.pipeline.supervisor import HealthTracker, Supervisor
from edgevision.pipeline.unbounded_queue import UnboundedQueue
from edgevision.ports.interfaces import Clock, Detector, EventSink, FrameSource, TraceSink
from edgevision.telemetry.forensics import TailForensics
from edgevision.telemetry.system_monitor import SystemMonitor
from edgevision.telemetry.trace_buffer import TraceRingBuffer

_NS_PER_S = 1_000_000_000
CPU_PROVIDER = "CPUExecutionProvider"


@dataclass
class RuntimeParts:
    source_factory: Callable[[], FrameSource]
    detector_factory: Callable[[], Detector]
    events: EventSink
    traces: TraceSink
    ring: TraceRingBuffer
    clock: Clock
    closers: Sequence[Callable[[], None]] = ()
    requested_provider: str = "cpu"
    gpu_provider_available: bool = False
    forensics: TailForensics | None = None
    monitor: SystemMonitor | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RuntimeSnapshot:
    state: HealthState
    reasons: tuple[str, ...]
    failure: str | None
    uptime_s: float
    detector: str
    provider: str
    source: str
    frames_captured: int
    frames_processed: int
    frames_dropped: int
    drop_rate: float
    frame_errors: int
    reconnects: int
    restarts: int
    stuck_threads: int
    queue_depth: int
    fps: float
    e2e_p50_ms: float | None
    e2e_p95_ms: float | None
    e2e_p99_ms: float | None
    stages_p95_ms: dict[str, float]
    process_cpu_percent: float | None = None
    system_cpu_percent: float | None = None
    rss_mb: float | None = None
    gpu_util_percent: float | None = None
    gpu_memory_used_mb: float | None = None
    gpu_status: str | None = None


class Runtime:
    def __init__(self, cfg: AppConfig, parts: RuntimeParts) -> None:
        self.cfg = cfg
        self.parts = parts
        self.clock = parts.clock
        self.health = HealthTracker(parts.clock)
        self.channel: Channel[Frame] = (
            UnboundedQueue("frames_unbounded")
            if cfg.pipeline.experiment_unbounded_queue
            else LatestSlot("slot_in")
        )
        self._terminal = threading.Event()
        self._closed = False
        self._close_lock = threading.Lock()
        self._first_detector: Detector | None = None
        self._detector_name = "?"
        self._provider = "?"
        self._source_name = "?"
        self._captured_before = 0  # frames of replaced capture workers
        self._reconnects_before = 0
        self._started_ns = 0
        self.supervisor: Supervisor | None = None

    # -- factories handed to the supervisor -----------------------------------------------------

    def _new_capture(self, id_offset: int, outage_since_ns: int | None) -> CaptureWorker:
        sup = self.supervisor
        if sup is not None and sup.capture is not None:
            self._captured_before += sup.capture.frames
            self._reconnects_before += sup.capture.reconnects
        src = self.cfg.source
        source = self.parts.source_factory()
        self._source_name = source.name
        return CaptureWorker(
            source,
            self.channel,
            live=src.mode == "live",
            events=self.parts.events,
            clock=self.clock,
            backoff=ExponentialBackoff(base_s=src.reconnect_base_s, cap_s=src.reconnect_cap_s),
            read_timeout_s=src.read_timeout_s,
            max_reconnects=src.max_reconnects,
            put_timeout_s=self.cfg.pipeline.get_timeout_s,
            id_offset=id_offset,
            outage_since_ns=outage_since_ns,
        )

    def _new_inference(self) -> InferenceWorker:
        detector = self._first_detector or self.parts.detector_factory()
        self._first_detector = None
        self._detector_name, self._provider = detector.name, detector.active_provider
        return InferenceWorker(
            detector,
            self.channel,
            traces=self.parts.traces,
            events=self.parts.events,
            forensics=self.parts.forensics,
            detector_factory=self.parts.detector_factory,
            clock=self.clock,
            get_timeout_s=self.cfg.pipeline.get_timeout_s,
            max_consecutive_errors=self.cfg.supervisor.max_consecutive_frame_errors,
            max_rebuilds_per_minute=self.cfg.supervisor.max_restarts_per_minute,
        )

    def _degraded_reasons(self) -> set[str]:
        reasons: set[str] = set()
        if (
            self.parts.requested_provider in ("cuda", "auto")
            and self.parts.gpu_provider_available
            and self._provider == CPU_PROVIDER
        ):
            reasons.add("cpu_fallback")
        return reasons

    # -- lifecycle ----------------------------------------------------------------------------

    def start(self) -> None:
        """Load and warm up the detector, then start the workers. Raises on start-up errors."""
        self._started_ns = self.clock.now_ns()
        try:
            detector = self.parts.detector_factory()
            detector.warmup(self.cfg.detector.warmup_runs)
        except Exception as exc:
            self.health.transition(HealthState.FAILED, f"start-up: {type(exc).__name__}: {exc}")
            self._close()
            raise
        self._first_detector = detector
        if self.parts.monitor is not None:
            self.parts.monitor.sample()
            self.parts.monitor.start()
        src = self.cfg.source
        stuck_basis = max(src.read_timeout_s, src.open_timeout_s)
        self.supervisor = Supervisor(
            capture_factory=self._new_capture,
            inference_factory=self._new_inference,
            health=self.health,
            events=self.parts.events,
            clock=self.clock,
            read_timeout_s=stuck_basis,
            tick_hz=self.cfg.supervisor.tick_hz,
            stuck_read_factor=self.cfg.supervisor.stuck_read_factor,
            max_restarts_per_minute=self.cfg.supervisor.max_restarts_per_minute,
            degraded_reasons=self._degraded_reasons,
            on_terminal=self._close,
        )
        self.supervisor.start_pipeline()

    def stop(self, timeout: float = 5.0) -> None:
        if self.supervisor is None:
            self._close()
            return
        if self.health.state not in (HealthState.STOPPED, HealthState.FAILED):
            self.supervisor.shutdown("stop requested", timeout)
        self.supervisor.join(timeout)
        self._close()

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the run is STOPPED or FAILED; True if it ended within `timeout`."""
        return self._terminal.wait(timeout)

    def _close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self.channel.close()
        if self.parts.monitor is not None:
            self.parts.monitor.stop()
        for closer in self.parts.closers:
            try:
                closer()
            except Exception:
                continue
        self._terminal.set()

    # -- observation --------------------------------------------------------------------------

    def snapshot(self, window_s: float = 2.0) -> RuntimeSnapshot:
        now = self.clock.now_ns()
        sup = self.supervisor
        capture = sup.capture if sup is not None else None
        inference = sup.inference if sup is not None else None
        stats = self.channel.stats()
        window = self.parts.ring.window(now, window_s)
        e2e = window.detect_e2e
        depth = (
            self.channel.depth if isinstance(self.channel, UnboundedQueue) else int(stats.pending)
        )
        monitor = self.parts.monitor
        system = monitor.latest() if monitor is not None else None
        return RuntimeSnapshot(
            state=self.health.state,
            reasons=tuple(sorted(self.health.reasons)),
            failure=self.health.failure,
            uptime_s=(now - self._started_ns) / _NS_PER_S if self._started_ns else 0.0,
            detector=self._detector_name,
            provider=self._provider,
            source=self._source_name,
            frames_captured=self._captured_before + (capture.frames if capture else 0),
            frames_processed=self.parts.ring.total_recorded,
            frames_dropped=stats.drops,
            drop_rate=stats.drops / stats.puts if stats.puts else 0.0,
            frame_errors=inference.frame_errors if inference else 0,
            reconnects=self._reconnects_before + (capture.reconnects if capture else 0),
            restarts=sup.restarts_total if sup is not None else 0,
            stuck_threads=len(sup.abandoned) if sup is not None else 0,
            queue_depth=depth,
            fps=window.fps,
            e2e_p50_ms=e2e.p50 if e2e else None,
            e2e_p95_ms=e2e.p95 if e2e else None,
            e2e_p99_ms=e2e.p99 if e2e else None,
            stages_p95_ms=window.stages_p95_ms,
            process_cpu_percent=system.process_cpu_percent if system else None,
            system_cpu_percent=system.system_cpu_percent if system else None,
            rss_mb=system.rss_mb if system else None,
            gpu_util_percent=system.gpu_util_percent if system else None,
            gpu_memory_used_mb=system.gpu_memory_used_mb if system else None,
            gpu_status=monitor.gpu_status if monitor is not None else None,
        )
