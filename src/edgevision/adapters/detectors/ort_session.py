"""ONNX Runtime session construction with explicit provider handling (ADR-0001).

ONNX Runtime 1.32 does not fail when a requested execution provider is missing: it emits a
``UserWarning`` and silently runs on CPU (verified in this environment). A benchmark that
believes it is on the GPU while running on the CPU is worse than a crash, so:

* ``strict=True`` raises ``BackendUnavailableError`` unless the first requested provider is the
  one the session actually uses (``session.get_providers()[0]``);
* ``strict=False`` (and ``provider="auto"``) falls back to CPU, reports the provider that is
  really active and emits a ``BACKEND_FALLBACK`` event (REQ-REL-003).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import InvalidGraph, InvalidProtobuf, NoSuchFile

from edgevision.core.clock import MonotonicClock
from edgevision.domain.errors import BackendUnavailableError, ModelIntegrityError
from edgevision.domain.events import Event, EventKind
from edgevision.ports.interfaces import Clock, EventSink

ProviderChoice = Literal["cpu", "cuda", "auto"]

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"

PROVIDER_CHAINS: dict[ProviderChoice, tuple[str, ...]] = {
    "cpu": (CPU,),
    "cuda": (CUDA, CPU),
    "auto": (CUDA, CPU),
}

GRAPH_OPTIMIZATION = {
    "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
    "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
    "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
    "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
}


@dataclass(frozen=True, slots=True)
class SessionConfig:
    """Execution settings recorded with every benchmark run."""

    provider: ProviderChoice = "cpu"
    strict: bool = True
    intra_op_threads: int = 0  # 0 = let ONNX Runtime decide
    inter_op_threads: int = 1
    graph_optimization: str = "all"
    log_severity: int = 3  # 0 verbose .. 4 fatal; 3 hides warnings we handle ourselves

    def __post_init__(self) -> None:
        if self.provider not in PROVIDER_CHAINS:
            raise ValueError(f"unknown provider {self.provider!r}")
        if self.graph_optimization not in GRAPH_OPTIMIZATION:
            raise ValueError(f"unknown graph_optimization {self.graph_optimization!r}")
        if self.intra_op_threads < 0 or self.inter_op_threads < 0:
            raise ValueError("thread counts must be non-negative")

    @property
    def is_strict(self) -> bool:
        return self.strict and self.provider != "auto"


def available_providers() -> list[str]:
    return list(ort.get_available_providers())


def build_session(
    model_path: Path,
    config: SessionConfig,
    *,
    events: EventSink | None = None,
    clock: Clock | None = None,
) -> tuple[Any, str]:
    """Create an ``InferenceSession``; return it with the provider it actually runs on."""
    chain = PROVIDER_CHAINS[config.provider]
    wanted = chain[0]
    available = available_providers()
    if config.is_strict and wanted not in available:
        raise BackendUnavailableError(
            f"{wanted} requested in strict mode but ONNX Runtime offers {available}"
        )
    providers = [p for p in chain if p in available] or [CPU]

    options = ort.SessionOptions()
    options.graph_optimization_level = GRAPH_OPTIMIZATION[config.graph_optimization]
    options.intra_op_num_threads = config.intra_op_threads
    options.inter_op_num_threads = config.inter_op_threads
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = config.log_severity

    try:
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
    except (InvalidProtobuf, InvalidGraph, NoSuchFile) as exc:  # these derive from Exception only
        raise ModelIntegrityError(f"ONNX Runtime cannot load {model_path}: {exc}") from exc
    active = str(session.get_providers()[0])
    if active != wanted:
        if config.is_strict:
            raise BackendUnavailableError(
                f"{wanted} requested in strict mode but session uses {active}"
            )
        if events is not None:
            events.emit(
                Event(
                    kind=EventKind.BACKEND_FALLBACK,
                    t_ns=(clock or MonotonicClock()).now_ns(),
                    data={"requested": wanted, "active": active, "available": ",".join(available)},
                )
            )
    return session, active
