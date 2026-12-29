"""Execution-provider handling without a GPU (REQ-REL-003).

ONNX Runtime 1.32 silently runs on CPU when a requested provider is missing (it only warns), so
these tests pin down our own behaviour: strict mode refuses, auto mode falls back and says so.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from tiny_onnx import yolo_like_model

from edgevision.adapters.detectors import ort_session
from edgevision.adapters.detectors.ort_session import (
    CPU,
    CUDA,
    SessionConfig,
    available_providers,
    build_session,
)
from edgevision.adapters.detectors.ort_yolo_detector import OrtYoloDetector
from edgevision.adapters.sinks.memory_sinks import InMemoryEventSink
from edgevision.core.clock import FakeClock
from edgevision.domain.errors import BackendUnavailableError
from edgevision.domain.events import EventKind

pytestmark = pytest.mark.skipif(
    CUDA in available_providers(), reason="these tests need an ONNX Runtime without CUDA"
)


@pytest.fixture
def model(tmp_path: Path) -> Path:
    return yolo_like_model(tmp_path / "m.onnx", np.zeros((1, 6, 4), dtype=np.float32))


@pytest.mark.req("REQ-REL-003")
def test_strict_cuda_without_a_gpu_refuses_to_start(model: Path) -> None:
    with pytest.raises(BackendUnavailableError, match=CUDA):
        build_session(model, SessionConfig(provider="cuda", strict=True))


@pytest.mark.req("REQ-REL-003")
def test_auto_falls_back_to_cpu_and_emits_backend_fallback(model: Path) -> None:
    sink = InMemoryEventSink()
    clock = FakeClock(start_ns=5_000)
    detector = OrtYoloDetector(
        model,
        verify=False,
        session_config=SessionConfig(provider="auto"),
        events=sink,
        clock=clock,
    )
    assert detector.active_provider == CPU
    (event,) = sink.events()
    assert event.kind is EventKind.BACKEND_FALLBACK
    assert event.t_ns == 5_000
    assert event.data["requested"] == CUDA
    assert event.data["active"] == CPU


def test_non_strict_cuda_behaves_like_auto(model: Path) -> None:
    sink = InMemoryEventSink()
    _, active = build_session(model, SessionConfig(provider="cuda", strict=False), events=sink)
    assert active == CPU
    assert [e.kind for e in sink.events()] == [EventKind.BACKEND_FALLBACK]


def test_cpu_request_is_not_a_fallback(model: Path) -> None:
    sink = InMemoryEventSink()
    _, active = build_session(model, SessionConfig(provider="cpu"), events=sink)
    assert active == CPU
    assert sink.events() == []


@pytest.mark.req("REQ-REL-003")
def test_strict_mode_also_catches_a_provider_that_fails_to_load(
    model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulates a GPU build whose CUDA libraries are missing: the provider is advertised, but the
    # session silently ends up on CPU. Only the post-creation check can catch this.
    monkeypatch.setattr(ort_session, "available_providers", lambda: [CUDA, CPU])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ORT's own "not in available provider names" warning
        with pytest.raises(BackendUnavailableError, match="session uses"):
            build_session(model, SessionConfig(provider="cuda", strict=True))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"provider": "tpu"}, "provider"),
        ({"graph_optimization": "max"}, "graph_optimization"),
        ({"intra_op_threads": -1}, "thread"),
    ],
)
def test_session_config_validation(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        SessionConfig(**kwargs)  # type: ignore[arg-type]
