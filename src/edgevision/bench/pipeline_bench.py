"""Pipeline benchmark: the real pipeline with every stamp, in offline or live mode (Experiment B.2).

* **offline** (``mode="pipeline"`` in a plan): every frame is processed, nothing is dropped. The
  capture thread runs ahead and blocks on the slot, so a frame's queue wait is back-pressure (up
  to two service times), not latency. Offline therefore reports *service time*
  (``t_dequeue -> t_rules_done``), throughput, the stage breakdown and the detection count that
  hypothesis H3 needs (postprocess time vs detections, NMS head vs NMS-free head).
* **live** (``mode="live"``): the source is paced at ``fps`` and the slot drops stale frames,
  as with a camera. Live reports *detection end-to-end* latency (``t_capture -> t_rules_done``)
  and the drop rate; this is the number the REQ-PERF-002 budget is checked against.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

import numpy as np

from edgevision.adapters.detectors.model_registry import verify_model
from edgevision.bench.load import LoadMeter
from edgevision.bootstrap import build_runtime
from edgevision.config import load_config
from edgevision.domain.frame import STAGES
from edgevision.telemetry.trace_buffer import COLUMNS

_T0 = COLUMNS.index("t_capture")
_DEQUEUE = COLUMNS.index("t_dequeue")
_DONE = COLUMNS.index("t_rules_done")
_NS_PER_MS = 1e6

PipelineMode = Literal["offline", "live"]


@dataclass(frozen=True, slots=True)
class PipelineRun:
    variant: str
    model: str
    threads: int
    repetition: int
    mode: PipelineMode
    source: str
    frames: int
    dropped: int
    wall_s: float
    state: str
    stages_ms: dict[str, list[float]]
    service_ms: list[float]
    detect_e2e_ms: list[float]
    n_detections: list[int]
    other_load: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def with_fps(source: str, fps: float) -> str:
    """Add or replace ``fps`` in an ``images:`` or ``synthetic:`` URI's query."""
    scheme, _, rest = source.partition(":")
    parts = urlsplit(rest)
    query = parse_qs(parts.query)
    query["fps"] = [f"{fps:g}"]
    return f"{scheme}:" + urlunsplit(parts._replace(query=urlencode(query, doseq=True)))


def _ms(values: np.ndarray) -> list[float]:
    rounded: list[float] = np.round(values / _NS_PER_MS, 4).tolist()
    return rounded


def run_pipeline(
    model_path: Path,
    *,
    variant: str,
    repetition: int,
    threads: int,
    source: str,
    frames: int,
    mode: PipelineMode = "offline",
    fps: float = 30.0,
    provider: str = "cpu",
    warmup_calls: int = 50,
    timeout_s: float = 3600.0,
) -> PipelineRun:
    uri = with_fps(source, fps) if mode == "live" else source
    height, width = verify_model(model_path).imgsz
    if height != width:
        raise ValueError(
            f"{model_path.name}: the pipeline supports square inputs, got {width}x{height}"
        )
    cfg = load_config(
        None,
        [
            f"source.uri={json.dumps(uri)}",
            f"source.mode={mode}",
            "detector.kind=onnx",
            f"detector.model_path={json.dumps(str(model_path))}",
            f"detector.input_size={width}",
            f"detector.provider={provider}",
            f"detector.strict_provider={str(provider != 'auto').lower()}",
            f"detector.intra_op_threads={threads}",
            f"detector.warmup_runs={warmup_calls}",
            f"telemetry.ring_capacity={max(frames, 1)}",
            "telemetry.events_jsonl=null",
            "telemetry.system_monitor=false",
        ],
    )
    runtime = build_runtime(cfg)
    with LoadMeter() as load:
        runtime.start()
        try:
            runtime.wait(timeout=timeout_s)  # ends when the source is exhausted
        finally:
            runtime.stop()
    table = runtime.parts.ring.table()[:frames]
    stages = {
        stage: _ms(table[:, _T0 + i + 1] - table[:, _T0 + i]) for i, stage in enumerate(STAGES)
    }
    wall_ns = int(table[:, _DONE].max() - table[:, _T0].min()) if table.shape[0] else 0
    return PipelineRun(
        variant=variant,
        model=model_path.name,
        threads=threads,
        repetition=repetition,
        mode=mode,
        source=uri,
        frames=int(table.shape[0]),
        dropped=int(table[:, COLUMNS.index("dropped_before")].sum()),
        wall_s=round(wall_ns / 1e9, 3),
        state=runtime.health.state.value,
        stages_ms=stages,
        service_ms=_ms(table[:, _DONE] - table[:, _DEQUEUE]),
        detect_e2e_ms=_ms(table[:, _DONE] - table[:, _T0]),
        n_detections=table[:, COLUMNS.index("n_detections")].astype(int).tolist(),
        other_load=load.other_load,
    )
