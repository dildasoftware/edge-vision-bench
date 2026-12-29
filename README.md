# Edge Vision Bench

Offline, low-latency edge object detection pipeline that measures what usually goes unmeasured:
per-stage latency, tail latency (p95/p99), INT8 quantization trade-offs and behaviour under
failure — on constrained hardware, with no network at runtime.

> **Status: work in progress.** The project is being built sprint by sprint from a written plan
> (`docs/PLAN.md`). No benchmark numbers are published yet. Every number that appears in this
> README later will link to a result file under `results/`.

## What makes it different (planned)

- **Requirements → tests → evidence.** Every behaviour has a requirement ID
  (`docs/requirements.md`); every test names the requirement it verifies; a traceability matrix
  is generated from them.
- **Tail-latency forensics.** Each frame carries stage timestamps; the slowest frames are kept
  with their dominant stage so a p99 spike can be explained, not just reported.
- **Operating envelope.** Model variants (FP32/INT8, input size) are benchmarked under several
  CPU/memory budgets to show which configuration fits which edge device class.
- **Graceful degradation.** When the latency budget is breached for long enough, the pipeline
  steps down a degradation ladder with hysteresis instead of falling behind.

## Progress

| Sprint | Content | State |
| --- | --- | --- |
| 0 | Skeleton, tooling, ADRs, CI, CPU Docker image (`--network none`) | done |
| 1 | Domain model, ports, `LatestSlot`, backoff, statistics, fakes | done |
| 2 | ONNX export, letterbox, NMS, decoding, `OrtYoloDetector`, golden test vs Ultralytics, GIL experiment | done |

Sprint 2 evidence: on 20 inputs our ONNX Runtime pipeline reproduces Ultralytics' own predictions
exactly for both heads (IoU 1.0, score difference 0); our NMS matches a brute-force reference on
1,000 random cases and OpenCV's `NMSBoxes`; `InferenceSession.run` was shown to release the GIL
(`docs/adr/0002-thread-slot-model.md`).

## Development quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra cpu      # runtime + dev tools, CPU build of ONNX Runtime
uv run pytest -m "not model and not gpu and not slow and not docker"   # what CI runs
uv run edgevision version
```

Model files are not committed. To export them and run the tests that need them, see
[`models/README.md`](models/README.md), then:

```bash
uv run edgevision verify-model models/yolo26n_raw_640.onnx
uv run pytest -m model
```

## Documentation

| Document | Content |
| --- | --- |
| `docs/PLAN.md` | Implementation plan (Turkish): architecture, file-by-file design, sprints, risks |
| `docs/RESEARCH.md` | Phase 1 research (Turkish): related work, technology trade-offs |
| `docs/requirements.md` | Requirement catalogue (REQ IDs) |
| `docs/adr/` | Architecture Decision Records |
| `docs/licenses-runtime.md` | Licenses of every runtime dependency |

## License

AGPL-3.0-only. The detector is Ultralytics YOLO26, whose code and weights are licensed under
AGPL-3.0; this repository follows the same license. See `docs/adr/0004-model-and-license.md`.
