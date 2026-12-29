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
| 3 | File/RTSP/webcam sources, capture and inference workers, supervisor, `edgevision run --headless`, MediaMTX bench, H4 experiment | done (Windows read-timeout probe pending) |
| 4 | System monitor (psutil, optional NVML), slowest-frame forensics, cost of the instrumentation | done |
| 5 | INT8 quantization, COCO accuracy, micro/offline/live benchmarks, manifest, budgets, report | tooling done; official laptop run pending |

Sprint 2 evidence: on 20 inputs our ONNX Runtime pipeline reproduces Ultralytics' own predictions
exactly for both heads (IoU 1.0, score difference 0); our NMS matches a brute-force reference on
1,000 random cases and OpenCV's `NMSBoxes`; `InferenceSession.run` was shown to release the GIL
(`docs/adr/0002-thread-slot-model.md`).

Sprint 3 evidence: a live 30 FPS source with a 50 ms detector drops about a third of the frames
by design and keeps p99 frame age near 84 ms, while an unbounded queue lets it grow without limit
([`results/h4/`](results/h4/h4_summary.json)); RTSP sources recover after MediaMTX restarts
(`docs/adr/0007-sources-reconnect-and-stuck-reads.md`).

![H4: frame age with a capacity-1 slot vs an unbounded queue](results/h4/h4_frame_age.png)

Sprint 4 evidence: an injected 300 ms stall is reported as the slowest frame with `inference` as
its dominant stage; frames that only waited behind it point back to it (`blocked_by`). Recording
seven stamps plus the bookkeeping costs about 2 us per frame
([`results/overhead/`](results/overhead/instrumentation.json)). Add
`--forensics-out runs/forensics.json` to a run to get the 20 slowest frames with thumbnails.

Sprint 5 status: the benchmark tool chain is in place (`edgevision eval`, `bench`, `report`;
`docs/benchmark-protocol.md`). Two findings so far, measured on a 2-vCPU build VM and therefore
not published as results: with ONNX Runtime 1.32's CPU provider the S8S8 INT8 format was not
fused and ran slower than FP32, while U8S8 fused and ran faster; and the detection head's decode
must stay in FP32 or accuracy collapses (`docs/adr/0009-int8-quantization-and-benchmark-protocol.md`).
Official FP32 vs INT8 numbers will come from the target laptop.

## Running the pipeline

```bash
docker compose -f docker/compose.yaml up -d          # MediaMTX + a 30 FPS test pattern
uv run edgevision run --config configs/default.yaml --headless \
    --source rtsp://localhost:8554/test --duration 60
# no model yet? add: --set detector.kind=fake --set detector.fake_latency_ms=30
```

Other sources: `--source file:videos/clip.mp4`, `--source webcam:0`,
`--source "synthetic:?fps=30&n_frames=300"`. Any config value can be overridden with
`--set key.path=value`. Exit codes: 0 stopped, 1 failed, 2 configuration error, 3 model integrity
error, 4 requested execution provider unavailable.

## Development quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra cpu      # runtime + dev tools, CPU build of ONNX Runtime
uv run pytest -m "not model and not gpu and not slow and not docker and not rtsp"   # CI test job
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
| `docs/benchmark-protocol.md` | How FP32 and INT8 are benchmarked, and how to reproduce the run |
| `docs/adr/` | Architecture Decision Records |
| `docs/licenses-runtime.md` | Licenses of every runtime dependency |

## License

AGPL-3.0-only. The detector is Ultralytics YOLO26, whose code and weights are licensed under
AGPL-3.0; this repository follows the same license. See `docs/adr/0004-model-and-license.md`.
