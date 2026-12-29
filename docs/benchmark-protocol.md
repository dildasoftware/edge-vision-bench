# Benchmark protocol (Sprint 5)

How FP32 and INT8 YOLO26n are compared on the CPU, and how to reproduce the official run on the
target laptop. The reasoning behind each choice is in
[`adr/0009-int8-quantization-and-benchmark-protocol.md`](adr/0009-int8-quantization-and-benchmark-protocol.md).

## What is measured

| Mode | What runs | Reported | Used for |
| --- | --- | --- | --- |
| `micro` | `session.run` on one fixed preprocessed image (`tests/fixtures/images/bus.jpg`) | p50/p90/p95/p99, run-median range, RSS after session open | H1, speed-up with 95 % bootstrap CI |
| `offline` | whole pipeline, every frame processed (`source.mode=offline`) | service time (dequeue to done), throughput, stage breakdown, postprocess time vs detections | H3, where the time goes |
| `live` | whole pipeline, source paced at `pipeline.live_fps`, stale frames dropped | detection end-to-end p50/p95/p99 (capture to done), drop rate | REQ-PERF-002 budget |
| accuracy | pycocotools `COCOeval` on COCO val2017, Ultralytics validation settings | mAP50-95, mAP50, drop vs FP32 | H2, REQ-PERF-003, FP32 sanity check |

Offline queue wait is back-pressure (the capture thread runs ahead and blocks), so offline
end-to-end latency is not a latency and is not reported as one.

Protocol (`configs/bench_cpu.yaml`): 50 warm-up calls; each run lasts at least 1,024 samples
**and** 60 s; 5 runs per variant; ABAB order (A B C D, A B C D, ...); 60 s cool-down between
runs. The exact order is stored in `manifest.json` under `schedule`.

Every result folder starts with `manifest.json`: OS, Python, CPU model and flags (VNNI,
AVX-512), memory, GPU (nvidia-smi), package versions, ONNX Runtime version and providers, git
commit and whether tracked files were modified, container/WSL, power state and the Windows power
plan, the full plan and the SHA-256 of every model. Without a complete manifest nothing is
written (REQ-REP-001). Host and user names are not recorded.

## Files

| Path | Committed | Content |
| --- | --- | --- |
| `configs/bench_cpu.yaml` | yes | official plan: 4 variants x (micro, offline, live) x 5 runs + accuracy |
| `configs/bench_cpu_threads.yaml` | yes | thread sweep 1/2/4/6/8/12 on the hybrid CPU, micro only |
| `configs/bench_smoke_coco128.yaml` | yes | tool-chain smoke test on coco128 (not a benchmark) |
| `configs/budgets.yaml` | yes | budget contract; latency limits stay `null` until fixed with the owner |
| `data/coco/`, `data/calib/` | no | COCO images and annotations, calibration sets |
| `models/local/` | no | INT8 variants and their own `manifest.json` |
| `results/bench/<UTC time>_<plan>/` | yes, for runs the README cites | manifest, raw runs, `summary.json`, `report.md`, figures |
| `runs/bench/` | no | `--quick` dry runs |

## Official run on the target laptop (Windows, PowerShell)

Before starting: laptop on AC power, Windows power mode set to best performance, other heavy
programs closed. Run every command from the repository root.

1. **Environment and FP32 models.**

   ```powershell
   uv sync --extra cpu
   uv venv .venvs\tools --python 3.12
   uv pip install --python .venvs\tools\Scripts\python.exe -r scripts\requirements-tools.txt
   .venvs\tools\Scripts\python.exe scripts\export_onnx.py --imgsz 640
   uv run edgevision verify-model models\yolo26n_end2end_640.onnx
   uv run edgevision verify-model models\yolo26n_raw_640.onnx
   ```

   If `verify-model` reports a hash mismatch, the export on Windows is not byte-identical to the
   committed one **[to be verified]**. Stop there and report it; do not edit the manifest.

2. **COCO val2017 and annotations** (about 1 GB). From <https://cocodataset.org/#download>:
   "2017 Val images" and "2017 Train/Val annotations". Unpack so that these exist:

   ```text
   data\coco\val2017\000000000139.jpg ...           (5,000 images)
   data\coco\annotations\instances_val2017.json
   data\coco\annotations\instances_train2017.json
   ```

3. **Calibration sets** from train2017 (never val2017). The script downloads only the chosen
   images (about 160 KB each):

   ```powershell
   uv run python scripts\make_calib_set.py --n 100 --seed 42 --coco-train-json data\coco\annotations\instances_train2017.json
   uv run python scripts\make_calib_set.py --n 300 --seed 42 --coco-train-json data\coco\annotations\instances_train2017.json
   ```

4. **INT8 variants** (written to `models\local\`):

   ```powershell
   uv run python scripts\quantize.py --model models\yolo26n_end2end_640.onnx --calib data\calib\calib_300_seed42 --per-channel
   uv run python scripts\quantize.py --model models\yolo26n_raw_640.onnx --calib data\calib\calib_300_seed42 --per-channel
   ```

   Optional ablations: `--calib data\calib\calib_100_seed42`, `--calib-method percentile`,
   per-tensor (leave out `--per-channel`), `--activations s8`, `--full-head`, `--dynamic`.

5. **FP32 sanity check first.** Both must be within 1.0 point of the published values (raw head
   40.9, end-to-end head 40.1). If not, stop: it is a pipeline bug, not a model property.

   ```powershell
   uv run edgevision eval models\yolo26n_end2end_640.onnx --images data\coco\val2017 --annotations data\coco\annotations\instances_val2017.json --out results\eval\e2e_fp32.json
   uv run edgevision eval models\yolo26n_raw_640.onnx --images data\coco\val2017 --annotations data\coco\annotations\instances_val2017.json --out results\eval\raw_fp32.json
   ```

6. **Dry run, then the official run.** The dry run takes a few minutes and proves the chain
   works. The official run takes about 2 hours (60 s runs and 60 s cool-downs dominate) and the
   thread sweep about 40 minutes; these are estimates, the log prints each run's duration.

   ```powershell
   uv run edgevision bench --plan configs\bench_cpu.yaml --quick
   uv run edgevision bench --plan configs\bench_cpu.yaml
   uv run edgevision bench --plan configs\bench_cpu_threads.yaml
   ```

7. **Report.** Each run writes `report.md` and `figures\` into its folder. After the budget is
   fixed, rebuild the report without re-measuring:

   ```powershell
   uv run edgevision report results\bench\<folder> --budgets configs\budgets.yaml
   ```

What to send back: the two result folders (or at least their `manifest.json`, `summary.json` and
`report.md`) and the two `results\eval\*.json` files. The CPU flags in the manifest settle
whether the i5-14500HX reports AVX-VNNI **[to be verified]**; from the live end-to-end p95 the
owner fixes `detect_e2e_p95_ms` in `configs/budgets.yaml` (REQ-PERF-002).

## Smoke test anywhere

With coco128 (Ultralytics' 128 train2017 images, the `coco128.zip` release asset of
ultralytics/assets, unpacked to `data/coco128/`):

```bash
uv run python scripts/make_coco128_annotations.py --root data/coco128
uv run python scripts/make_calib_set.py --n 100 --seed 42 --from-dir data/coco128/images/train2017
uv run python scripts/quantize.py --model models/yolo26n_end2end_640.onnx --calib data/calib/calib_100_seed42 --per-channel
uv run python scripts/quantize.py --model models/yolo26n_raw_640.onnx --calib data/calib/calib_100_seed42 --per-channel
uv run edgevision bench --plan configs/bench_smoke_coco128.yaml --quick
```

The calibration images of that smoke set overlap its evaluation images, so its accuracy drops
are optimistic; it checks the tool chain, not the model.
