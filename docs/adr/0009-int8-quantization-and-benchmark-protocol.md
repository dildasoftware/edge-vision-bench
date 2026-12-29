# ADR-0009: INT8 quantization recipe and the benchmark protocol

- **Status:** Accepted (Sprint 5, 2026-12-29)
- **Date:** 2026-12-29
- **Owner:** Dilara Bilişik

## Context

Sprint 5 compares FP32 and INT8 YOLO26n on the CPU with ONNX Runtime 1.32 (hypotheses H1 and H2,
REQ-PERF-002, REQ-PERF-003), and must do it in a way that a reader can reproduce and trust:
a fixed protocol, an environment manifest (REQ-REP-001) and a report that flags each hypothesis.
While building the tooling, five behaviours turned up that change the recipe. They were measured
on the build VM (2 vCPUs of an Intel Xeon with AVX-512 VNNI and AMX, 15 GB RAM) on coco128,
which is a smoke set only (see "Limits" below).

## Findings that shaped the decision

1. **S8S8 is not fused by the CPU provider.** ONNX Runtime's quantization guide names S8S8 with
   the QDQ format as its default. For YOLO26n, the S8S8 model kept 633 `DequantizeLinear` nodes
   and 90 float `Conv` nodes after graph optimization, and ran 2.5x *slower* than FP32 with
   2 threads (e2e head, p50 136.5 ms vs 54.5 ms) and 3.1x slower with 1 thread (222.5 vs
   71.7 ms). The same model in **U8S8** (uint8 activations, int8 weights) fused completely
   (102 `QLinearConv`, plus `QLinearSigmoid` and `QLinearMul`) and ran 1.3-1.4x faster than
   FP32 (39.3 ms and 53.6 ms); the raw head gained 1.4-1.5x. The guide warns that U8S8 can
   saturate on x86 CPUs *without* VNNI.
2. **The detection-head decode must stay in FP32.** The last module (`/model.23/`) turns conv
   outputs into pixel boxes (0-640) and sigmoid scores (0-1) and concatenates them. One 8-bit
   scale cannot hold both ranges: quantizing those ops gave **mAP 0.00**. Excluding the direct
   (non-conv) ops of that module, found by name, restored accuracy; the head's convolutions are
   still quantized.
3. **Histogram calibration needs chunking.** Percentile and Entropy calibration keep every
   intermediate tensor; with 100 images at 640 px the process was killed for running out of
   memory. Calibrating in chunks (`CalibStridedMinMax` with a reader that implements `__len__`
   and `set_range`) kept the peak near 3.9 GB.
4. **`quant_pre_process` needs `skip_symbolic_shape=True`.** Its symbolic shape pass imports
   sympy, which we do not ship; the model has static shapes, so ONNX shape inference is enough.
5. **mAP must be measured the way Ultralytics measures it.** With our predict-time decoding the
   raw head scored 46.91 on coco128 against Ultralytics' 48.05. Ultralytics validation uses
   `conf=0.001`, `iou=0.7`, `max_det=300` and **multi-label** decoding for the NMS head (one box
   per class above the threshold). With `multi_label` added to our decoder we get 48.01, and
   47.70 vs 47.74 for the end-to-end head.

Smoke numbers on coco128 (128 train2017 images; calibration images overlap the evaluation set):

| Model (e2e head unless noted) | mAP50-95 | p50, 2 threads |
| --- | --- | --- |
| FP32 | 47.70 | 54.5 ms |
| INT8 U8S8, per-channel, MinMax | 46.59 | 39.3 ms |
| INT8 U8S8, per-tensor, MinMax | 44.07 | 39.0 ms |
| INT8 U8S8, per-channel, Percentile | 46.22 | - |
| INT8 S8S8, per-channel | 44.95 | 136.5 ms |
| INT8 U8S8, head decode quantized too | 0.00 | - |
| Dynamic INT8 (negative control) | 47.28 | 318.8 ms |
| Raw head FP32 / INT8 U8S8 per-channel | 48.01 / 45.63 | 50.2 / 35.7 ms |

## Decision

- **Default INT8 recipe:** static post-training quantization, QDQ format, **U8S8**, per-channel
  weights, MinMax calibration on a fixed set of COCO **train2017** images (100 and 300, seed 42;
  never val2017), with the head's decode ops excluded. S8S8, per-tensor, Percentile/Entropy,
  "full head" and dynamic INT8 stay available as ablations (`scripts/quantize.py`).
- **INT8 files are local.** They depend on the calibration images, so `scripts/quantize.py`
  writes them and their manifest to `models/local/` (git-ignored). The committed
  `models/manifest.json` stays FP32-only, which keeps the working tree clean for benchmark runs
  (the manifest records `git.dirty` from tracked files only). Every INT8 entry records the source
  model's SHA-256 and the calibration set's `calib.json` hash. Re-running the quantization on
  the VM with the same inputs produced a byte-identical file.
- **Accuracy:** pycocotools `COCOeval` on full COCO val2017 with the Ultralytics validation
  settings above. An FP32 result more than 1.0 point from the published value (40.9 raw head,
  40.1 end-to-end head, Ultralytics YOLO26 docs) stops the sprint: it means a pre- or
  post-processing bug, not a model property.
- **Latency protocol** (`docs/benchmark-protocol.md`): three measurements per variant.
  - *micro*: `session.run` on one fixed preprocessed image (H1);
  - *offline*: the whole pipeline with every frame processed. Its queue wait is back-pressure
    (up to two service times), so it reports **service time** (dequeue to done), throughput,
    the stage breakdown and the postprocess-time-vs-detections data for H3;
  - *live*: the whole pipeline with the source paced at the camera rate and stale frames
    dropped. Its **detection end-to-end p95** is what the REQ-PERF-002 budget is checked against.
  Each run lasts at least 1,024 samples **and** 60 s after 50 warm-up calls; five runs per
  variant in ABAB order with a 60 s cool-down; speed-ups carry a 95 % bootstrap interval and are
  called significant only when the interval excludes 1.0.
- **Where `bench` sits:** `edgevision.bench` drives real detectors and the real pipeline, so it
  belongs to the outer (app) ring next to `headless`; only the CLI imports it. The layering test
  enforces this.

## Consequences

- The VNNI question matters for the target laptop: Intel's specification page for the
  i5-14500HX lists extensions only up to AVX2, so whether it reports AVX-VNNI is
  **[to be verified]** from the CPU flags in the first manifest. If it does not, U8S8 may
  saturate and the S8S8 vs U8S8 comparison must be repeated there before H1 is judged.
- First outside sign: on a GitHub Actions runner (CPU flags not recorded) the tiny-model test
  in `tests/unit/test_quantize.py` showed one box value off by about 14 % after U8S8
  quantization, where the build VM stayed within 5 %. This fits the documented saturation, but
  the runner's VNNI support was not checked, so it is a hint, not proof. INT8 mAP on the laptop
  settles it for the target.
- The latency budgets in `configs/budgets.yaml` stay `null` (reported as UNSET, never as a pass)
  until the first official run on the laptop; the owner fixes them from those numbers.
- coco128 is licensed GPL-3.0 by its distributor and COCO images carry their own terms; neither
  is committed. Only result files are.

## Limits

The VM numbers are not representative of the target CPU (different core count, AVX-512 and AMX,
shared host). coco128 is 128 images, and the calibration set was drawn from the same images, so
its accuracy drops are optimistic. Official numbers come from the laptop run.

## Sources

- ONNX Runtime, "Quantize ONNX models": QDQ vs QOperator, S8S8 default, U8S8 saturation on
  non-VNNI x86, per-channel advice, `quant_pre_process`.
- Ultralytics YOLO26 documentation: published COCO val2017 mAP50-95 per head.
- Ultralytics 8.4.265 source: validation defaults (`conf=0.001`, `iou=0.7`, `max_det=300`,
  multi-label NMS) and `coco80_to_coco91_class()`.
