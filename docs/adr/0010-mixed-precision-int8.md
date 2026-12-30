# ADR-0010: Mixed-precision INT8 (first convolution and detection head in FP32)

- **Status:** Accuracy confirmed on full COCO val2017; speed on the target laptop pending
- **Date:** 2026-12-30
- **Owner:** Dilara Bilişik

## Context

The official laptop run (results/bench/20261229T220911Z_cpu-main) showed that the ADR-0009 recipe
(U8S8, per-channel, MinMax, 300 calibration images, head decode in FP32) loses 3.57 mAP50-95
points on the end-to-end head and 2.12 on the raw head over COCO val2017. REQ-PERF-003 allows
1.5. The model speed-up was x1.13 at the default 12 threads (x1.66 at 1 thread).

## Screening

`scripts/int8_mixed_precision.py` quantizes the model once per configuration, keeps the nodes
that match the configuration's patterns in FP32, and scores each variant against FP32 on the
same images. Calibration: the laptop's 100-image train2017 set (seed 42). Evaluation: the first
197 val2017 images by id. Accuracy depends on the arithmetic, not on the CPU, so this ran on the
build VM. Raw numbers: `results/int8_screening/`.

| Kept in FP32 | Calibration | e2e drop | raw drop |
| --- | --- | --- | --- |
| nothing (ADR-0009 recipe) | MinMax | 3.35 | 1.95 |
| nothing | Percentile 99.999 | 2.53 | - |
| first conv (`/model.0/`, 3 nodes) | MinMax | 2.37 | 2.03 |
| attention blocks (`/model.10/`, `/model.22/`) | MinMax | 3.59-4.42 | - |
| head class branch (`cv3`) | MinMax | 2.07 | - |
| whole head (`/model.23/`) | MinMax | 1.64 | - |
| neck and head (`/model.16/`-`/model.23/`) | MinMax | 1.59 | - |
| **first conv + whole head (63 nodes)** | **MinMax** | **1.41** | **0.75** |
| first conv + whole head | Percentile | 1.29 | 1.78 |

The subset reproduces the full-set loss (3.35 vs 3.57 for the e2e head), but at 197 images
differences of a few tenths are within noise.

## Decision (proposed)

Recipe `stemhead` (`bench.quantize.RECIPES`): U8S8 per-channel MinMax as in ADR-0009, plus the
first convolution and the whole detection head (box and class branches) in FP32. It is the best
single recipe for both heads; Percentile helps one head and hurts the other, so MinMax stays.
Keeping the attention blocks in FP32 made accuracy worse, so they stay quantized.

## Confirmation on full val2017 (target laptop, 300 calibration images)

| Model | FP32 | INT8 ADR-0009 recipe | INT8 stemhead |
| --- | --- | --- | --- |
| end2end | 40.26 | 36.69 (-3.57) | 38.87 (**-1.39**) |
| raw | 40.89 | 38.77 (-2.12) | 39.59 (**-1.30**) |

Both drops are inside the REQ-PERF-003 limit of 1.5 points, so H2 holds with this recipe
(`results/bench/20261230T082216Z_cpu-mixed`). The timing from the same run is invalid (the
laptop was busy, see that folder's NOTE.md) and is being repeated.

## Consequences and open points

- Model size grows from 3.1 to about 3.5 MB (FP32: 9.4 MB).
- The FP32 head adds float work and Q/DQ boundaries, so the speed-up may shrink. The build VM
  is too noisy to say by how much; `scripts/run_laptop_mixed.ps1` measures it on the laptop
  (default and 6 threads) and confirms mAP on full val2017. If the full-set drop stays above
  1.5 points, or the speed-up disappears, this ADR is rejected and the report states that
  post-training INT8 does not pay off for YOLO26n on this CPU; quantization-aware training would
  be the next option, outside the Sprint 5 scope.
