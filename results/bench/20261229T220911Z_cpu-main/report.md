# Benchmark report: cpu-main

## Environment

- CPU: Intel(R) Core(TM) i5-14500HX (14 physical / 20 logical cores); VNNI: False; AVX-512: False
- OS: Windows 11; Python 3.12.4; ONNX Runtime 1.32.0
- Git: 6cc9a616813d9eef7802cc4221759be0ce57784d (dirty: False); on AC power: True
- Protocol: 5 runs per variant; a run lasts >= 1024 samples and >= 60.0 s; 50 warm-up calls; 60.0 s cool-down; ABAB order (manifest.json `schedule`)

## Model latency (micro benchmark, session.run only)

| Variant | p50 ms | p90 ms | p95 ms | p99 ms | run p50 range | samples |
| --- | --- | --- | --- | --- | --- | --- |
| e2e_fp32@12t | 23.869 | 26.616 | 26.883 | 27.472 | 23.68-26.692 | 11774 |
| e2e_int8@12t | 21.207 | 23.191 | 23.834 | 30.026 | 21.012-22.046 | 13736 |
| raw_fp32@12t | 21.044 | 23.094 | 23.37 | 23.958 | 20.964-21.197 | 14000 |
| raw_int8@12t | 18.486 | 20.298 | 20.913 | 22.917 | 18.348-29.456 | 14675 |

| Variant | vs | speed-up | 95 % CI | significant |
| --- | --- | --- | --- | --- |
| e2e_int8@12t | e2e_fp32@12t | x1.13 | 1.127-1.134 | yes |
| raw_int8@12t | raw_fp32@12t | x1.13 | 1.128-1.133 | yes |

## Offline pipeline (every frame processed; service = dequeue to done)

| Variant | frames | throughput FPS | service p50 | service p95 | service p99 | inference p50 | postprocess p50 / p99 | mean detections |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e2e_fp32@12t | 5120 | 30.43 | 31.188 | 37.705 | 38.849 | 23.618 | 0.211 / 0.326 | 4.66 |
| e2e_int8@12t | 5120 | 33.38 | 28.054 | 40.236 | 41.606 | 21.389 | 0.208 / 0.319 | 3.86 |
| raw_fp32@12t | 5120 | 32.3 | 29.387 | 35.347 | 36.767 | 21.174 | 0.715 / 1.71 | 4.73 |
| raw_int8@12t | 5120 | 36.91 | 25.555 | 34.628 | 38.644 | 18.631 | 0.588 / 1.309 | 4.7 |

## Live pipeline (paced source, stale frames dropped)

| Variant | frames | drop rate | e2e p50 | e2e p95 | e2e p99 | service p95 |
| --- | --- | --- | --- | --- | --- | --- |
| e2e_fp32@12t | 5077 | 0.0084 | 41.07 | 57.359 | 64.648 | 37.826 |
| e2e_int8@12t | 5112 | 0.0016 | 29.029 | 49.202 | 57.233 | 40.881 |
| raw_fp32@12t | 5118 | 0.0004 | 34.841 | 42.888 | 51.516 | 35.648 |
| raw_int8@12t | 5120 | 0.0 | 25.26 | 37.17 | 45.694 | 32.799 |

## Accuracy (pycocotools)

| Variant | images | mAP50-95 | mAP50 | drop vs FP32 |
| --- | --- | --- | --- | --- |
| e2e_fp32 | 5000 | 40.26 | 55.79 | - |
| e2e_int8 | 5000 | 36.69 | 52.14 | 3.57 |
| raw_fp32 | 5000 | 40.89 | 56.87 | - |
| raw_int8 | 5000 | 38.77 | 55.06 | 2.12 |

## Hypotheses

- **H1: supported** (VNNI: False)
  - e2e_int8@12t: x1.13 (95 % CI 1.127-1.134)
  - raw_int8@12t: x1.13 (95 % CI 1.128-1.133)
- **H2: refuted**
  - e2e_int8: -3.57 points
  - raw_int8: -2.12 points
- **H3: supported**
  - raw: slope 0.03702 ms/detection, postprocess p99 1.71 ms
  - end2end: slope 0.00092 ms/detection, postprocess p99 0.326 ms

## Budget checks

| Check | status | value | limit |
| --- | --- | --- | --- |
| e2e_fp32@12t: model p90 | unset | 26.616 | - |
| e2e_fp32@12t: detect e2e p95 | unset | 57.359 | - |
| e2e_int8@12t: model p90 | unset | 23.191 | - |
| e2e_int8@12t: detect e2e p95 | unset | 49.202 | - |
| raw_fp32@12t: model p90 | unset | 23.094 | - |
| raw_fp32@12t: detect e2e p95 | unset | 42.888 | - |
| raw_int8@12t: model p90 | unset | 20.298 | - |
| raw_int8@12t: detect e2e p95 | unset | 37.17 | - |
| e2e_fp32: |mAP - published 40.1| | pass | 0.16 | 1.0 |
| e2e_int8: mAP drop vs FP32 | fail | 3.57 | 1.5 |
| raw_fp32: |mAP - published 40.9| | pass | 0.01 | 1.0 |
| raw_int8: mAP drop vs FP32 | fail | 2.12 | 1.5 |

## Figures

![latency_cdf](figures/latency_cdf.png)
![stage_breakdown](figures/stage_breakdown.png)
![pareto](figures/pareto.png)
![h3_postprocess](figures/h3_postprocess.png)
