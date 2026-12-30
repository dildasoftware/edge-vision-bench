# Benchmark report: cpu-mixed

## Environment

- CPU: Intel(R) Core(TM) i5-14500HX (14 physical / 20 logical cores); AVX-VNNI: -; AVX-512 VNNI: False; AVX-512: False (- = not detectable on this OS)
- OS: Windows 11; Python 3.12.4; ONNX Runtime 1.32.0
- Git: db5c829bf56d942e28f7e95897ce48259da5dee7 (dirty: False); on AC power: True
- Protocol: 3 runs per variant; a run lasts >= 1024 samples and >= 60.0 s; 50 warm-up calls; 30.0 s cool-down; ABAB order (manifest.json `schedule`)

## Model latency (micro benchmark, session.run only)

| Variant | p50 ms | p90 ms | p95 ms | p99 ms | run p50 range | samples |
| --- | --- | --- | --- | --- | --- | --- |
| e2e_fp32@12t | 194.952 | 219.94 | 231.03 | 253.723 | 194.412-257.964 | 3072 |
| e2e_fp32@6t | 59.545 | 61.355 | 62.492 | 69.047 | 59.255-59.639 | 3072 |
| e2e_int8_mp@12t | 163.944 | 188.237 | 198.162 | 241.249 | 161.792-168.718 | 3072 |
| e2e_int8_mp@6t | 53.581 | 55.024 | 55.737 | 60.191 | 53.513-54.128 | 3327 |
| raw_fp32@12t | 183.819 | 214.36 | 226.043 | 257.222 | 21.112-197.279 | 4842 |
| raw_fp32@6t | 56.112 | 57.794 | 59.065 | 65.825 | 55.958-56.135 | 3237 |
| raw_int8_mp@12t | 158.173 | 179.44 | 186.884 | 208.666 | 20.636-160.033 | 3563 |
| raw_int8_mp@6t | 50.21 | 51.494 | 52.08 | 54.927 | 49.965-50.806 | 3548 |

| Variant | vs | speed-up | 95 % CI | significant |
| --- | --- | --- | --- | --- |
| e2e_int8_mp@12t | e2e_fp32@12t | x1.218 | 1.211-1.226 | yes |
| e2e_int8_mp@6t | e2e_fp32@6t | x1.107 | 1.105-1.108 | yes |
| raw_int8_mp@12t | raw_fp32@12t | x0.154 | 0.153-0.155 | yes |
| raw_int8_mp@6t | raw_fp32@6t | x1.116 | 1.114-1.117 | yes |

## Live pipeline (paced source, stale frames dropped)

| Variant | frames | drop rate | e2e p50 | e2e p95 | e2e p99 | service p95 |
| --- | --- | --- | --- | --- | --- | --- |
| e2e_fp32@12t | 522 | 0.8301 | 248.615 | 309.667 | 350.103 | 284.84 |
| e2e_fp32@6t | 1389 | 0.5479 | 91.678 | 109.372 | 121.276 | 83.731 |
| e2e_int8_mp@12t | 603 | 0.8037 | 211.495 | 255.878 | 279.031 | 232.154 |
| e2e_int8_mp@6t | 1476 | 0.5195 | 85.779 | 101.759 | 112.94 | 76.385 |
| raw_fp32@12t | 444 | 0.8555 | 246.867 | 295.642 | 316.87 | 272.835 |
| raw_fp32@6t | 1405 | 0.5426 | 89.906 | 105.551 | 115.397 | 78.918 |
| raw_int8_mp@12t | 528 | 0.8281 | 208.243 | 242.721 | 263.269 | 221.212 |
| raw_int8_mp@6t | 1877 | 0.389 | 72.995 | 96.967 | 104.878 | 71.155 |

## Accuracy (pycocotools)

| Variant | images | mAP50-95 | mAP50 | drop vs FP32 |
| --- | --- | --- | --- | --- |
| e2e_fp32 | 5000 | 40.26 | 55.79 | - |
| e2e_int8_mp | 5000 | 38.87 | 54.31 | 1.39 |
| raw_fp32 | 5000 | 40.89 | 56.87 | - |
| raw_int8_mp | 5000 | 39.59 | 55.41 | 1.3 |

## Hypotheses

- **H1: not supported** (VNNI: None)
  - e2e_int8_mp@12t: x1.218 (95 % CI 1.211-1.226)
  - raw_int8_mp@12t: x0.154 (95 % CI 0.153-0.155)
  - e2e_int8_mp@6t: x1.107 (95 % CI 1.105-1.108)
  - raw_int8_mp@6t: x1.116 (95 % CI 1.114-1.117)
- **H2: supported**
  - e2e_int8_mp: -1.39 points
  - raw_int8_mp: -1.3 points
- **H3: no data**

## Budget checks

| Check | status | value | limit |
| --- | --- | --- | --- |
| e2e_fp32@12t: model p90 | unset | 219.94 | - |
| e2e_fp32@12t: detect e2e p95 | unset | 309.667 | - |
| e2e_int8_mp@12t: model p90 | unset | 188.237 | - |
| e2e_int8_mp@12t: detect e2e p95 | unset | 255.878 | - |
| raw_fp32@12t: model p90 | unset | 214.36 | - |
| raw_fp32@12t: detect e2e p95 | unset | 295.642 | - |
| raw_int8_mp@12t: model p90 | unset | 179.44 | - |
| raw_int8_mp@12t: detect e2e p95 | unset | 242.721 | - |
| e2e_fp32@6t: model p90 | unset | 61.355 | - |
| e2e_fp32@6t: detect e2e p95 | unset | 109.372 | - |
| e2e_int8_mp@6t: model p90 | unset | 55.024 | - |
| e2e_int8_mp@6t: detect e2e p95 | unset | 101.759 | - |
| raw_fp32@6t: model p90 | unset | 57.794 | - |
| raw_fp32@6t: detect e2e p95 | unset | 105.551 | - |
| raw_int8_mp@6t: model p90 | unset | 51.494 | - |
| raw_int8_mp@6t: detect e2e p95 | unset | 96.967 | - |
| e2e_fp32: |mAP - published 40.1| | pass | 0.16 | 1.0 |
| e2e_int8_mp: mAP drop vs FP32 | pass | 1.39 | 1.5 |
| raw_fp32: |mAP - published 40.9| | pass | 0.01 | 1.0 |
| raw_int8_mp: mAP drop vs FP32 | pass | 1.3 | 1.5 |

## Figures

![latency_cdf](figures/latency_cdf.png)
![pareto](figures/pareto.png)
