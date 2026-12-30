# Benchmark report: cpu-threads

## Environment

- CPU: Intel(R) Core(TM) i5-14500HX (14 physical / 20 logical cores); VNNI: False; AVX-512: False
- OS: Windows 11; Python 3.12.4; ONNX Runtime 1.32.0
- Git: 6cc9a616813d9eef7802cc4221759be0ce57784d (dirty: False); on AC power: True
- Protocol: 3 runs per variant; a run lasts >= 1024 samples and >= 30.0 s; 50 warm-up calls; 30.0 s cool-down; ABAB order (manifest.json `schedule`)

## Model latency (micro benchmark, session.run only)

| Variant | p50 ms | p90 ms | p95 ms | p99 ms | run p50 range | samples |
| --- | --- | --- | --- | --- | --- | --- |
| e2e_fp32@12t | 23.832 | 26.505 | 26.743 | 27.582 | 23.529-24.058 | 3704 |
| e2e_fp32@1t | 95.267 | 100.25 | 102.365 | 105.479 | 95.206-95.715 | 3072 |
| e2e_fp32@2t | 51.998 | 52.964 | 53.406 | 55.26 | 51.851-52.138 | 3072 |
| e2e_fp32@4t | 29.801 | 30.46 | 30.709 | 31.272 | 29.734-29.839 | 3072 |
| e2e_fp32@6t | 22.44 | 24.299 | 25.222 | 26.668 | 22.38-22.596 | 3923 |
| e2e_fp32@8t | 23.757 | 27.547 | 27.922 | 28.645 | 23.756-23.831 | 3696 |
| e2e_int8@12t | 20.971 | 22.932 | 23.675 | 30.049 | 20.896-21.004 | 4180 |
| e2e_int8@1t | 57.403 | 61.033 | 63.148 | 66.188 | 57.366-57.46 | 3072 |
| e2e_int8@2t | 37.401 | 38.544 | 38.782 | 39.812 | 36.807-37.405 | 3072 |
| e2e_int8@4t | 25.056 | 26.488 | 26.689 | 27.28 | 25.053-25.14 | 3549 |
| e2e_int8@6t | 21.224 | 22.259 | 22.855 | 24.085 | 21.204-21.338 | 4198 |
| e2e_int8@8t | 21.385 | 22.293 | 23.144 | 25.117 | 21.333-21.46 | 4162 |

| Variant | vs | speed-up | 95 % CI | significant |
| --- | --- | --- | --- | --- |
| e2e_int8@12t | e2e_fp32@12t | x1.135 | 1.13-1.14 | yes |
| e2e_int8@1t | e2e_fp32@1t | x1.662 | 1.66-1.663 | yes |
| e2e_int8@2t | e2e_fp32@2t | x1.397 | 1.394-1.4 | yes |
| e2e_int8@4t | e2e_fp32@4t | x1.188 | 1.186-1.189 | yes |
| e2e_int8@6t | e2e_fp32@6t | x1.056 | 1.055-1.058 | yes |
| e2e_int8@8t | e2e_fp32@8t | x1.112 | 1.11-1.114 | yes |

## Hypotheses

- **H1: supported** (VNNI: False)
  - e2e_int8@1t: x1.662 (95 % CI 1.66-1.663)
  - e2e_int8@2t: x1.397 (95 % CI 1.394-1.4)
  - e2e_int8@4t: x1.188 (95 % CI 1.186-1.189)
  - e2e_int8@6t: x1.056 (95 % CI 1.055-1.058)
  - e2e_int8@8t: x1.112 (95 % CI 1.11-1.114)
  - e2e_int8@12t: x1.135 (95 % CI 1.13-1.14)
- **H2: no data**
- **H3: no data**

## Budget checks

| Check | status | value | limit |
| --- | --- | --- | --- |
| e2e_fp32@1t: model p90 | unset | 100.25 | - |
| e2e_fp32@1t: detect e2e p95 | unset | - | - |
| e2e_int8@1t: model p90 | unset | 61.033 | - |
| e2e_int8@1t: detect e2e p95 | unset | - | - |
| e2e_fp32@2t: model p90 | unset | 52.964 | - |
| e2e_fp32@2t: detect e2e p95 | unset | - | - |
| e2e_int8@2t: model p90 | unset | 38.544 | - |
| e2e_int8@2t: detect e2e p95 | unset | - | - |
| e2e_fp32@4t: model p90 | unset | 30.46 | - |
| e2e_fp32@4t: detect e2e p95 | unset | - | - |
| e2e_int8@4t: model p90 | unset | 26.488 | - |
| e2e_int8@4t: detect e2e p95 | unset | - | - |
| e2e_fp32@6t: model p90 | unset | 24.299 | - |
| e2e_fp32@6t: detect e2e p95 | unset | - | - |
| e2e_int8@6t: model p90 | unset | 22.259 | - |
| e2e_int8@6t: detect e2e p95 | unset | - | - |
| e2e_fp32@8t: model p90 | unset | 27.547 | - |
| e2e_fp32@8t: detect e2e p95 | unset | - | - |
| e2e_int8@8t: model p90 | unset | 22.293 | - |
| e2e_int8@8t: detect e2e p95 | unset | - | - |
| e2e_fp32@12t: model p90 | unset | 26.505 | - |
| e2e_fp32@12t: detect e2e p95 | unset | - | - |
| e2e_int8@12t: model p90 | unset | 22.932 | - |
| e2e_int8@12t: detect e2e p95 | unset | - | - |

## Figures

![latency_cdf](figures/latency_cdf.png)
