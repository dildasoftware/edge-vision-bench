# Mixed-precision run, 30 Dec 2026 (accuracy valid, latency invalid)

**Accuracy is valid** (COCO val2017, 5000 images; arithmetic does not depend on load):

| Model | FP32 | INT8 stemhead | Drop |
| --- | --- | --- | --- |
| end2end | 40.26 | 38.87 | 1.39 |
| raw | 40.89 | 39.59 | 1.30 |

**Latency is invalid.** Other programs were using the CPU during the run: the FP32 end2end
model took 195-258 ms at 12 threads, against 23.9 ms in the idle run of the night before
(`../20261229T220911Z_cpu-main`), and a few runs in between were normal (21.1 ms). Only the
accuracy files and the report are kept; the raw timing files stay on the laptop. After this run
the benchmark records each run's `other_load` and flags busy runs (`bench/load.py`), and
`scripts/run_laptop_mixed.ps1 -SpeedOnly` waits for an idle machine before timing.
