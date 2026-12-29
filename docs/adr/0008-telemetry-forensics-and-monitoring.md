# ADR-0008: Tail forensics, system monitor and the cost of measuring

- **Status:** Accepted (Sprint 4, 2026-12-29)
- **Date:** 2026-12-29
- **Owner:** Dilara Bilişik

## Context

Plan idea 2 ("black box recorder") and REQ-OBS-002: report the 20 slowest frames with their
dominant stage, so a p99 spike can be explained instead of just reported. The runtime also needs
CPU, memory and GPU context. And the instrumentation must cost far less than what it measures
(plan S4 target: an empty interval < 5 us).

## Decision

- **Ranking metric.** Frames are ranked by end-to-end detection latency (`t_rules_done -
  t_capture`), the latency a user experiences. `TailForensics` keeps the K slowest in a min-heap.
  A frame that does not enter the top K costs one comparison, plus one append to a 16-entry
  history.
- **Dominant stage.** The stage with the largest share of the end-to-end time. It is reported
  with its share, the detection count, the drops just before the frame, and a CPU/RSS context
  from the system monitor.
- **Victims point to culprits.** In offline mode a stall is inherited by the frames queued behind
  it: the one in the slot and the one the capture thread is holding. Those victims can rank
  *above* the stalled frame by end-to-end time. Every frame whose dominant stage is `queue_wait`
  therefore carries `blocked_by`: of the recent frames, the one whose processing overlapped most
  of its wait. The injected-stall test checks both modes:
  - live: the stalled frame ranks first, with `inference` as its dominant stage;
  - offline: the stalled frame and its two victims are the top three, and both victims point
    back to it.
- **Thumbnails.** Each kept frame gets a thumbnail at most 160 px wide, downscaled at once. A
  reference to a full 1080p frame would hold about 6 MB per entry. Thumbnails are JPEG-encoded
  only when a report is written (`--forensics-out`, later `/api/forensics`).
- **System monitor.** psutil at 1 Hz on a daemon thread into a bounded ring.
  - NVML (`nvidia-ml-py`, module `pynvml`) is optional. The API names were checked against
    13.620.70, and on a machine without NVIDIA `nvmlInit()` raises `NVMLError_LibraryNotFound`.
  - When the package is missing, there is no driver, or a call fails, the GPU fields stay empty
    and `gpu_status` explains why. The monitor never raises.
  - It lives in `telemetry/` and has its own thread, because `telemetry` may not import
    `pipeline` (dependency rule).

## Measured cost of the instrumentation

`scripts/measure_overhead.py` measured these on the 2-vCPU build VM (Python 3.12, CPython). The
raw numbers are in `results/overhead/instrumentation.json`.

| What | p50 | p99 |
| --- | --- | --- |
| Empty interval (two back-to-back `now_ns()`) | 0.066 us | 0.089 us |
| One stamp (`trace.x = clock.now_ns()`) | 0.088 us | 0.123 us |
| Ring-buffer record | 0.93 us | 1.51 us |
| Forensics offer (common path) | 0.40 us | 0.80 us |
| **Per frame** (7 stamps + record + offer) | **~1.9 us** | |

Against roughly 50 ms of inference per frame, the per-frame cost is about 0.004 %. The 5 us
target is met with a wide margin. A unit test keeps loose bounds (5 us for an empty interval and
a stamp, 50 us for the per-frame bookkeeping) so shared CI runners do not cause flaky failures.

## Alternatives considered

| Option | Why not |
| --- | --- |
| Rank by service time (`t_rules_done - t_dequeue`) | Hides queueing, which is half of what a user sees in live mode; victims would vanish instead of being explained |
| Keep full frames for the top K | Up to ~120 MB at 1080p for K = 20 |
| Sample traces instead of recording every frame | The p99 needs every frame; the full cost is already ~2 us |
| A separate monitoring process | Its timestamps would come from another process's clock (ADR-0002) |

## Verification

- `tests/unit/test_forensics.py`
- `tests/unit/test_system_monitor.py` (psutil and NVML replaced by test doubles)
- `tests/fault/test_injected_stall.py` (REQ-OBS-002)
- `tests/unit/test_instrumentation_cost.py`
