# ADR-0002: Single process, worker threads and capacity-1 "latest" slots

- **Status:** Accepted — validated by the Sprint 2 GIL experiment (2026-12-29)
- **Date:** 2026-12-29
- **Owner:** Dilara Bilişik

## Context

Video capture, inference and JPEG encoding run at different rates. A synchronous loop lets
latency grow without bound when the source is faster than inference; an unbounded queue does the
same and also grows memory. All latency timestamps should come from one monotonic clock.

## Decision

- One process; worker threads for capture, inference, encoding, system monitoring and
  supervision; asyncio only in the web layer.
- Stages are connected by `LatestSlot` objects of capacity one. In live mode a new item replaces
  an unconsumed one and the drop is counted; in offline (benchmark) mode the producer blocks.
- No unbounded queues, lists or dictionaries on the hot path.

## Alternatives considered

| Option | Why not |
| --- | --- |
| `queue.Queue(maxsize=1)` | "Drop the old item" needs `get_nowait` + `put`, which races with the consumer; no drop counter |
| Multiprocessing | Per-frame copies (about 6.2 MB for a 1080p BGR frame) or shared-memory complexity; timestamps from separate processes are harder to compare |
| Asyncio for the pipeline | CPU-bound inference would block the event loop |

## Consequences

- Bounded memory: at most about four frames in flight in live mode.
- Relies on OpenCV and ONNX Runtime releasing the GIL during heavy native work.

## Verification

- Sprint 1: `LatestSlot` stress and invariant tests.
- Sprint 2: `tests/experiments/test_gil_release.py`. If two concurrent `session.run` calls are not
  at least 1.3x faster than sequential calls, this ADR is revisited with the owner before
  continuing.

## Result of the GIL experiment (Sprint 2, 2026-12-29)

Environment: build VM, 2 vCPUs (Intel Xeon @ 2.30 GHz, KVM), Python 3.12, ONNX Runtime 1.32.0
CPU provider, `intra_op_threads=1` so one `run` call keeps one core busy. Not the target laptop.

| Measurement | Synthetic MatMul chain (~20 ms/call) | YOLO26n raw (~50 ms/call) | YOLO26n end2end (~50 ms/call) |
| --- | --- | --- | --- |
| Progress share of a pure-Python thread during `run` (1.0 = unaffected, ~0 = GIL held) | 0.86–1.01 | 0.79–1.02 | 0.79–1.00 |
| Speed-up, two concurrent `run` vs sequential (median of 9 trials) | x1.85–1.97 | x1.38–1.94 (one outlier x1.08) | x1.90–1.93 |
| Speed-up, `run` next to pure-Python work (median of 9) | x1.54–1.59 | x1.57–1.81 | x1.76–1.82 |

Conclusion: `InferenceSession.run` releases the GIL; other Python threads keep running at close
to full speed during inference. The 1.3x criterion is met and the thread design stands.

Findings to carry forward:

- **Switch-interval wait.** A thread returning from `run` waits up to `sys.getswitchinterval()`
  (5 ms by default) for a busy Python thread to release the GIL. With very short calls (0.7 ms)
  this dominated and the run-next-to-Python speed-up fell to x0.98. For YOLO26n (~50 ms) it is a
  bounded extra delay of up to ~5 ms per frame, which matters for p99. Sprint 3/5 will measure the
  inference worker's GIL wait and, if it shows in the tail, lower the switch interval or keep the
  other threads' Python work small.
- **Noisy speed-up on shared VMs.** Single trials of the two-thread speed-up ranged from x1.05 to
  x2.8 on the build VM (hypervisor steal time was negligible, so the cause is likely host-level
  core sharing). The CI test therefore uses the progress share, which does not depend on how
  free the second core is; the speed-up test is marked `slow` and run locally.
