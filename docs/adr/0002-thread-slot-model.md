# ADR-0002: Single process, worker threads and capacity-1 "latest" slots

- **Status:** Accepted — to be validated by the GIL experiment in Sprint 2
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
