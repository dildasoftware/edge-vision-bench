# ADR-0007: Frame sources, reconnects and stuck reads

- **Status:** Accepted (Sprint 3, 2026-12-29); Windows read-timeout behaviour still to be measured
- **Date:** 2026-12-29
- **Owner:** Dilara Bilişik

## Context

Live sources fail in three different ways, and each needs a different detector:

1. **Clean disconnect.** The publisher stops or the server closes the TCP connection.
2. **Stall.** The connection stays open but no data arrives (frozen camera, network partition).
3. **Stuck call.** A driver or library call never returns at all.

Plan §2.2 asked for OpenCV's `CAP_PROP_READ_TIMEOUT_MSEC` as the first defence. A supervisor
heartbeat is the second defence. The exact OpenCV behaviour had to be observed, not assumed.

## Observations (Linux, OpenCV 5.1.0 FFmpeg backend, MediaMTX v1.23.0, 2026-12-29)

| Scenario | How it was produced | Result |
| --- | --- | --- |
| Publisher stops | ffmpeg killed | `read()` returned False after 0.03 s; reopen failed at once (404) |
| Server closes | MediaMTX terminated | `read()` returned False after 0.02 s; reopen failed at once |
| Server stalls | MediaMTX sent `SIGSTOP` | With a 2 s read timeout, the first failing `read()` came after 4.0 s and the next after 2.0 s; reopen gave up after 3.0 s (open timeout 3 s) |
| Read back the timeout | `get(CAP_PROP_READ_TIMEOUT_MSEC)` | Returns -1; the value cannot be read back |
| Transport | `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp` | MediaMTX logs show readers "with TCP" |
| Recovery | MediaMTX stopped for about 2 s, then restarted (test `test_real_mediamtx_restart_recovers_within_10_seconds`) | Frames flowed again 2.5 s after the server came back (REQ-REL-001 target: 10 s) |

So the read timeout works on Linux, but a stalled read can take **up to about twice** the
configured value before it fails.

## Decision

- **Adapters.** `FileSource`, `RtspSource` and `WebcamSource` are thin wrappers over
  `cv2.VideoCapture` with an injectable capture factory, so tests replace OpenCV with a fake.
  - RTSP uses the FFmpeg backend with open and read timeouts.
  - RTSP forces TCP through `OPENCV_FFMPEG_CAPTURE_OPTIONS`, but only if the user has not set
    that variable.
  - Passwords in RTSP URLs are redacted in names and events.
- **Reconnect.** The capture worker owns reconnects.
  - Triggers: `SourceLostError`, an open failure, or no frame for `read_timeout_s`.
  - Then: close the source and retry with exponential backoff (0.5 s → 8 s, ±20 %).
  - Events: `SOURCE_LOST` once per outage; `SOURCE_RECOVERED` with the downtime and the number
    of attempts.
  - Heartbeats continue during backoff waits.
- **Stuck calls.** The supervisor (2 Hz) treats a capture heartbeat older than
  `stuck_read_factor × max(read_timeout_s, open_timeout_s)` as a stuck call.
  - The old worker is abandoned. It runs on a daemon thread and forwards nothing if it ever wakes
    up.
  - A new worker gets a **fresh source object** from the source factory.
  - Frame ids continue through an id offset, so traces stay unique and ordered.
  - More than 8 abandoned threads fail the run instead of leaking threads without limit.
- **`stuck_read_factor` default is 3, not the plan's 2.** A stalled RTSP read already takes up
  to about twice the read timeout to fail (table above), so a factor of 2 would flag healthy
  timeouts as stuck.
- **Health edges.**
  - STARTING → RECONNECTING is added to the plan's state machine, for a live source that cannot
    be reached at start-up.
  - `DEGRADED(cpu_fallback)` is used only when the CUDA provider exists in the installed ONNX
    Runtime but the session still ended up on the CPU. With a CPU-only install, `auto` runs on
    the CPU by design: it still emits `BACKEND_FALLBACK` (REQ-REL-003) but stays RUNNING.
- **Composition root.** Building runtime objects from the configuration lives in
  `edgevision/bootstrap.py`, an outer-ring module. The plan's `Runtime.from_config` cannot sit in
  `pipeline/` without the pipeline importing adapters, which the dependency rule forbids.
  `pipeline/runtime.py` receives ready factories instead.

## Alternatives considered

| Option | Why not |
| --- | --- |
| Kill a stuck thread | CPython cannot kill a thread; a separate capture process would need a frame copy per frame (ADR-0002) |
| Rely on the OpenCV read timeout only | Does not cover drivers or backends that ignore it; Windows behaviour unknown |
| Reuse the same source object after a stuck call | The old thread may still be inside `read()` on it; concurrent use is unsafe |
| PyAV / GStreamer for RTSP | Another heavy dependency; the OpenCV wheel already includes FFmpeg |

## Open item

- **Windows.** The read-timeout behaviour on Windows (MSMF or FFmpeg) is not measured yet. Run
  `scripts/probe_rtsp_timeout.py` on the owner's laptop and record the JSON line here.

## Verification

- `tests/fault/test_source_lost.py` (scripted loss, unreachable start, reconnect limit, real MediaMTX restart)
- `tests/fault/test_blocking_source.py` (a read that never returns)
- `tests/fault/test_worker_crash.py` (frame errors, detector rebuild, worker crashes)
- `tests/unit/test_opencv_sources.py`
- CI jobs `rtsp` and `compose`
