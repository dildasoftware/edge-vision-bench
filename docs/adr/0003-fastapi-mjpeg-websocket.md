# ADR-0003: FastAPI with MJPEG video and WebSocket metrics for the dashboard

- **Status:** Proposed — awaiting owner approval (plan, open question 6)
- **Date:** 2026-12-29
- **Owner:** Dilara Bilişik

## Context

The dashboard must show live annotated video and latency metrics, work offline (no CDN), add as
little load as possible to the pipeline and be reachable from a browser on the host when the
pipeline runs in Docker.

## Decision (proposed)

- FastAPI + Uvicorn.
- Video: `GET /stream.mjpg` as `multipart/x-mixed-replace`; each client receives only the latest
  frame. JPEG encoding happens only while at least one client is connected.
- Metrics: `WS /ws/metrics`, a JSON snapshot at 2 Hz.
- Static HTML/JS/CSS with a vendored chart library (uPlot, MIT), no CDN.
- Starlette runs synchronous streaming iterators in a thread pool (verified in the Starlette
  1.11.2 source), so the number of concurrent MJPEG clients is capped (`max_stream_clients`).

## Alternatives considered

| Option | Why not |
| --- | --- |
| Streamlit | Re-runs the script on interaction; unsuitable for continuous video; pollutes measurements |
| WebRTC (aiortc) | Lowest display latency but complex setup and debugging |
| OpenCV `imshow` | No display inside Docker; not viewable remotely (kept as local debug mode) |
| React / Next.js | Node build chain; scope risk for the timeline |

## Verification

- Sprint 7: API tests (`tests/api/`), slow-client test (REQ-REL-004), `--network none` check.
