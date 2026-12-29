# Requirement catalogue

Every test that verifies a requirement carries `@pytest.mark.req("<ID>")`. A generated
traceability matrix (`docs/traceability.md`, Sprint 8) maps each requirement to its tests and
evidence. Thresholds marked **[target]** are acceptance criteria chosen by the project, not
claims from external sources.

| ID | Requirement | Verification | Sprint |
| --- | --- | --- | --- |
| REQ-FUN-001 | Frames are read from a video file, an RTSP stream and a local webcam | Integration test + manual check | 3 |
| REQ-FUN-002 | YOLO26n ONNX detections match the Ultralytics reference | Golden test | 2 |
| REQ-FUN-003 | Track identity survives short occlusions (≤ 10 frames) **[target]** | Synthetic trajectory test | 6 |
| REQ-FUN-004 | Each zone entry and exit produces exactly one event per track | Synthetic trajectory test | 6 |
| REQ-PERF-001 | In live mode p99 frame age ≤ 2 × inference period **[target]** | Slow fake detector test | 3 |
| REQ-PERF-002 | On the target profile p95 detection end-to-end latency ≤ budget (value fixed in Sprint 5 with the owner) | Benchmark + `configs/budgets.yaml` | 5 |
| REQ-PERF-003 | Per-channel INT8 loses ≤ 1.5 mAP50-95 points vs FP32 **[target]** | COCO evaluation | 5 |
| REQ-REL-001 | When an RTSP source comes back, the pipeline recovers within 10 s **[target]** | Fault test + MediaMTX | 3 |
| REQ-REL-002 | Over a 30 min run the RSS slope stays below 1 MB/min **[target]** | Soak run | 9 |
| REQ-REL-003 | Without a GPU, auto mode falls back to CPU and emits an event; strict mode refuses to start | Fault test | 2 |
| REQ-REL-004 | A slow client does not measurably increase inference p95 | API test + measurement | 7 |
| REQ-SEC-001 | No network access is needed at runtime | `docker run --network none` | 0, 7 |
| REQ-SEC-002 | Model files are verified by SHA-256 | Unit test | 2 |
| REQ-SEC-003 | Every release produces an SBOM and a license report | CI artifact | 8 |
| REQ-OBS-001 | Seven stage timestamps are recorded for every frame | Integration test | 3 |
| REQ-OBS-002 | The 20 slowest frames are reported with their dominant stage | Injected-stall test | 4 |
| REQ-REP-001 | No benchmark result is written without an environment manifest | Unit test | 5 |
| REQ-DEG-001 | Sustained budget breaches raise the degradation level; it steps down with hysteresis and does not oscillate | Synthetic series tests | 8 |
