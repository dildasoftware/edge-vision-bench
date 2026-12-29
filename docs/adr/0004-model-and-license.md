# ADR-0004: Ultralytics YOLO26n as the detector; repository licensed AGPL-3.0

- **Status:** Accepted (owner decision, 2026-12-29)
- **Date:** 2026-12-29
- **Owner:** Dilara Bilişik

## Context

The detector should be light enough for CPU-only edge inference, export cleanly to ONNX and
quantize to INT8. Licensing matters for the defence-industry audience: Ultralytics YOLO code and
models are AGPL-3.0, or require an Ultralytics Enterprise License for closed-source use; the
AGPL-3.0 coverage includes models trained with Ultralytics code.

## Decision

- Detector: **YOLO26n**, input 640 px, exported to ONNX twice: with the NMS head
  (`nms=None`, raw predictions for external NMS) and with the NMS-free head (`nms=False`).
  Having both heads in one model family enables the NMS tail-latency experiment (hypothesis H3).
- This repository is licensed **AGPL-3.0-only**.
- Model weights are never committed. `scripts/export_onnx.py` (tools environment, pinned
  `ultralytics==8.4.265`) produces them and records SHA-256 hashes in `models/manifest.json`.
- The README contains a license table for every model and dataset used.

## Alternatives considered

| Option | License | Why not (now) |
| --- | --- | --- |
| RF-DETR Nano | Apache-2.0 | Published latencies are GPU/TensorRT; CPU and INT8 behaviour unknown; possible second adapter later |
| D-FINE-N / DEIM-N | Apache-2.0 | Fewer ready ONNX/edge examples |
| YOLO27 | Not announced | Weights not released as of 2026-12-29 |

## Open items

- Exact ONNX output shapes for both heads are read with `session.get_outputs()` after export
  (Sprint 2) and recorded here. The Ultralytics export docs state that the NMS-free output has
  the shape `(batch, max_det, 6)`; the raw-head shape is not assumed.

## Verification

- Sprint 2: golden tests against Ultralytics outputs (REQ-FUN-002), SHA-256 check (REQ-SEC-002).
