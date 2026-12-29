# ADR-0004: Ultralytics YOLO26n as the detector; repository licensed AGPL-3.0

- **Status:** Accepted (owner decision, 2026-12-29); output shapes recorded in Sprint 2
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

## Export results (Sprint 2, 2026-12-29)

Read back from the exported files with ONNX Runtime 1.32.0 (`session.get_inputs()` /
`get_outputs()`), recorded in `models/manifest.json`:

| File | Head | Input | Output `output0` | Meaning of the last axis |
| --- | --- | --- | --- | --- |
| `yolo26n_raw_640.onnx` | `nms=None` | `images` (1, 3, 640, 640) float32 | (1, 84, 8400) float32 | 4 box values `cx, cy, w, h` + 80 class scores, per anchor |
| `yolo26n_end2end_640.onnx` | `nms=False` | `images` (1, 3, 640, 640) float32 | (1, 1000, 6) float32 | `x1, y1, x2, y2, score, class`, sorted by score |

- Export: Ultralytics 8.4.265, torch 2.16.0 (CPU), onnx 1.24.0, opset 18, static shape, batch 1.
  `max_det` of the NMS-free head is 1000 (Ultralytics export default).
- Weights: `yolo26n.pt` from the `ultralytics/assets` GitHub release `v8.4.0`; its SHA-256 is in
  the manifest.
- Reproducibility: two exports of the same weights differed only in the `date` metadata field
  (graph and weights byte-identical). The export script removes that field, after which repeated
  exports are byte-identical and the manifest hashes are reproducible on the same toolchain.
- Ultralytics also writes `end2end`, `names`, `imgsz`, `stride` into the ONNX metadata; the
  runtime uses the manifest first and this metadata only as a fallback.

The [Doğrulanmalı] item about the output shapes is closed.

## Verification

- Golden test (REQ-FUN-002): our letterbox, ONNX Runtime call, decoding, NMS and box mapping vs
  `YOLO(<onnx>).predict` with the Ultralytics predict defaults (conf 0.25, IoU 0.5, max_det
  1000, read from the 8.4.265 source). On 20 inputs (Ultralytics' bundled `bus.jpg` and
  deterministic variants: resizes, crops, flips, rotations, grayscale, brightness; COCO was not
  reachable from the build workspace) both heads matched exactly: 90 and 86 boxes, IoU 1.0,
  score difference 0.
- SHA-256 check (REQ-SEC-002): `edgevision verify-model`, unit tests with tampered files.
