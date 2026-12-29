# ADR-0005: Own ByteTrack implementation; Roboflow trackers only as a test reference

- **Status:** Accepted (owner decision, 2026-12-29)
- **Date:** 2026-12-29
- **Owner:** Dilara Bilişik

## Context

The pipeline needs multi-object tracking for identity continuity and zone events. Phase 1
proposed using the Roboflow `trackers` library (Apache-2.0). Checking its PyPI metadata
(version 2.7.1) showed that it requires `opencv-python`, `supervision`, `scipy`, `rich`,
`requests`, `jsonargparse` and more, and `supervision` adds PyAV, matplotlib and Pillow. The
runtime uses `opencv-python-headless`; OpenCV's own documentation says different OpenCV
packages must not be installed in the same environment.

## Decision

- Implement ByteTrack in the runtime from the paper: Zhang et al., "ByteTrack: Multi-Object
  Tracking by Associating Every Detection Box", ECCV 2022 (arXiv:2110.06864). Dependencies:
  NumPy and SciPy (`scipy.optimize.linear_sum_assignment`).
- The tracker exposes `predict_only(frame_id)` so degradation level L3 can skip inference on
  alternate frames.
- Roboflow `trackers` may be installed in the separate tools environment and used to compare
  identity switches on a recorded detection sequence.
- A simple IoU tracker is kept as a baseline.

## Consequences

- Smaller, conflict-free runtime image; full control of the algorithm.
- About 300 lines of extra code that must be tested carefully (Sprint 6).

## Verification

- Sprint 6: synthetic trajectory tests (REQ-FUN-003), tracker contract tests, optional
  comparison against Roboflow trackers.
