# ADR-0006: Three Python environments and a universal lock file

- **Status:** Accepted
- **Date:** 2026-12-29
- **Owner:** Dilara Bilişik

## Context

`ultralytics` (export only) and Roboflow `trackers` (reference only) require `opencv-python`;
the runtime uses `opencv-python-headless`. Mixing them breaks `cv2`. The project is developed on
Linux and benchmarked on Windows, so dependency pins must be valid on both.

## Decision

| Environment | Python | Contents | How it is created |
| --- | --- | --- | --- |
| runtime | 3.12 | Runtime dependencies + one ONNX Runtime flavour | `uv sync --frozen --no-dev --extra cpu` (or `--extra gpu`) |
| dev | 3.12 / 3.13 | runtime + test, quality, quantization, benchmark tools | `uv sync --extra cpu` |
| tools | 3.12, separate venv | `ultralytics`, optionally `trackers` | Created in Sprint 2 from its own requirements file |

- `uv.lock` (uv 0.14.0) is the single source of exact versions; it resolves for Windows and
  Linux in one file.
- `tests/unit/test_environment.py` fails if more than one OpenCV distribution is installed.

## Verification

- Sprint 0: lock resolves; wheels for `win_amd64` and `manylinux x86_64` present for the key
  packages; `uv sync` on Linux. `uv sync` on Windows is checked on the owner's laptop.
