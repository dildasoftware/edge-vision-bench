# ADR-0001: ONNX Runtime as the inference engine

- **Status:** Accepted
- **Date:** 2026-12-29
- **Owner:** Dilara Bilişik

## Context

The pipeline must run offline on constrained hardware, on CPU by default and on an NVIDIA GPU
when one is present, from Windows (native or Docker Desktop with WSL2). It must also support
INT8 post-training quantization so that FP32 and INT8 can be compared under one protocol.

## Decision

- **ONNX Runtime 1.32** is the only inference engine in the runtime environment.
- CPU: `CPUExecutionProvider` (package `onnxruntime`).
- GPU: `CUDAExecutionProvider` (package `onnxruntime-gpu[cuda,cudnn]`). The two packages are
  mutually exclusive extras (`cpu`, `gpu`) in `pyproject.toml`.
- INT8: static quantization in QDQ format via `onnxruntime.quantization.quantize_static`
  (ONNX Runtime documentation recommends static quantization for CNNs).
- PyTorch / Ultralytics are used only once, in the separate tools environment, to export ONNX.

## Alternatives considered

| Option | Why not (now) |
| --- | --- |
| PyTorch at runtime | Adds gigabytes to the image; not representative of an edge deployment |
| OpenVINO | Strong on Intel hardware; kept as an optional second backend (bonus) |
| TensorRT | Fastest on NVIDIA, but engines are GPU- and version-specific; future work |

## Consequences

- One API for CPU and GPU; the detector adapter only changes its provider list.
- ONNX Runtime may fall back to CPU when CUDA libraries are missing, so the active provider is
  always read back with `session.get_providers()` after the session is created (REQ-REL-003).
- INT8 speed-up depends on CPU int8 instructions (e.g. VNNI); it is measured, not assumed.

## Verification

- Sprint 2: provider check and fallback tests (`tests/fault/test_provider_fallback.py`).
- Sprint 5: FP32 vs INT8 benchmark report.
