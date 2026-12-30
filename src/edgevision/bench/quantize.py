"""Post-training INT8 quantization with ONNX Runtime (plan S5, hypotheses H1 and H2).

* **Static, QDQ format, U8S8** (uint8 activations, int8 weights) by default. ONNX Runtime's
  documentation names S8S8 + QDQ as its default, but with ORT 1.32's CPU provider an S8S8 model
  of YOLO26n was **not fused** into integer kernels (633 DequantizeLinear + 90 float Conv left
  after optimization) and ran 2.5-3.1x *slower* than FP32. The same model in U8S8 fused
  completely (102 QLinearConv, QLinearSigmoid, QLinearMul) and ran 1.3-1.5x faster than FP32
  (ADR-0009, measured on the build VM). The ORT documentation warns that U8S8 can saturate on
  x86 CPUs *without* VNNI. The build VM has AVX-512 VNNI; for the target i5-14500HX, Intel's
  specification page lists extensions only up to AVX2, so whether it reports AVX-VNNI is
  [to be verified] on the laptop from the CPU flags the environment manifest records. S8S8 stays
  available as an ablation.
* Per-tensor or per-channel weights; MinMax, Percentile or Entropy calibration.
* **Dynamic** quantization is the negative control: it quantizes weights only and computes
  activation scales at run time, so for a conv-heavy detector it is expected to help little.
* **Pre-processing** (`quant_pre_process`: shape inference and graph optimization) runs first, as
  the ORT documentation recommends, instead of optimizing during quantization. Its symbolic shape
  pass is skipped: the model has static shapes, and that pass needs sympy, which we do not ship.
* **Detection-head decoding stays in FP32.** The last module of the graph (Ultralytics' Detect
  layer, ``/model.23/``) ends in plain arithmetic that turns conv outputs into pixel boxes and
  sigmoid scores, then concatenates them into one tensor. An 8-bit tensor that holds both box
  coordinates (0-640) and scores (0-1) cannot represent the scores, so the direct (non-conv) ops
  of that module are excluded. The convolutions inside the head are still quantized. The
  ``exclude_head=False`` ablation measures the cost of not doing this.
"""

from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx

from edgevision.vision.letterbox import letterbox, to_input_tensor

CALIB_METHODS = ("minmax", "percentile", "entropy")
ACTIVATIONS = ("u8", "s8")


class LetterboxCalibrationReader:
    """ONNX Runtime `CalibrationDataReader`: our exact preprocessing over a list of images.

    `__len__` and `set_range` let ONNX Runtime calibrate in chunks (``CalibStridedMinMax``),
    which bounds memory: the histogram calibrators (Percentile, Entropy) otherwise keep every
    intermediate tensor of every image, which ran out of 15 GB with 100 images at 640 px.
    """

    def __init__(
        self, images: Sequence[Path], input_name: str, input_size: tuple[int, int]
    ) -> None:
        if not images:
            raise ValueError("calibration needs at least one image")
        self._images = list(images)
        self._input_name = input_name
        self._input_size = input_size
        self._iter: Iterator[Path] = iter(self._images)

    def __len__(self) -> int:
        return len(self._images)

    def set_range(self, start_index: int, end_index: int) -> None:
        self._iter = iter(self._images[start_index:end_index])

    def get_next(self) -> dict[str, np.ndarray] | None:
        for path in self._iter:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cannot read calibration image {path}")
            padded, _ = letterbox(np.asarray(image, np.uint8), self._input_size)
            return {self._input_name: to_input_tensor(padded)}
        return None

    def rewind(self) -> None:
        self._iter = iter(self._images)


def _input(model: onnx.ModelProto) -> tuple[str, tuple[int, int]]:
    tensor = model.graph.input[0]
    dims = [d.dim_value for d in tensor.type.tensor_type.shape.dim]
    if len(dims) != 4 or 0 in dims:
        raise ValueError(f"expected a static NCHW input, got {dims}")
    return tensor.name, (dims[3], dims[2])


def chunk_size(n_images: int, largest: int = 10) -> int:
    """Largest divisor of `n_images` not above `largest` (ORT requires an exact division)."""
    return max(d for d in range(1, min(largest, n_images) + 1) if n_images % d == 0)


def head_decode_nodes(model: onnx.ModelProto) -> list[str]:
    """Direct (non-submodule) nodes of the module that produces the first graph output."""
    output = model.graph.output[0].name
    producer = next((n for n in model.graph.node if output in n.output), None)
    if producer is None or not producer.name.startswith("/"):
        return []
    prefix = producer.name.rsplit("/", 1)[0] + "/"
    pattern = re.compile(re.escape(prefix) + r"[A-Za-z]+(_\d+)?")
    return [n.name for n in model.graph.node if pattern.fullmatch(n.name)]


def quantize_static_model(
    fp32_path: Path,
    out_path: Path,
    calibration_images: Sequence[Path],
    *,
    per_channel: bool = True,
    method: str = "minmax",
    exclude_head: bool = True,
    preprocess: bool = True,
    activations: str = "u8",
    keep_float: Sequence[str] = (),
) -> dict[str, Any]:
    """Static QDQ quantization. `keep_float` holds regular expressions; nodes whose names match
    one of them stay in FP32 (mixed precision), on top of the head decode ops."""
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    if method not in CALIB_METHODS:
        raise ValueError(f"method must be one of {CALIB_METHODS}")
    if activations not in ACTIVATIONS:
        raise ValueError(f"activations must be one of {ACTIVATIONS}")
    activation_type = QuantType.QUInt8 if activations == "u8" else QuantType.QInt8
    calibrate = {
        "minmax": CalibrationMethod.MinMax,
        "percentile": CalibrationMethod.Percentile,
        "entropy": CalibrationMethod.Entropy,
    }[method]
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(fp32_path)
        if preprocess:
            prepared = Path(tmp) / "prepared.onnx"
            # Static input shapes: ONNX shape inference is enough, so the symbolic pass (which
            # would add a sympy dependency) is skipped.
            quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
            source = prepared
        model = onnx.load(str(source))
        input_name, input_size = _input(model)
        excluded = head_decode_nodes(model) if exclude_head else []
        patterns = [re.compile(p) for p in keep_float]
        kept = sorted(
            n.name for n in model.graph.node
            if n.name not in excluded and any(p.search(n.name) for p in patterns)
        )  # fmt: skip
        if patterns and not kept:
            raise ValueError(f"keep_float matched no node: {list(keep_float)}")
        excluded = [*excluded, *kept]
        reader = LetterboxCalibrationReader(calibration_images, input_name, input_size)
        stride = chunk_size(len(calibration_images))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        quantize_static(
            str(source),
            str(out_path),
            reader,
            quant_format=QuantFormat.QDQ,
            per_channel=per_channel,
            activation_type=activation_type,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=excluded,
            calibrate_method=calibrate,
            extra_options={"CalibStridedMinMax": stride},
        )
    return {
        "precision": "int8",
        "quantization": {
            "mode": "static",
            "format": "QDQ",
            "activations": "uint8" if activations == "u8" else "int8",
            "weights": "int8",
            "per_channel": per_channel,
            "calibration": method,
            "calibration_images": len(calibration_images),
            "excluded_head_nodes": len(excluded) - len(kept),
            "keep_float": list(keep_float),
            "kept_float_nodes": len(kept),
            "calibration_chunk": stride,
            "preprocessed": preprocess,
            "seconds": round(time.perf_counter() - start, 1),
            "source_model": Path(fp32_path).name,
        },
    }


def quantize_dynamic_model(
    fp32_path: Path, out_path: Path, *, per_channel: bool = False
) -> dict[str, Any]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    start = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        str(fp32_path), str(out_path), per_channel=per_channel, weight_type=QuantType.QInt8
    )
    return {
        "precision": "int8-dynamic",
        "quantization": {
            "mode": "dynamic",
            "weights": "int8",
            "per_channel": per_channel,
            "seconds": round(time.perf_counter() - start, 1),
            "source_model": Path(fp32_path).name,
        },
    }


#: Mixed-precision recipes: regular expressions of the nodes that stay in FP32 (ADR-0010).
RECIPES: dict[str, tuple[str, ...]] = {
    # The first convolution (raw pixels in) and the whole detection head (box and class
    # branches). Chosen by scripts/int8_mixed_precision.py on a COCO val2017 subset.
    "stemhead": (r"^/model\.0/", r"^/model\.23/"),
}


def variant_name(
    stem: str,
    *,
    per_channel: bool,
    method: str,
    n_images: int,
    exclude_head: bool,
    activations: str = "u8",
    recipe: str | None = None,
) -> str:
    parts = [stem, "int8", f"{activations}s8", "pc" if per_channel else "pt", method, str(n_images)]
    if not exclude_head:
        parts.append("fullhead")
    if recipe:
        parts.append(f"mp-{recipe}")
    return "_".join(parts) + ".onnx"
