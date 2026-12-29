"""Tiny ONNX models built with ``onnx.helper`` so CI can exercise ONNX Runtime without the
real YOLO26 files (which are not committed).

* ``yolo_like_model`` mimics the two YOLO26 heads: input ``images`` (1, 3, H, W) float32 and a
  constant prediction tensor that still depends on the input through ``0 * ReduceMean(images)``.
* ``matmul_chain_model`` is a compute-heavy model for the GIL experiment.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnx
from onnx import TensorProto, helper, numpy_helper

OPSET = 17
IR_VERSION = 9


def _save(graph: onnx.GraphProto, path: Path, metadata: dict[str, str] | None = None) -> Path:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = IR_VERSION
    for key, value in (metadata or {}).items():
        model.metadata_props.add(key=key, value=value)
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def yolo_like_model(
    path: Path,
    prediction: npt.NDArray[np.float32],
    *,
    input_size: tuple[int, int] = (64, 64),
    end2end: bool | None = None,
    names: dict[int, str] | None = None,
) -> Path:
    """Write a model whose single output ``output0`` always equals ``prediction`` (rank 3)."""
    if prediction.ndim != 3:
        raise ValueError("prediction must have rank 3")
    width, height = input_size
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["mean"], keepdims=1),
        helper.make_node("Reshape", ["mean", "shape111"], ["mean111"]),
        helper.make_node("Mul", ["mean111", "zero"], ["zeroed"]),
        helper.make_node("Add", ["zeroed", "pred"], ["output0"]),
    ]
    initializers = [
        numpy_helper.from_array(np.array([1, 1, 1], dtype=np.int64), "shape111"),
        numpy_helper.from_array(np.zeros((1, 1, 1), dtype=np.float32), "zero"),
        numpy_helper.from_array(prediction.astype(np.float32), "pred"),
    ]
    graph = helper.make_graph(
        nodes,
        "yolo_like",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, height, width])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(prediction.shape))],
        initializers,
    )
    metadata: dict[str, str] = {}
    if end2end is not None:
        metadata["end2end"] = str(end2end)
    if names is not None:
        metadata["names"] = repr(names)
    return _save(graph, path, metadata)


def matmul_chain_model(path: Path, size: int = 256, depth: int = 8) -> Path:
    """``depth`` chained ``MatMul`` + ``Relu`` on a (size, size) input: pure compute, no I/O."""
    rng = np.random.default_rng(0)
    nodes = []
    initializers = []
    current = "x"
    for i in range(depth):
        weight = (rng.standard_normal((size, size)) / np.sqrt(size)).astype(np.float32)
        initializers.append(numpy_helper.from_array(weight, f"w{i}"))
        nodes.append(helper.make_node("MatMul", [current, f"w{i}"], [f"m{i}"]))
        nodes.append(helper.make_node("Relu", [f"m{i}"], [f"r{i}"]))
        current = f"r{i}"
    nodes.append(helper.make_node("Identity", [current], ["y"]))
    graph = helper.make_graph(
        nodes,
        "matmul_chain",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [size, size])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [size, size])],
        initializers,
    )
    return _save(graph, path)


def write_manifest(model_path: Path, *, head: str, class_names: list[str]) -> Path:
    """Write ``manifest.json`` next to ``model_path`` in the format of scripts/export_onnx.py."""
    data = model_path.read_bytes()
    model = onnx.load(str(model_path))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    entry = {
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "head": head,
        "imgsz": [dims[2].dim_value, dims[3].dim_value],
        "class_names": class_names,
        "license": "test fixture",
    }
    manifest = model_path.parent / "manifest.json"
    manifest.write_text(
        json.dumps({"schema_version": 1, "models": {model_path.name: entry}}), encoding="utf-8"
    )
    return manifest
