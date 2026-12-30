"""INT8 quantization helpers and a static U8S8 run on a tiny model shaped like YOLO's head."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from edgevision.bench.quantize import (
    LetterboxCalibrationReader,
    chunk_size,
    head_decode_nodes,
    quantize_static_model,
    variant_name,
)


def tiny_detector(path: Path) -> Path:
    """Backbone conv -> head conv -> decode arithmetic -> Concat, with Ultralytics-style names."""
    rng = np.random.default_rng(0)
    w0 = (rng.standard_normal((4, 3, 3, 3)) * 0.3).astype(np.float32)
    w1 = (rng.standard_normal((4, 4, 1, 1)) * 0.3).astype(np.float32)
    nodes = [
        helper.make_node("Conv", ["images", "w0"], ["c0"], name="/model.0/conv/Conv", pads=[1] * 4),
        helper.make_node("Relu", ["c0"], ["r0"], name="/model.0/act/Relu"),
        helper.make_node("Conv", ["r0", "w1"], ["c1"], name="/model.23/cv2.0/Conv"),
        helper.make_node("Sigmoid", ["c1"], ["s1"], name="/model.23/Sigmoid"),
        helper.make_node("Mul", ["r0", "k640"], ["m1"], name="/model.23/Mul_1"),
        helper.make_node("Concat", ["m1", "s1"], ["output0"], name="/model.23/Concat", axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "tiny_detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 8, 32, 32])],
        [
            numpy_helper.from_array(w0, "w0"),
            numpy_helper.from_array(w1, "w1"),
            numpy_helper.from_array(np.array(640.0, np.float32), "k640"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def images(folder: Path, n: int) -> list[Path]:
    folder.mkdir()
    rng = np.random.default_rng(1)
    paths = []
    for i in range(n):
        path = folder / f"{i}.png"
        cv2.imwrite(str(path), rng.integers(0, 256, (40, 50, 3), dtype=np.uint8))
        paths.append(path)
    return paths


@pytest.mark.parametrize(("n", "expected"), [(100, 10), (300, 10), (7, 7), (13, 1), (12, 6)])
def test_chunk_size_divides_the_image_count(n: int, expected: int) -> None:
    assert chunk_size(n) == expected
    assert n % chunk_size(n) == 0


def test_variant_names_encode_the_settings() -> None:
    assert (
        variant_name("m", per_channel=True, method="minmax", n_images=300, exclude_head=True,
                     activations="u8")
        == "m_int8_u8s8_pc_minmax_300.onnx"
    )  # fmt: skip
    assert (
        variant_name("m", per_channel=False, method="percentile", n_images=100,
                     exclude_head=False, activations="s8")
        == "m_int8_s8s8_pt_percentile_100_fullhead.onnx"
    )  # fmt: skip


def test_head_decode_nodes_are_the_direct_ops_of_the_output_module(tmp_path: Path) -> None:
    model = onnx.load(str(tiny_detector(tmp_path / "m.onnx")))
    assert sorted(head_decode_nodes(model)) == [
        "/model.23/Concat",
        "/model.23/Mul_1",
        "/model.23/Sigmoid",
    ]  # the head's own conv (/model.23/cv2.0/Conv) is still quantized


def test_calibration_reader_supports_chunked_calibration(tmp_path: Path) -> None:
    reader = LetterboxCalibrationReader(images(tmp_path / "c", 4), "images", (32, 32))
    assert len(reader) == 4
    first = reader.get_next()
    assert first is not None
    assert first["images"].shape == (1, 3, 32, 32)
    reader.set_range(2, 4)
    assert reader.get_next() is not None
    assert reader.get_next() is not None
    assert reader.get_next() is None
    reader.rewind()
    assert sum(1 for _ in iter(reader.get_next, None)) == 4
    with pytest.raises(ValueError, match="at least one"):
        LetterboxCalibrationReader([], "images", (32, 32))


def test_static_u8s8_quantization_keeps_the_head_decode_in_float(tmp_path: Path) -> None:
    fp32 = tiny_detector(tmp_path / "m.onnx")
    out = tmp_path / "m_int8.onnx"
    calib = images(tmp_path / "calib", 4)
    info = quantize_static_model(fp32, out, calib, per_channel=True, method="minmax")
    assert info["precision"] == "int8"
    quant = info["quantization"]
    assert (quant["activations"], quant["weights"], quant["format"]) == ("uint8", "int8", "QDQ")
    assert quant["excluded_head_nodes"] == 3
    assert quant["calibration_chunk"] == 4

    model = onnx.load(str(out))
    ops = [n.op_type for n in model.graph.node]
    assert "QuantizeLinear" in ops
    assert "DequantizeLinear" in ops
    # The decode ops stay float: no QuantizeLinear consumes the Concat's output.
    producers = {o: n for n in model.graph.node for o in n.output}
    assert producers["output0"].op_type == "Concat"

    reader = LetterboxCalibrationReader(calib[:1], "images", (32, 32))
    feed = reader.get_next()
    assert feed is not None
    ref = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(None, feed)[0]
    # Sigmoid scores (channels 4-7) must survive: an 8-bit tensor shared with 0-640 boxes would not.
    np.testing.assert_allclose(got[:, 4:], ref[:, 4:], atol=0.05)
    # Box channels: mean error only. On a GitHub runner the worst element was off by about 14 %
    # while the build VM (AVX-512 VNNI) stayed within 5 %, consistent with the U8S8 saturation
    # ONNX Runtime documents for x86 CPUs without VNNI (ADR-0009). COCO mAP on the target laptop
    # is the real check.
    error = np.abs(got[:, :4] - ref[:, :4]).mean()
    assert error < 0.05 * np.abs(ref[:, :4]).mean() + 1e-3


def test_keep_float_leaves_matching_nodes_in_fp32(tmp_path: Path) -> None:
    fp32 = tiny_detector(tmp_path / "m.onnx")
    calib = images(tmp_path / "calib", 2)
    out = tmp_path / "mixed.onnx"
    info = quantize_static_model(fp32, out, calib, keep_float=[r"^/model\.0/"])
    quant = info["quantization"]
    assert quant["kept_float_nodes"] == 2  # the stem Conv and Relu
    assert quant["excluded_head_nodes"] == 3
    model = onnx.load(str(out))
    consumers = {i: n for n in model.graph.node for i in n.input}
    # The graph input feeds the float stem conv directly, with no QuantizeLinear in between.
    assert consumers["images"].op_type == "Conv"
    with pytest.raises(ValueError, match="matched no node"):
        quantize_static_model(fp32, tmp_path / "x.onnx", calib, keep_float=[r"^/model\.99/"])


def test_recipe_names_and_patterns() -> None:
    from edgevision.bench.quantize import RECIPES

    assert RECIPES["stemhead"] == (r"^/model\.0/", r"^/model\.23/")
    name = variant_name("m", per_channel=True, method="minmax", n_images=300, exclude_head=True,
                        recipe="stemhead")  # fmt: skip
    assert name == "m_int8_u8s8_pc_minmax_300_mp-stemhead.onnx"
