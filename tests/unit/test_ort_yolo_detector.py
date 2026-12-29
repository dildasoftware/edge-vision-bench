"""OrtYoloDetector and the model registry on tiny synthetic ONNX models (runs in CI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tiny_onnx import write_manifest, yolo_like_model

from edgevision.adapters.detectors.model_registry import load_manifest, sha256_file, verify_model
from edgevision.adapters.detectors.ort_session import SessionConfig
from edgevision.adapters.detectors.ort_yolo_detector import OrtYoloDetector
from edgevision.domain.errors import ModelIntegrityError
from edgevision.vision.yolo_decode import HeadKind

NAMES = {0: "person", 1: "car"}


def raw_prediction() -> np.ndarray:
    """Raw head (1, 6, 3) for a 64x64 input: two overlapping class-0 boxes and one class-1 box."""
    pred = np.zeros((1, 6, 3), dtype=np.float32)
    pred[0, :, 0] = (32, 32, 20, 20, 0.9, 0.0)
    pred[0, :, 1] = (33, 32, 20, 20, 0.8, 0.0)
    pred[0, :, 2] = (10, 10, 8, 8, 0.1, 0.7)
    return pred


def end2end_prediction() -> np.ndarray:
    pred = np.zeros((1, 4, 6), dtype=np.float32)
    pred[0, 0] = (22, 22, 42, 42, 0.9, 0)
    pred[0, 1] = (6, 6, 14, 14, 0.7, 1)
    pred[0, 2] = (0, 0, 64, 64, 0.1, 0)
    return pred


@pytest.fixture
def raw_model(tmp_path: Path) -> Path:
    path = yolo_like_model(tmp_path / "tiny_raw.onnx", raw_prediction(), end2end=False, names=NAMES)
    write_manifest(path, head="raw", class_names=["person", "car"])
    return path


@pytest.fixture
def e2e_model(tmp_path: Path) -> Path:
    path = yolo_like_model(tmp_path / "tiny_e2e.onnx", end2end_prediction(), names=NAMES)
    write_manifest(path, head="end2end", class_names=["person", "car"])
    return path


def test_raw_head_end_to_end_on_a_square_image(raw_model: Path) -> None:
    detector = OrtYoloDetector(raw_model)
    assert detector.head is HeadKind.RAW
    assert detector.input_size == (64, 64)
    assert detector.active_provider == "CPUExecutionProvider"
    assert detector.class_names == ("person", "car")
    image = np.zeros((128, 128, 3), dtype=np.uint8)  # scale 0.5, no padding
    tensor, meta = detector.preprocess(image)
    detections = detector.postprocess(detector.infer(tensor), meta)
    assert detections.class_ids.tolist() == [0, 1]  # NMS removed the second class-0 box
    np.testing.assert_allclose(detections.boxes, [[44, 44, 84, 84], [12, 12, 28, 28]])
    np.testing.assert_allclose(detections.scores, [0.9, 0.7])


def test_end2end_head_maps_boxes_through_the_padding(e2e_model: Path) -> None:
    detector = OrtYoloDetector(e2e_model)
    assert detector.head is HeadKind.END2END
    image = np.zeros((64, 128, 3), dtype=np.uint8)  # scale 0.5 -> 64x32, 16 px pad top/bottom
    tensor, meta = detector.preprocess(image)
    assert (meta.pad_x, meta.pad_y) == (0.0, 16.0)
    detections = detector.postprocess(detector.infer(tensor), meta)
    np.testing.assert_allclose(detections.boxes, [[44, 12, 84, 52], [12, 0, 28, 0]])
    assert detections.class_ids.tolist() == [0, 1]


def test_unverified_model_falls_back_to_onnx_metadata(tmp_path: Path) -> None:
    path = yolo_like_model(tmp_path / "m.onnx", end2end_prediction(), end2end=True, names=NAMES)
    detector = OrtYoloDetector(path, verify=False, name="custom")
    assert detector.name == "custom"
    assert detector.head is HeadKind.END2END
    assert detector.class_names == ("person", "car")
    assert detector.precision == "fp32"


def test_unverified_model_without_metadata_uses_the_output_shape(tmp_path: Path) -> None:
    path = yolo_like_model(tmp_path / "m.onnx", raw_prediction())
    detector = OrtYoloDetector(path, verify=False)
    assert detector.head is HeadKind.RAW
    assert detector.class_names == ()


def test_warmup_runs_inference_and_rejects_negative_counts(raw_model: Path) -> None:
    detector = OrtYoloDetector(raw_model, session_config=SessionConfig(intra_op_threads=1))
    detector.warmup(3)
    with pytest.raises(ValueError, match="non-negative"):
        detector.warmup(-1)


def test_dynamic_or_non_float_inputs_are_rejected(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    path = yolo_like_model(tmp_path / "m.onnx", raw_prediction())
    model = onnx.load(str(path))
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_param = "height"
    onnx.save(model, str(path))
    with pytest.raises(ValueError, match="static"):
        OrtYoloDetector(path, verify=False)

    graph = helper.make_graph(
        [helper.make_node("Cast", ["images"], ["output0"], to=TensorProto.FLOAT)],
        "fp16",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT16, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 3, 8, 8])],
    )
    fp16 = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    fp16.ir_version = 9
    onnx.save(fp16, str(tmp_path / "fp16.onnx"))
    with pytest.raises(ValueError, match="float32"):
        OrtYoloDetector(tmp_path / "fp16.onnx", verify=False)


# -- model integrity (REQ-SEC-002) -------------------------------------------------------------


@pytest.mark.req("REQ-SEC-002")
def test_verify_model_accepts_the_file_listed_in_the_manifest(raw_model: Path) -> None:
    entry = verify_model(raw_model)
    assert entry.sha256 == sha256_file(raw_model)
    assert entry.head == "raw"
    assert entry.imgsz == (64, 64)


@pytest.mark.req("REQ-SEC-002")
def test_a_modified_model_file_raises_model_integrity_error(raw_model: Path) -> None:
    data = bytearray(raw_model.read_bytes())
    data[-1] ^= 0xFF  # same size, different content
    raw_model.write_bytes(bytes(data))
    with pytest.raises(ModelIntegrityError, match="SHA-256"):
        OrtYoloDetector(raw_model)


@pytest.mark.req("REQ-SEC-002")
def test_a_truncated_model_file_raises_model_integrity_error(raw_model: Path) -> None:
    raw_model.write_bytes(raw_model.read_bytes()[:-10])
    with pytest.raises(ModelIntegrityError, match="size"):
        verify_model(raw_model)


@pytest.mark.req("REQ-SEC-002")
def test_unlisted_missing_or_unreadable_models_are_refused(raw_model: Path, tmp_path: Path) -> None:
    other = tmp_path / "other.onnx"
    other.write_bytes(raw_model.read_bytes())
    with pytest.raises(ModelIntegrityError, match="not listed"):
        verify_model(other)
    raw_model.unlink()
    with pytest.raises(ModelIntegrityError, match="not found"):
        verify_model(raw_model)
    with pytest.raises(ModelIntegrityError, match="manifest not found"):
        verify_model(raw_model, tmp_path / "nope.json")


def test_malformed_manifests_are_refused(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelIntegrityError, match="JSON"):
        load_manifest(manifest)
    manifest.write_text('{"schema_version": 1}', encoding="utf-8")
    with pytest.raises(ModelIntegrityError, match="'models'"):
        load_manifest(manifest)
    manifest.write_text('{"models": {"m.onnx": {"sha256": "x"}}}', encoding="utf-8")
    with pytest.raises(ModelIntegrityError, match="malformed"):
        load_manifest(manifest)


def test_a_corrupt_unverified_model_is_reported_as_an_integrity_error(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.onnx"
    path.write_bytes(b"not an onnx model")
    with pytest.raises(ModelIntegrityError, match="cannot load"):
        OrtYoloDetector(path, verify=False)


def test_class_names_from_metadata_tolerate_bad_values() -> None:
    from edgevision.adapters.detectors.ort_yolo_detector import _names_from_metadata

    assert _names_from_metadata("{1: 'b', 0: 'a'}") == ("a", "b")
    assert _names_from_metadata(None) == ()
    assert _names_from_metadata("not python") == ()
    assert _names_from_metadata("['a', 'b']") == ()


def test_decode_params_are_exposed(raw_model: Path) -> None:
    from edgevision.vision.yolo_decode import DecodeParams

    params = DecodeParams(conf_threshold=0.5)
    assert OrtYoloDetector(raw_model, params=params).params is params
