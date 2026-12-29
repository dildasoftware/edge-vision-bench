"""YOLO26 head decoding on hand-built outputs (plan S2)."""

from __future__ import annotations

import numpy as np
import pytest

from edgevision.vision.yolo_decode import (
    DecodeParams,
    HeadKind,
    decode,
    decode_end2end,
    decode_raw,
    infer_head,
)

NC = 3


def raw_output(anchors: list[tuple[float, float, float, float, list[float]]]) -> np.ndarray:
    """Build a (1, 4 + NC, A) raw-head output from (cx, cy, w, h, class scores) per anchor."""
    out = np.zeros((1, 4 + NC, len(anchors)), dtype=np.float32)
    for a, (cx, cy, w, h, scores) in enumerate(anchors):
        out[0, :4, a] = (cx, cy, w, h)
        out[0, 4:, a] = scores
    return out


def test_raw_threshold_is_strict_and_class_is_the_argmax() -> None:
    out = raw_output(
        [
            (50, 50, 20, 10, [0.1, 0.8, 0.3]),
            (200, 200, 10, 10, [0.25, 0.0, 0.0]),  # exactly at threshold: rejected
            (300, 300, 10, 10, [0.0, 0.0, 0.26]),
        ]
    )
    got = decode_raw(out, DecodeParams(conf_threshold=0.25))
    np.testing.assert_allclose(got.boxes, [[40, 45, 60, 55], [295, 295, 305, 305]])
    np.testing.assert_allclose(got.scores, [0.8, 0.26])
    assert got.class_ids.tolist() == [1, 2]
    assert got.boxes.dtype == np.float32
    assert got.class_ids.dtype == np.int32


def test_raw_nms_is_class_aware() -> None:
    out = raw_output(
        [
            (50, 50, 20, 20, [0.9, 0, 0]),
            (51, 50, 20, 20, [0.8, 0, 0]),  # same class, IoU ~0.9: suppressed
            (50, 50, 20, 20, [0, 0.7, 0]),  # other class: kept
        ]
    )
    got = decode_raw(out, DecodeParams())
    assert got.class_ids.tolist() == [0, 1]
    agnostic = decode_raw(out, DecodeParams(agnostic=True))
    assert agnostic.class_ids.tolist() == [0]


def test_raw_respects_max_det_and_max_nms() -> None:
    anchors = [(20.0 * i + 10, 10.0, 8.0, 8.0, [0.3 + 0.01 * i, 0.0, 0.0]) for i in range(20)]
    out = raw_output(anchors)
    assert len(decode_raw(out, DecodeParams(max_det=5))) == 5
    top = decode_raw(out, DecodeParams(max_nms=3))
    np.testing.assert_allclose(top.scores, [0.49, 0.48, 0.47])


def test_raw_with_no_candidates_returns_empty_arrays() -> None:
    got = decode_raw(np.zeros((1, 4 + NC, 10), dtype=np.float32), DecodeParams())
    assert len(got) == 0
    assert got.boxes.shape == (0, 4)


def test_end2end_keeps_rows_above_threshold_in_model_order() -> None:
    out = np.zeros((1, 6, 6), dtype=np.float32)
    out[0, 0] = (10, 10, 20, 20, 0.9, 2)
    out[0, 1] = (30, 30, 40, 40, 0.6, 0)
    out[0, 2] = (50, 50, 60, 60, 0.25, 1)  # at threshold: rejected
    out[0, 3] = (70, 70, 80, 80, 0.3, 1)
    got = decode_end2end(out, DecodeParams())
    np.testing.assert_allclose(got.scores, [0.9, 0.6, 0.3])
    assert got.class_ids.tolist() == [2, 0, 1]
    assert len(decode_end2end(out, DecodeParams(max_det=2))) == 2


def test_decode_dispatches_on_head_kind() -> None:
    e2e = np.zeros((1, 2, 6), dtype=np.float32)
    e2e[0, 0] = (1, 1, 2, 2, 0.5, 0)
    assert len(decode(e2e, HeadKind.END2END, DecodeParams())) == 1
    raw = raw_output([(5, 5, 2, 2, [0.5, 0, 0])])
    assert len(decode(raw, HeadKind.RAW, DecodeParams())) == 1


@pytest.mark.parametrize(
    ("output", "match"),
    [
        (np.zeros((2, 84, 10), dtype=np.float32), "shape"),
        (np.zeros((84, 10), dtype=np.float32), "shape"),
        (np.zeros((1, 4, 10), dtype=np.float32), "class row"),
    ],
)
def test_raw_rejects_bad_shapes(output: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        decode_raw(output, DecodeParams())


def test_end2end_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="last dimension"):
        decode_end2end(np.zeros((1, 10, 7), dtype=np.float32), DecodeParams())


def test_infer_head_prefers_metadata_then_shape() -> None:
    assert infer_head((1, 84, 8400), "True") is HeadKind.END2END
    assert infer_head((1, 1000, 6), "False") is HeadKind.RAW
    assert infer_head((1, 84, 8400), None) is HeadKind.RAW
    assert infer_head((1, 1000, 6), None) is HeadKind.END2END
    with pytest.raises(ValueError, match="metadata"):
        infer_head((1, 84, 8400), "yes")
    with pytest.raises(ValueError, match="shape"):
        infer_head((84, 8400), None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"conf_threshold": -0.1},
        {"iou_threshold": 1.1},
        {"max_det": 0},
        {"max_nms": 0},
    ],
)
def test_decode_params_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        DecodeParams(**kwargs)  # type: ignore[arg-type]


def test_defaults_are_the_ultralytics_predict_defaults() -> None:
    # Verified in ultralytics 8.4.265: engine/predictor.py default_conf, utils PREDICT_IOU and
    # PREDICT_MAX_DET, utils/nms.py max_nms.
    params = DecodeParams()
    assert (params.conf_threshold, params.iou_threshold, params.max_det, params.max_nms) == (
        0.25,
        0.5,
        1000,
        30000,
    )


def test_multi_label_keeps_every_class_above_the_threshold() -> None:
    """Ultralytics validation (multi_label=True): one anchor may yield one box per class."""
    pred = np.zeros((1, 4 + 3, 2), dtype=np.float32)
    pred[0, :4, 0] = (50, 50, 20, 20)
    pred[0, 4:, 0] = (0.9, 0.6, 0.0005)  # classes 0 and 1 above conf, class 2 below
    pred[0, :4, 1] = (10, 10, 4, 4)
    pred[0, 4:, 1] = (0.0, 0.0, 0.3)
    single = decode_raw(pred, DecodeParams(conf_threshold=0.001, iou_threshold=0.7))
    multi = decode_raw(
        pred, DecodeParams(conf_threshold=0.001, iou_threshold=0.7, multi_label=True)
    )
    assert sorted(single.class_ids.tolist()) == [0, 2]
    scores = [round(float(v), 3) for v in multi.scores]
    pairs = sorted(zip(multi.class_ids.tolist(), scores, strict=True))
    assert pairs == [(0, 0.9), (1, 0.6), (2, 0.3)]
    # NMS is per class, so the two boxes of anchor 0 (same coordinates) both survive.
    np.testing.assert_allclose(multi.boxes[multi.class_ids == 1][0], (40, 40, 60, 60))
