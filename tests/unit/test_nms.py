"""NMS against a brute-force reference and OpenCV (plan S2 acceptance criterion)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from edgevision.vision.nms import batched_nms, box_area, iou_matrix, nms


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else float("nan")


def brute_force_nms(
    boxes: np.ndarray, scores: np.ndarray, threshold: float, max_det: int | None = None
) -> list[int]:
    """Textbook greedy NMS, one pair at a time; suppress only if IoU > threshold."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])  # sorted() is stable
    suppressed = [False] * len(scores)
    keep: list[int] = []
    for pos, i in enumerate(order):
        if suppressed[i]:
            continue
        keep.append(i)
        if max_det is not None and len(keep) == max_det:
            break
        for j in order[pos + 1 :]:
            if not suppressed[j] and _iou(boxes[i], boxes[j]) > threshold:
                suppressed[j] = True
    return keep


def random_case(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Boxes clustered around a few centres so that many of them overlap."""
    n = int(rng.integers(0, 60))
    centres = rng.uniform(0, 640, size=(int(rng.integers(1, 6)), 2))
    pick = centres[rng.integers(0, len(centres), size=n)]
    xy = pick + rng.normal(0, 15, size=(n, 2))
    wh = rng.uniform(5, 120, size=(n, 2))
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], axis=1)
    scores = rng.uniform(0, 1, size=n)
    if n and rng.uniform() < 0.2:  # exercise exact score ties
        scores[: n // 2] = 0.5
    return boxes, scores


def test_matches_brute_force_on_1000_random_cases() -> None:
    rng = np.random.default_rng(2026)
    for case in range(1000):
        boxes, scores = random_case(rng)
        threshold = float(rng.choice([0.0, 0.3, 0.45, 0.5, 0.7, 1.0, rng.uniform()]))
        max_det = None if case % 3 else int(rng.integers(1, 10))
        expected = brute_force_nms(boxes, scores, threshold, max_det)
        got = nms(boxes, scores, threshold, max_det).tolist()
        assert got == expected, f"case {case}"


def test_cross_check_with_opencv_nmsboxes() -> None:
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(300):
        boxes, scores = random_case(rng)
        if len(scores) == 0:
            continue
        scores = scores + rng.uniform(0, 1e-6, len(scores))  # OpenCV breaks ties its own way
        threshold = float(rng.uniform(0.1, 0.9))
        rects = [(float(x1), float(y1), float(x2 - x1), float(y2 - y1)) for x1, y1, x2, y2 in boxes]
        ours = set(nms(boxes, scores, threshold).tolist())
        theirs = {
            int(i)
            for i in np.asarray(cv2.dnn.NMSBoxes(rects, scores.tolist(), 0.0, threshold)).reshape(
                -1
            )
        }
        assert ours == theirs
        checked += 1
    assert checked > 250


def test_edge_cases() -> None:
    assert nms(np.zeros((0, 4)), np.zeros(0), 0.5).tolist() == []
    assert nms([[0, 0, 10, 10]], [0.3], 0.5).tolist() == [0]
    same = [[0, 0, 10, 10]] * 3
    assert nms(same, [0.2, 0.9, 0.5], 0.5).tolist() == [1]
    assert nms(same, [0.2, 0.9, 0.5], 1.0).tolist() == [1, 2, 0]  # IoU 1 is not > 1
    # Empty boxes: IoU is 0/0, which never suppresses (torchvision behaviour).
    assert nms([[5, 5, 5, 5], [5, 5, 5, 5]], [0.9, 0.8], 0.0).tolist() == [0, 1]
    assert nms(same, [0.2, 0.9, 0.5], 1.0, max_det=2).tolist() == [1, 2]
    assert nms(same, [0.2, 0.9, 0.5], 1.0, max_det=0).tolist() == []


def test_threshold_is_strict() -> None:
    # Two 10x10 boxes overlapping in a 10x5 strip: IoU = 50 / 150 = 1/3.
    boxes = [[0, 0, 10, 10], [0, 5, 10, 15]]
    assert nms(boxes, [0.9, 0.8], 1 / 3).tolist() == [0, 1]
    assert nms(boxes, [0.9, 0.8], 0.33).tolist() == [0]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"iou_threshold": 1.5}, "iou_threshold"),
        ({"iou_threshold": 0.5, "max_det": -1}, "max_det"),
    ],
)
def test_rejects_invalid_parameters(kwargs: dict[str, float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        nms([[0, 0, 1, 1]], [0.5], **kwargs)  # type: ignore[arg-type]


def test_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="scores"):
        nms([[0, 0, 1, 1]], [0.5, 0.6], 0.5)
    with pytest.raises(ValueError, match="class ids"):
        batched_nms([[0, 0, 1, 1]], [0.5], [0, 1], 0.5)


def test_batched_nms_keeps_overlapping_boxes_of_different_classes() -> None:
    boxes = [[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]]
    scores = [0.9, 0.8, 0.7]
    assert batched_nms(boxes, scores, [0, 0, 1], 0.5).tolist() == [0, 2]
    assert batched_nms(boxes, scores, [0, 0, 1], 0.5, agnostic=True).tolist() == [0]


def test_batched_nms_equals_per_class_nms() -> None:
    rng = np.random.default_rng(11)
    for _ in range(200):
        boxes, scores = random_case(rng)
        classes = rng.integers(0, 4, size=len(scores))
        got = set(batched_nms(boxes, scores, classes, 0.5).tolist())
        expected: set[int] = set()
        for c in np.unique(classes):
            idx = np.flatnonzero(classes == c)
            expected.update(idx[brute_force_nms(boxes[idx], scores[idx], 0.5)].tolist())
        assert got == expected


def test_batched_nms_rejects_coordinates_wider_than_max_wh() -> None:
    with pytest.raises(ValueError, match="max_wh"):
        batched_nms([[0, 0, 8000, 10]], [0.5], [0], 0.5)


def test_iou_matrix_known_values() -> None:
    a = np.array([[0, 0, 10, 10], [0, 0, 0, 0]], dtype=np.float32)
    b = np.array([[0, 5, 10, 15], [20, 20, 30, 30], [0, 0, 10, 10]], dtype=np.float32)
    iou = iou_matrix(a, b)
    np.testing.assert_allclose(iou[0], [1 / 3, 0.0, 1.0])
    np.testing.assert_array_equal(iou[1], [0.0, 0.0, 0.0])  # zero union -> 0, not NaN
    np.testing.assert_allclose(iou_matrix(b, a), iou.T)
    np.testing.assert_array_equal(box_area([[0, 0, 2, 3], [5, 5, 4, 4]]), [6.0, 0.0])
