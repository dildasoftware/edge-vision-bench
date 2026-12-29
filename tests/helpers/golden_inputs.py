"""Deterministic golden-test inputs (shared by scripts/make_golden.py and the golden test).

The plan (S2) called for 20 COCO val2017 images. images.cocodataset.org is not reachable from the
build workspace, so the golden set is built from ``bus.jpg`` (810x1080, a street scene bundled
with Ultralytics) and 20 deterministic variants that exercise the letterbox geometry:
portrait/landscape/square, odd sizes, strong down- and up-scaling, thin strips, flips, rotations,
grayscale and brightness changes. Only operations that are bit-exact across OpenCV/NumPy builds
are used (nearest-neighbour resize, slicing, integer arithmetic). The COCO version of the test can
be added on a machine that can download COCO.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

Image = npt.NDArray[np.uint8]

IMAGES_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "images"
SOURCES = ("bus.jpg",)


def _resize(width: int, height: int) -> Callable[[Image], Image]:
    def op(image: Image) -> Image:
        return np.asarray(
            cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST), dtype=np.uint8
        )

    return op


def _center_square(image: Image) -> Image:
    h, w = image.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    return np.ascontiguousarray(image[top : top + side, left : left + side])


def _top_strip(image: Image) -> Image:
    return np.ascontiguousarray(image[: max(image.shape[0] // 4, 1)])


def _left_strip(image: Image) -> Image:
    return np.ascontiguousarray(image[:, : max(image.shape[1] // 5, 1)])


def _hflip(image: Image) -> Image:
    return np.ascontiguousarray(image[:, ::-1])


def _gray(image: Image) -> Image:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.asarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), dtype=np.uint8)


def _rot90(image: Image) -> Image:
    return np.ascontiguousarray(np.rot90(image))


def _rot180(image: Image) -> Image:
    return np.ascontiguousarray(image[::-1, ::-1])


def _bottom_half(image: Image) -> Image:
    return np.ascontiguousarray(image[image.shape[0] // 2 :])


def _scale_intensity(numerator: int, denominator: int, offset: int) -> Callable[[Image], Image]:
    def op(image: Image) -> Image:
        values = image.astype(np.int32) * numerator // denominator + offset
        return np.clip(values, 0, 255).astype(np.uint8)

    return op


def _identity(image: Image) -> Image:
    return image


VARIANTS: dict[str, Callable[[Image], Image]] = {
    "orig": _identity,
    "resize_640x480": _resize(640, 480),
    "resize_320x320": _resize(320, 320),
    "resize_641x479": _resize(641, 479),
    "resize_1333x751": _resize(1333, 751),
    "resize_1920x1080": _resize(1920, 1080),
    "resize_480x854": _resize(480, 854),
    "resize_161x97": _resize(161, 97),
    "resize_97x161": _resize(97, 161),
    "center_square": _center_square,
    "top_strip": _top_strip,
    "left_strip": _left_strip,
    "bottom_half": _bottom_half,
    "hflip": _hflip,
    "rot90": _rot90,
    "rot180": _rot180,
    "rot90_resize_1280x720": lambda image: _resize(1280, 720)(_rot90(image)),
    "gray": _gray,
    "dim": _scale_intensity(3, 5, 0),
    "bright": _scale_intensity(13, 10, 20),
}


def image_sha256(image: Image) -> str:
    """Hash of shape + pixels, to detect a platform that decodes or resizes differently."""
    digest = hashlib.sha256(repr(image.shape).encode())
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()


def load_source(name: str) -> Image:
    image = cv2.imread(str(IMAGES_DIR / name), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(IMAGES_DIR / name)
    return np.asarray(image, dtype=np.uint8)


def golden_inputs() -> dict[str, Image]:
    """All golden inputs keyed ``<source stem>__<variant>``."""
    inputs: dict[str, Image] = {}
    for source in SOURCES:
        base = load_source(source)
        for variant, op in VARIANTS.items():
            inputs[f"{Path(source).stem}__{variant}"] = op(base)
    return inputs
