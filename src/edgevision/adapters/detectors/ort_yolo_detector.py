"""YOLO26 detector on ONNX Runtime (the production `Detector`, plan §2.2).

preprocess  = letterbox + BGR->RGB + NCHW float32 / 255   (``vision.letterbox``)
infer       = one ``InferenceSession.run`` call            (``ort_session``)
postprocess = head decode (+ NMS for the raw head), map boxes back to the source image
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from edgevision.adapters.detectors.model_registry import ModelEntry, verify_model
from edgevision.adapters.detectors.ort_session import SessionConfig, build_session
from edgevision.domain.detections import Detections, PreprocessMeta
from edgevision.ports.interfaces import Clock, EventSink
from edgevision.vision.letterbox import PAD_VALUE, letterbox, to_input_tensor, unletterbox_boxes
from edgevision.vision.yolo_decode import DecodeParams, HeadKind, decode, infer_head


class OrtYoloDetector:
    """`Detector` backed by an exported YOLO26 ONNX file."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        session_config: SessionConfig | None = None,
        params: DecodeParams | None = None,
        verify: bool = True,
        manifest_path: Path | None = None,
        name: str | None = None,
        events: EventSink | None = None,
        clock: Clock | None = None,
    ) -> None:
        path = Path(model_path)
        self._entry: ModelEntry | None = verify_model(path, manifest_path) if verify else None
        self._session, self._provider = build_session(
            path, session_config or SessionConfig(), events=events, clock=clock
        )
        self._params = params or DecodeParams()
        self._name = name or path.stem

        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"{path.name}: expected one input, found {len(inputs)}")
        shape = inputs[0].shape
        if len(shape) != 4 or not all(isinstance(d, int) for d in shape) or shape[:2] != [1, 3]:
            raise ValueError(f"{path.name}: expected a static (1, 3, H, W) input, got {shape}")
        if inputs[0].type != "tensor(float)":
            raise ValueError(
                f"{path.name}: only float32 inputs are supported, got {inputs[0].type}"
            )
        self._input_name = str(inputs[0].name)
        self._input_size = (int(shape[3]), int(shape[2]))
        outputs = self._session.get_outputs()
        self._output_names = [str(o.name) for o in outputs]

        metadata: dict[str, str] = dict(self._session.get_modelmeta().custom_metadata_map)
        if self._entry is not None:
            self._head = HeadKind(self._entry.head)
            self._class_names = self._entry.class_names
            self._precision = self._entry.precision
        else:
            self._head = infer_head(tuple(outputs[0].shape), metadata.get("end2end"))
            self._class_names = _names_from_metadata(metadata.get("names"))
            self._precision = "fp32"

    # -- Detector properties ----------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    @property
    def active_provider(self) -> str:
        return self._provider

    # -- extra read-only information --------------------------------------------------------

    @property
    def head(self) -> HeadKind:
        return self._head

    @property
    def class_names(self) -> tuple[str, ...]:
        return self._class_names

    @property
    def params(self) -> DecodeParams:
        return self._params

    # -- Detector methods -------------------------------------------------------------------

    def warmup(self, n: int) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        width, height = self._input_size
        blank = np.full((1, 3, height, width), PAD_VALUE / 255.0, dtype=np.float32)
        for _ in range(n):
            self.infer(blank)

    def preprocess(
        self, image: npt.NDArray[np.uint8]
    ) -> tuple[npt.NDArray[np.float32], PreprocessMeta]:
        padded, meta = letterbox(image, self._input_size)
        return to_input_tensor(padded), meta

    def infer(self, tensor: npt.NDArray[np.float32]) -> Sequence[npt.NDArray[Any]]:
        outputs = self._session.run(self._output_names, {self._input_name: tensor})
        return [np.asarray(o) for o in outputs]

    def postprocess(self, raw: Sequence[npt.NDArray[Any]], meta: PreprocessMeta) -> Detections:
        decoded = decode(raw[0], self._head, self._params)
        boxes = unletterbox_boxes(decoded.boxes, meta)
        # The head can in principle emit an inverted box; Detections rejects those, so drop them.
        valid = (boxes[:, 2] >= boxes[:, 0]) & (boxes[:, 3] >= boxes[:, 1])
        return Detections.from_arrays(boxes[valid], decoded.scores[valid], decoded.class_ids[valid])


def _names_from_metadata(raw: str | None) -> tuple[str, ...]:
    """Ultralytics stores class names as a Python dict literal, e.g. ``{0: 'person', ...}``."""
    if not raw:
        return ()
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return ()
    if not isinstance(parsed, dict):
        return ()
    return tuple(str(parsed[k]) for k in sorted(parsed))
