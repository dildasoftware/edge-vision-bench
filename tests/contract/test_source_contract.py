"""FrameSource contract (plan §2.1). Every source adapter is added to SOURCES.

Each entry gives a factory and the number of frames a finite source delivers (None for live,
endless sources).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from pipeline_helpers import FakeVideoCapture

from edgevision.adapters.sources.file_source import FileSource
from edgevision.adapters.sources.image_folder_source import ImageFolderSource
from edgevision.adapters.sources.rtsp_source import RtspSource
from edgevision.adapters.sources.synthetic_source import SyntheticSource
from edgevision.adapters.sources.webcam_source import WebcamSource
from edgevision.domain.errors import EndOfStream, SourceOpenError
from edgevision.ports.interfaces import FrameSource

SourceFactory = Callable[[Path], FrameSource]


def _video(folder: Path, n_frames: int = 10) -> Path:
    path = folder / "contract.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 30.0, (160, 120))
    for i in range(n_frames):
        writer.write(np.full((120, 160, 3), i * 10, dtype=np.uint8))
    writer.release()
    return path


def _stills(folder: Path, n: int = 7) -> Path:
    target = folder / "stills"
    target.mkdir()
    for i in range(n):
        cv2.imwrite(str(target / f"{i:03d}.png"), np.full((40, 60, 3), i * 30, dtype=np.uint8))
    (target / "notes.txt").write_text("not an image", encoding="utf-8")
    return target


SOURCES: dict[str, tuple[SourceFactory, int | None]] = {
    "synthetic": (
        lambda _: SyntheticSource(
            width=160, height=120, fps=30.0, n_objects=3, seed=7, n_frames=10
        ),
        10,
    ),
    "file": (lambda folder: FileSource(_video(folder)), 10),
    "images": (lambda folder: ImageFolderSource(_stills(folder)), 7),
    # Live sources end with SourceLostError, not EndOfStream; the fakes deliver 50 frames.
    "rtsp": (
        lambda _: RtspSource("rtsp://contract/test", capture_factory=lambda: FakeVideoCapture(50)),
        None,
    ),
    "webcam": (lambda _: WebcamSource(0, capture_factory=lambda: FakeVideoCapture(50)), None),
}


@pytest.fixture(params=sorted(SOURCES))
def source_case(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[tuple[FrameSource, int | None]]:
    factory, finite_frames = SOURCES[request.param]
    source = factory(tmp_path)
    yield source, finite_frames
    source.close()


def test_conforms_to_the_port(source_case: tuple[FrameSource, int | None]) -> None:
    source, _ = source_case
    assert isinstance(source, FrameSource)
    assert source.name
    assert source.nominal_fps > 0


def test_read_before_open_raises(source_case: tuple[FrameSource, int | None]) -> None:
    source, _ = source_case
    with pytest.raises(SourceOpenError):
        source.read()


def test_frames_are_valid_ordered_and_read_only(
    source_case: tuple[FrameSource, int | None],
) -> None:
    source, _ = source_case
    source.open()
    frames = [frame for frame in (source.read() for _ in range(5)) if frame is not None]
    assert frames
    ids = [frame.frame_id for frame in frames]
    assert ids == sorted(set(ids))
    stamps = [frame.t_capture_ns for frame in frames]
    assert all(stamp > 0 for stamp in stamps)
    assert stamps == sorted(stamps)
    for frame in frames:
        assert frame.image.dtype == np.uint8
        assert frame.image.ndim == 3
        assert frame.image.shape[2] == 3
        assert not frame.image.flags.writeable
        assert frame.trace.frame_id == frame.frame_id


def test_finite_sources_end_with_end_of_stream(
    source_case: tuple[FrameSource, int | None],
) -> None:
    source, finite_frames = source_case
    if finite_frames is None:
        pytest.skip("live source")
    source.open()
    delivered: list[int] = []

    def drain() -> None:
        while True:
            frame = source.read()
            if frame is not None:
                delivered.append(frame.frame_id)

    with pytest.raises(EndOfStream):
        drain()
    assert len(delivered) == finite_frames


def test_frame_ids_keep_increasing_across_reopen(
    source_case: tuple[FrameSource, int | None],
) -> None:
    source, _ = source_case
    source.open()
    first = source.read()
    source.close()
    source.open()
    second = source.read()
    assert first is not None
    assert second is not None
    assert second.frame_id > first.frame_id


def test_close_is_idempotent(source_case: tuple[FrameSource, int | None]) -> None:
    source, _ = source_case
    source.open()
    source.close()
    source.close()
    with pytest.raises(SourceOpenError):
        source.read()
