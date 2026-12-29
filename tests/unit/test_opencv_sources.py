"""File, RTSP and webcam sources (real OpenCV for files, a fake capture for the others)."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from pipeline_helpers import FakeVideoCapture

from edgevision.adapters.sources.file_source import FileSource
from edgevision.adapters.sources.opencv_capture import as_bgr_image, redact_url
from edgevision.adapters.sources.rtsp_source import FFMPEG_OPTIONS_ENV, TCP_TRANSPORT, RtspSource
from edgevision.adapters.sources.webcam_source import WebcamSource
from edgevision.core.clock import FakeClock
from edgevision.domain.errors import EndOfStream, SourceLostError, SourceOpenError


def write_video(path: Path, n_frames: int = 10, fps: float = 25.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), fps, (64, 48))
    assert writer.isOpened()
    for i in range(n_frames):
        writer.write(np.full((48, 64, 3), (i * 20) % 256, dtype=np.uint8))
    writer.release()
    return path


def test_file_source_reads_every_frame_then_ends(tmp_path: Path) -> None:
    source = FileSource(write_video(tmp_path / "v.avi", 10, 25.0))
    source.open()
    assert source.nominal_fps == 25.0
    assert source.is_live is False
    frames = [source.read() for _ in range(10)]
    with pytest.raises(EndOfStream):
        source.read()
    assert [f.frame_id for f in frames if f] == list(range(10))
    assert all(f is not None and not f.image.flags.writeable for f in frames)
    assert frames[4] is not None
    assert frames[4].source_pos_ms == pytest.approx(160.0)
    source.close()
    source.close()


def test_file_source_loops_with_increasing_ids(tmp_path: Path) -> None:
    source = FileSource(write_video(tmp_path / "v.avi", 4), loop=True)
    source.open()
    ids = [f.frame_id for f in (source.read() for _ in range(10)) if f]
    assert ids == list(range(10))


def test_paced_file_source_waits_for_each_frames_time(tmp_path: Path) -> None:
    clock = FakeClock(start_ns=1_000_000_000)
    source = FileSource(write_video(tmp_path / "v.avi", 5, 25.0), paced=True, clock=clock)
    source.open()
    stamps = [f.t_capture_ns for f in (source.read() for _ in range(5)) if f]
    assert [s - stamps[0] for s in stamps] == [0, 40_000_000, 80_000_000, 120_000_000, 160_000_000]
    assert source.is_live


def test_file_source_errors(tmp_path: Path) -> None:
    with pytest.raises(SourceOpenError, match="not found"):
        FileSource(tmp_path / "missing.avi").open()
    with pytest.raises(SourceOpenError, match="before open"):
        FileSource(tmp_path / "missing.avi").read()
    not_video = tmp_path / "x.avi"
    not_video.write_bytes(b"not a video")
    source = FileSource(not_video, capture_factory=lambda: FakeVideoCapture(opened=False))
    with pytest.raises(SourceOpenError, match="could not be opened"):
        source.open()


def test_rtsp_source_raises_source_lost_when_reads_fail() -> None:
    caps: list[FakeVideoCapture] = []

    def factory() -> FakeVideoCapture:
        caps.append(FakeVideoCapture(n_frames=3, fps=15.0))
        return caps[-1]

    source = RtspSource("rtsp://user:secret@cam.local:554/live", capture_factory=factory)
    assert "secret" not in source.name
    assert source.is_live
    source.open()
    assert source.nominal_fps == 15.0
    ids = [f.frame_id for f in (source.read() for _ in range(3)) if f]
    with pytest.raises(SourceLostError):
        source.read()
    source.open()  # reconnect: a fresh capture, frame ids keep increasing
    frame = source.read()
    assert frame is not None
    assert [*ids, frame.frame_id] == [0, 1, 2, 3]
    assert caps[0].released
    with pytest.raises(ValueError, match="positive"):
        RtspSource("rtsp://x", open_timeout_ms=0)


def test_rtsp_source_open_failure_is_a_source_open_error() -> None:
    source = RtspSource("rtsp://x/y", capture_factory=lambda: FakeVideoCapture(opened=False))
    with pytest.raises(SourceOpenError):
        source.open()


def test_rtsp_source_forces_tcp_unless_the_user_set_ffmpeg_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[tuple[object, ...]] = []

    def fake_capture(*args: object) -> FakeVideoCapture:
        created.append(args)
        return FakeVideoCapture()

    monkeypatch.setattr(cv2, "VideoCapture", fake_capture)
    monkeypatch.delenv(FFMPEG_OPTIONS_ENV, raising=False)
    RtspSource("rtsp://h/x", open_timeout_ms=1500, read_timeout_ms=2500).open()
    assert os.environ[FFMPEG_OPTIONS_ENV] == TCP_TRANSPORT
    url, backend, params = created[0]
    assert (url, backend) == ("rtsp://h/x", cv2.CAP_FFMPEG)
    assert params == [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1500, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2500]
    monkeypatch.setenv(FFMPEG_OPTIONS_ENV, "rtsp_transport;udp")
    RtspSource("rtsp://h/x").open()
    assert os.environ[FFMPEG_OPTIONS_ENV] == "rtsp_transport;udp"


def test_webcam_source_applies_hints_and_reports_lost_camera(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = FakeVideoCapture(n_frames=2, fps=30.0)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: fake)
    source = WebcamSource(1, width=320, height=240, fps=30)
    assert source.name == "webcam:1"
    source.open()
    assert fake.props[cv2.CAP_PROP_FRAME_WIDTH] == 320
    assert fake.props[cv2.CAP_PROP_FRAME_HEIGHT] == 240
    assert source.read() is not None
    assert source.read() is not None
    with pytest.raises(SourceLostError):
        source.read()
    with pytest.raises(ValueError, match="non-negative"):
        WebcamSource(-1)


def test_invalid_images_are_rejected() -> None:
    assert as_bgr_image(None) is None
    assert as_bgr_image(np.zeros((4, 4), np.uint8)) is None
    assert as_bgr_image(np.zeros((4, 4, 3), np.float32)) is None
    assert as_bgr_image(np.zeros((0, 4, 3), np.uint8)) is None
    image = np.zeros((4, 4, 3), np.uint8)
    assert as_bgr_image(image) is image


def test_rtsp_read_with_a_non_image_counts_as_lost() -> None:
    class Odd(FakeVideoCapture):
        def read(self) -> tuple[bool, object]:
            return True, np.zeros((4, 4), np.uint8)

    source = RtspSource("rtsp://x", capture_factory=Odd)
    source.open()
    with pytest.raises(SourceLostError):
        source.read()


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("rtsp://user:pa55@10.0.0.2:554/s", "rtsp://user:***@10.0.0.2:554/s"),
        ("rtsp://:pa55@cam/s", "rtsp://***@cam/s"),
        ("rtsp://cam/s", "rtsp://cam/s"),
        ("rtsp://user@cam/s", "rtsp://user@cam/s"),
    ],
)
def test_redact_url(url: str, expected: str) -> None:
    assert redact_url(url) == expected


def test_fps_hint_must_be_positive() -> None:
    with pytest.raises(ValueError, match="fps_hint"):
        RtspSource("rtsp://x", fps_hint=0)
