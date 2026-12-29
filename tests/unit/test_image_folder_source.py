"""ImageFolderSource: still images as a frame source for benchmarks and evaluation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from edgevision.adapters.sources.image_folder_source import ImageFolderSource
from edgevision.bootstrap import source_factory
from edgevision.config import load_config
from edgevision.core.clock import FakeClock
from edgevision.domain.errors import ConfigError, EndOfStream, SourceOpenError


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    root = tmp_path / "imgs"
    root.mkdir()
    for i, name in enumerate(["b.png", "a.jpg", "c.png"]):
        cv2.imwrite(str(root / name), np.full((20 + i, 30, 3), i * 40, np.uint8))
    (root / "broken.png").write_bytes(b"not an image")
    (root / "notes.txt").write_text("ignored", encoding="utf-8")
    return root


def test_reads_sorted_images_and_skips_unreadable_files(folder: Path) -> None:
    source = ImageFolderSource(folder)
    source.open()
    frames = [source.read() for _ in range(3)]
    with pytest.raises(EndOfStream):
        source.read()
    assert [f.frame_id for f in frames if f] == [0, 1, 2]
    assert [f.image.shape[0] for f in frames if f] == [21, 20, 22]  # a.jpg, b.png, c.png
    assert source.skipped == 1
    assert not frames[0].image.flags.writeable  # type: ignore[union-attr]
    assert not source.is_live


def test_limit_and_loop(folder: Path) -> None:
    source = ImageFolderSource(folder, limit=2, loop=True)
    source.open()
    ids = [source.read().frame_id for _ in range(5)]  # type: ignore[union-attr]
    assert ids == [0, 1, 2, 3, 4]


def test_paced_mode_releases_frames_at_the_nominal_rate(folder: Path) -> None:
    clock = FakeClock()
    source = ImageFolderSource(folder, paced=True, fps=10.0, clock=clock)
    source.open()
    start = clock.now_ns()
    stamps = [source.read().trace.t_capture - start for _ in range(3)]  # type: ignore[union-attr]
    assert stamps == [0, 100_000_000, 200_000_000]
    assert source.is_live
    assert source.nominal_fps == 10.0


def test_open_errors(tmp_path: Path) -> None:
    with pytest.raises(SourceOpenError, match="not found"):
        ImageFolderSource(tmp_path / "nope").open()
    (tmp_path / "empty").mkdir()
    with pytest.raises(SourceOpenError, match="no images"):
        ImageFolderSource(tmp_path / "empty").open()
    with pytest.raises(ValueError, match="fps"):
        ImageFolderSource(tmp_path, fps=0)


def test_uri_options_reach_the_source(folder: Path) -> None:
    cfg = load_config(None, [f"source.uri='images:{folder}?limit=2&fps=5'", "source.mode=live"])
    source = source_factory(cfg.source, FakeClock())()
    assert isinstance(source, ImageFolderSource)
    assert source.nominal_fps == 5.0
    assert source.is_live
    for bad in ("limit=x", "fps=0"):
        cfg = load_config(None, [f"source.uri='images:{folder}?{bad}'"])
        with pytest.raises(ConfigError):
            source_factory(cfg.source, FakeClock())
