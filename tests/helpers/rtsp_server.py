"""Local MediaMTX + ffmpeg test-pattern publisher, for the RTSP tests (marker ``rtsp``).

Needs the MediaMTX binary (``EVB_MEDIAMTX`` or ``mediamtx`` on PATH) and ``ffmpeg`` on PATH; CI
installs both. Docker users get the same setup from docker/compose.yaml instead.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "docker" / "mediamtx.yml"


def mediamtx_binary() -> str | None:
    explicit = os.environ.get("EVB_MEDIAMTX")
    if explicit:
        return explicit if Path(explicit).is_file() else None
    return shutil.which("mediamtx")


def available() -> bool:
    return mediamtx_binary() is not None and shutil.which("ffmpeg") is not None


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_port(port: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket() as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.05)
    return False


class RtspTestServer:
    """MediaMTX on a free port with a 640x480 test pattern published at ``/test``."""

    def __init__(self, workdir: Path, fps: int = 30) -> None:
        binary = mediamtx_binary()
        if binary is None or shutil.which("ffmpeg") is None:
            raise RuntimeError("MediaMTX and ffmpeg are required")
        self._binary = binary
        self._fps = fps
        self.port = free_port()
        self._config = workdir / "mediamtx.yml"
        self._config.write_text(
            CONFIG.read_text(encoding="utf-8").replace(":8554", f":{self.port}"), encoding="utf-8"
        )
        self._logs = workdir
        self._server: subprocess.Popen[bytes] | None = None
        self._publisher: subprocess.Popen[bytes] | None = None

    @property
    def url(self) -> str:
        return f"rtsp://127.0.0.1:{self.port}/test"

    def start_server(self) -> None:
        log = (self._logs / "mediamtx.log").open("ab")
        self._server = subprocess.Popen(
            [self._binary, str(self._config)],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=self._logs,  # anything MediaMTX writes stays in the test's temp folder
        )
        if not _wait_port(self.port, 10):
            raise RuntimeError("MediaMTX did not start listening")

    def start_publisher(self) -> None:
        log = (self._logs / "ffmpeg.log").open("ab")
        self._publisher = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-re",
                "-f", "lavfi", "-i", f"testsrc2=size=640x480:rate={self._fps}",
                "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
                "-g", str(self._fps), "-pix_fmt", "yuv420p",
                "-f", "rtsp", "-rtsp_transport", "tcp", self.url,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )  # fmt: skip

    def start(self, wait_s: float = 15.0) -> None:
        self.start_server()
        self.start_publisher()
        if not self.wait_until_publishing(wait_s):
            raise RuntimeError("the test pattern did not appear on the server")

    def wait_until_publishing(self, timeout: float) -> bool:
        """True once a reader can open the stream (the publisher is online)."""
        import cv2

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1000])
            ok = cap.isOpened()
            cap.release()
            if ok:
                return True
            time.sleep(0.2)
        return False

    def stop_server(self) -> None:
        self._terminate(self._server)
        self._server = None

    def stop_publisher(self) -> None:
        self._terminate(self._publisher)
        self._publisher = None

    def restart(self) -> None:
        """Bring the server and the publisher back after `stop_server()`."""
        self.stop_publisher()  # ffmpeg exits on its own when the server goes away
        self.start()

    def stop(self) -> None:
        self.stop_publisher()
        self.stop_server()

    @staticmethod
    def _terminate(process: subprocess.Popen[bytes] | None) -> None:
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(5)
