r"""Measure how OpenCV's RTSP read timeout behaves on this machine (plan S3, ADR-0007).

Run it on Windows (and anywhere else) with the compose bench up:

    docker compose -f docker/compose.yaml up -d
    uv run python scripts/probe_rtsp_timeout.py ^
        --pause-cmd "docker compose -f docker/compose.yaml pause mediamtx" ^
        --resume-cmd "docker compose -f docker/compose.yaml unpause mediamtx"

(``^`` continues a line in Windows cmd; use ``\`` in bash or a backtick in PowerShell.)

It reads frames, pauses the server (connection stays open, no data: a stalled camera), measures
how long ``read()`` takes to return False with ``CAP_PROP_READ_TIMEOUT_MSEC`` set, resumes the
server, and prints one JSON line to paste into ADR-0007.
"""

from __future__ import annotations

import argparse
import json
import platform
import shlex
import subprocess
import time

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="rtsp://localhost:8554/test")
    parser.add_argument("--open-timeout-ms", type=int, default=3000)
    parser.add_argument("--read-timeout-ms", type=int, default=2000)
    parser.add_argument("--pause-cmd", required=True, help="command that stalls the server")
    parser.add_argument("--resume-cmd", required=True, help="command that resumes the server")
    parser.add_argument("--give-up-s", type=float, default=60.0)
    args = parser.parse_args()

    params = [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
        args.open_timeout_ms,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
        args.read_timeout_ms,
    ]
    cap = cv2.VideoCapture(args.url, cv2.CAP_FFMPEG, params)
    if not cap.isOpened():
        raise SystemExit(f"could not open {args.url}")
    for _ in range(30):
        cap.read()

    subprocess.run(shlex.split(args.pause_cmd), check=True)  # user-supplied command
    start = time.perf_counter()
    first_fail_s = None
    extra_frames = 0
    try:
        while time.perf_counter() - start < args.give_up_s:
            ok, _ = cap.read()
            if not ok:
                first_fail_s = time.perf_counter() - start
                break
            extra_frames += 1
        second_start = time.perf_counter()
        ok, _ = cap.read()
        second_s = time.perf_counter() - second_start
    finally:
        subprocess.run(shlex.split(args.resume_cmd), check=True)
        cap.release()

    print(
        json.dumps(
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "read_timeout_ms": args.read_timeout_ms,
                "buffered_frames_after_pause": extra_frames,
                "first_failing_read_s": None if first_fail_s is None else round(first_fail_s, 2),
                "next_read_s": round(second_s, 2),
                "next_read_ok": bool(ok),
                "timeout_honoured": first_fail_s is not None,
            }
        )
    )


if __name__ == "__main__":
    main()
