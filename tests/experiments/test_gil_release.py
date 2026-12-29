"""GIL experiment that validates the thread-per-stage design (ADR-0002, plan S2).

Question: while one thread is inside ``InferenceSession.run``, can other Python threads make
progress? If ONNX Runtime held the GIL, the capture, encoder and API threads would stall for the
whole inference and the single-process design would not work.

Two kinds of evidence, all with ``intra_op_threads=1`` so that one ``run`` call keeps exactly one
core busy and the result is not hidden by ORT's own threading:

* **Progress share** (runs in CI): a pure-Python thread counts loop iterations while another
  thread is inside ``run``; its rate is compared with its rate alone. A held GIL gives a share
  near 0, a released GIL a share near 1 (two free cores). This isolates the GIL from how much
  hardware parallelism the machine has, so it is stable on shared CI runners.
* **Speed-up** (the criterion written in the plan, marked ``slow``): sequential time divided by
  concurrent time for (a) two threads calling ``run`` and (b) ``run`` next to pure-Python work.
  It approaches 2.0 with the GIL released and two free cores, and stays near 1.0 with the GIL
  held. On the 2-vCPU build VM single trials varied between x1.1 and x1.9, because the result
  also depends on how free the second core is; hence the median of many trials.

Calls must be long compared with the interpreter switch interval (``sys.getswitchinterval()``,
5 ms by default): a thread returning from ``run`` waits up to one interval for a busy Python
thread to hand back the GIL. With 0.7 ms calls that wait dominated and the run||python speed-up
fell to x0.98 (first attempt, recorded in ADR-0002), so the synthetic models are sized for calls
of 20 ms or more.
"""

from __future__ import annotations

import os
import statistics
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tiny_onnx import matmul_chain_model

from edgevision.adapters.detectors.ort_session import SessionConfig, build_session

THRESHOLD = 1.3
TRIALS = 9
SHARE_THRESHOLD = 0.5
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

pytestmark = pytest.mark.skipif(
    (os.cpu_count() or 1) < 2, reason="the experiment needs at least two CPU cores"
)


def _concurrently(*jobs: Callable[[], None]) -> float:
    barrier = threading.Barrier(len(jobs) + 1)

    def wrap(job: Callable[[], None]) -> None:
        barrier.wait()
        job()

    threads = [threading.Thread(target=wrap, args=(job,)) for job in jobs]
    for thread in threads:
        thread.start()
    barrier.wait()
    start = time.perf_counter()
    for thread in threads:
        thread.join()
    return time.perf_counter() - start


def _timed(job: Callable[[], None]) -> float:
    start = time.perf_counter()
    job()
    return time.perf_counter() - start


def _python_work(iterations: int) -> Callable[[], None]:
    def job() -> None:
        total = 0
        for i in range(iterations):
            total += i * i % 7
        if total < 0:  # pragma: no cover - keeps the loop from being optimised away
            raise AssertionError

    return job


def run_experiment(session: Any, feed: dict[str, np.ndarray], calls: int) -> dict[str, float]:
    def infer(n: int) -> Callable[[], None]:
        def job() -> None:
            for _ in range(n):
                session.run(None, feed)

        return job

    infer(3)()  # warm-up
    t_infer = statistics.median(_timed(infer(calls)) for _ in range(3))
    iterations = 200_000
    t_probe = _timed(_python_work(iterations))
    iterations = max(int(iterations * t_infer / t_probe), 1_000)  # match the inference duration
    python_job = _python_work(iterations)

    run_run, run_python = [], []
    for _ in range(TRIALS):
        sequential = _timed(infer(2 * calls))
        run_run.append(sequential / _concurrently(infer(calls), infer(calls)))
        sequential = _timed(infer(calls)) + _timed(python_job)
        run_python.append(sequential / _concurrently(infer(calls), python_job))
    return {
        "ms_per_call": 1000 * t_infer / calls,
        "speedup_run_run": statistics.median(run_run),
        "speedup_run_python": statistics.median(run_python),
    }


def progress_share(session: Any, feed: dict[str, np.ndarray], calls: int) -> float:
    """Rate of a pure-Python counter while ``run`` executes, relative to its rate alone."""
    session.run(None, feed)  # warm-up

    def count_until(stop: threading.Event) -> tuple[int, float]:
        n = 0
        start = time.perf_counter()
        while not stop.is_set():
            n += 1
        return n, time.perf_counter() - start

    def infer_then_set(stop: threading.Event) -> None:
        for _ in range(calls):
            session.run(None, feed)
        stop.set()

    busy_stop = threading.Event()
    worker = threading.Thread(target=infer_then_set, args=(busy_stop,))
    worker.start()
    busy_n, busy_s = count_until(busy_stop)
    worker.join()

    idle_stop = threading.Event()
    timer = threading.Timer(busy_s, idle_stop.set)
    timer.start()
    idle_n, idle_s = count_until(idle_stop)
    timer.join()
    return (busy_n / busy_s) / (idle_n / idle_s)


def _report(name: str, result: dict[str, float]) -> None:
    print(
        f"\n[GIL] {name}: {result['ms_per_call']:.1f} ms/call, "
        f"run||run x{result['speedup_run_run']:.2f}, "
        f"run||python x{result['speedup_run_python']:.2f} (threshold x{THRESHOLD}, "
        f"switch interval {sys.getswitchinterval() * 1000:.0f} ms)"
    )


def _chain_session(tmp_path: Path) -> tuple[Any, dict[str, np.ndarray]]:
    path = matmul_chain_model(tmp_path / "chain.onnx", size=512, depth=12)
    session, _ = build_session(path, SessionConfig(intra_op_threads=1))
    feed = {"x": np.random.default_rng(0).standard_normal((512, 512)).astype(np.float32)}
    return session, feed


def test_python_threads_keep_running_during_session_run(tmp_path: Path) -> None:
    session, feed = _chain_session(tmp_path)
    shares = [progress_share(session, feed, calls=5) for _ in range(3)]
    print(f"\n[GIL] progress share of a Python thread during run: {shares}")
    assert statistics.median(shares) >= SHARE_THRESHOLD


@pytest.mark.model
@pytest.mark.parametrize("file_name", ["yolo26n_raw_640.onnx", "yolo26n_end2end_640.onnx"])
def test_python_threads_keep_running_during_yolo26n_run(file_name: str) -> None:
    session, feed = _yolo_session(file_name)
    shares = [progress_share(session, feed, calls=3) for _ in range(3)]
    print(f"\n[GIL] {file_name} progress share: {shares}")
    assert statistics.median(shares) >= SHARE_THRESHOLD


def _yolo_session(file_name: str) -> tuple[Any, dict[str, np.ndarray]]:
    path = MODELS_DIR / file_name
    if not path.exists():
        pytest.skip(f"{path} not exported (scripts/export_onnx.py)")
    session, _ = build_session(path, SessionConfig(intra_op_threads=1))
    return session, {"images": np.full((1, 3, 640, 640), 114 / 255, dtype=np.float32)}


@pytest.mark.slow
def test_session_run_releases_the_gil_on_a_synthetic_model(tmp_path: Path) -> None:
    session, feed = _chain_session(tmp_path)
    result = run_experiment(session, feed, calls=4)
    assert result["ms_per_call"] >= 5, "calls too short for a meaningful GIL measurement"
    _report("matmul chain", result)
    assert result["speedup_run_run"] >= THRESHOLD
    assert result["speedup_run_python"] >= THRESHOLD


@pytest.mark.model
@pytest.mark.slow
@pytest.mark.parametrize("file_name", ["yolo26n_raw_640.onnx", "yolo26n_end2end_640.onnx"])
def test_session_run_releases_the_gil_on_yolo26n(file_name: str) -> None:
    session, feed = _yolo_session(file_name)
    result = run_experiment(session, feed, calls=4)
    _report(file_name, result)
    assert result["speedup_run_run"] >= THRESHOLD
    assert result["speedup_run_python"] >= THRESHOLD
