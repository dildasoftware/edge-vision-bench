"""``edgevision run --headless``: run the pipeline with a 1 Hz console summary (plan S3).

Exit codes: 0 = stopped cleanly, 1 = the run FAILED, 2 = bad configuration, 3 = model integrity
error, 4 = requested execution provider unavailable (strict mode).
"""

from __future__ import annotations

import json
import signal
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from types import FrameType
from typing import Any, TextIO

import psutil

from edgevision.bootstrap import build_runtime
from edgevision.config import load_config
from edgevision.domain.errors import BackendUnavailableError, ConfigError, ModelIntegrityError
from edgevision.domain.health import HealthState
from edgevision.pipeline.runtime import Runtime, RuntimeSnapshot

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INTEGRITY, EXIT_BACKEND = 0, 1, 2, 3, 4
_MB = 1024 * 1024


def _ms(value: float | None) -> str:
    return "  -  " if value is None else f"{value:5.1f}"


def format_summary(snap: RuntimeSnapshot, rss_mb: float) -> str:
    reasons = f"({','.join(snap.reasons)})" if snap.reasons else ""
    return (
        f"[{snap.uptime_s:7.1f}s] {snap.state.value.upper():<12}{reasons} "
        f"fps {snap.fps:5.1f} | drop {snap.drop_rate * 100:5.1f}% | "
        f"e2e p50 {_ms(snap.e2e_p50_ms)} p95 {_ms(snap.e2e_p95_ms)} "
        f"p99 {_ms(snap.e2e_p99_ms)} ms | "
        f"frames {snap.frames_processed} | reconnects {snap.reconnects} | rss {rss_mb:.0f} MB"
        + (
            f" | cpu {snap.process_cpu_percent:.0f}%"
            if snap.process_cpu_percent is not None
            else ""
        )
        + (f" | gpu {snap.gpu_util_percent:.0f}%" if snap.gpu_util_percent is not None else "")
    )


def _summary_record(snap: RuntimeSnapshot, rss_mb: float) -> dict[str, Any]:
    record = asdict(snap)
    record["state"] = snap.state.value
    record["rss_mb"] = rss_mb
    record["wall_time"] = time.time()
    return record


def run_headless(
    *,
    config: Path | None,
    source: str | None,
    overrides: Sequence[str],
    duration_s: float | None,
    summary_jsonl: Path | None,
    quiet: bool = False,
    out: TextIO = sys.stdout,
    forensics_out: Path | None = None,
) -> int:
    all_overrides = list(overrides)
    if source is not None:
        all_overrides.append(f"source.uri={json.dumps(source)}")  # JSON string = safe YAML scalar
    try:
        cfg = load_config(config, all_overrides)
        runtime = build_runtime(cfg)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    print(
        f"edgevision run: source={cfg.source.uri} mode={cfg.source.mode} "
        f"detector={cfg.detector.kind} config_sha256={cfg.sha256()[:12]}",
        file=out,
    )
    try:
        runtime.start()
    except ModelIntegrityError as exc:
        print(f"model integrity error: {exc}", file=sys.stderr)
        return EXIT_INTEGRITY
    except BackendUnavailableError as exc:
        print(f"backend unavailable: {exc}", file=sys.stderr)
        return EXIT_BACKEND
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except Exception as exc:
        print(f"start-up failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_FAILED

    code = _loop(runtime, duration_s, summary_jsonl, quiet, out)
    _forensics(runtime, forensics_out, out)
    return code


def _forensics(runtime: Runtime, path: Path | None, out: TextIO, top: int = 5) -> None:
    forensics = runtime.parts.forensics
    if forensics is None:
        return
    report = forensics.report(thumbnails=path is not None)
    if report["lines"]:
        print(f"slowest frames (of {report['frames_seen']}):", file=out)
        for line in report["lines"][:top]:
            print(f"  {line}", file=out)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(f"forensics written to {path}", file=out)


def _rss_mb(snap: RuntimeSnapshot, process: Any) -> float:
    return snap.rss_mb if snap.rss_mb is not None else float(process.memory_info().rss / _MB)


def _loop(
    runtime: Runtime, duration_s: float | None, summary_jsonl: Path | None, quiet: bool, out: TextIO
) -> int:
    stop = threading.Event()

    def on_signal(signum: int, _frame: FrameType | None) -> None:
        print(f"signal {signum}: stopping", file=out)
        stop.set()

    previous = {
        sig: signal.signal(sig, on_signal)
        for sig in (signal.SIGINT, signal.SIGTERM)
        if threading.current_thread() is threading.main_thread()
    }
    process = psutil.Process()
    log: TextIO | None = None
    if summary_jsonl is not None:
        summary_jsonl.parent.mkdir(parents=True, exist_ok=True)
        log = summary_jsonl.open("a", encoding="utf-8")
    started = time.monotonic()
    last_state: HealthState | None = None
    try:
        while not stop.is_set():
            ended = runtime.wait(timeout=1.0)
            snap = runtime.snapshot()
            rss_mb = _rss_mb(snap, process)
            if snap.state is not last_state:
                print(
                    f"state -> {snap.state.value}" + (f" ({snap.failure})" if snap.failure else ""),
                    file=out,
                )
                last_state = snap.state
            if not quiet:
                print(format_summary(snap, rss_mb), file=out, flush=True)
            if log is not None:
                log.write(json.dumps(_summary_record(snap, rss_mb)) + "\n")
                log.flush()
            if ended or (duration_s is not None and time.monotonic() - started >= duration_s):
                break
    finally:
        runtime.stop()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        final = runtime.snapshot()
        print(format_summary(final, process.memory_info().rss / _MB), file=out)
        print(
            f"final state: {final.state.value}" + (f" ({final.failure})" if final.failure else ""),
            file=out,
            flush=True,
        )
        if log is not None:
            log.write(json.dumps(_summary_record(final, process.memory_info().rss / _MB)) + "\n")
            log.close()
    return EXIT_FAILED if runtime.health.state is HealthState.FAILED else EXIT_OK
