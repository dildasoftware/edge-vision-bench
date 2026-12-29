"""Environment manifest: every benchmark result carries the machine it came from (REQ-REP-001).

Collected without network access and without raising: a field that cannot be read is recorded
as ``None`` with the reason in ``notes``, never silently omitted. Host and user names are not
recorded.
"""

from __future__ import annotations

import contextlib
import importlib.metadata as metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import psutil

#: Keys a manifest must contain before any result may be written.
REQUIRED_KEYS = ("created_utc", "os", "python", "cpu", "memory", "packages", "onnxruntime", "git")
PACKAGES = (
    "edge-vision-bench",
    "onnxruntime",
    "onnxruntime-gpu",
    "numpy",
    "opencv-python-headless",
)
FLAG_PREFIXES = ("avx", "amx", "fma", "f16c", "sse4", "vnni")


def _run(cmd: list[str], timeout: float = 5.0) -> str | None:
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        done = subprocess.run(
            [exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _cpu(notes: list[str]) -> dict[str, Any]:
    info: dict[str, Any] = {
        "logical_cores": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
    }
    try:
        import cpuinfo

        data = cpuinfo.get_cpu_info()
        info["brand"] = data.get("brand_raw")
        flags = sorted(f for f in data.get("flags", []) if f.startswith(FLAG_PREFIXES))
        info["flags"] = flags
        info["vnni"] = any("vnni" in f for f in flags)
        info["avx512"] = any(f.startswith("avx512") for f in flags)
    except Exception as exc:
        notes.append(f"cpu flags unavailable: {type(exc).__name__}: {exc}")
        info.update({"brand": None, "flags": None, "vnni": None, "avx512": None})
    freq = psutil.cpu_freq()
    info["max_mhz"] = round(freq.max, 0) if freq and freq.max else None
    return info


def _gpu(notes: list[str]) -> list[dict[str, Any]]:
    query = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    if query is None:
        notes.append("nvidia-smi not available")
        return []
    gpus = []
    for line in query.splitlines():
        name, driver, memory = (part.strip() for part in line.split(","))
        gpus.append({"name": name, "driver": driver, "memory_mb": float(memory)})
    return gpus


def _git(root: Path) -> dict[str, Any]:
    commit = _run(["git", "-C", str(root), "rev-parse", "HEAD"])
    # Tracked changes only: earlier result folders are untracked and must not mark a run dirty.
    status = _run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"])
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def _container() -> dict[str, Any]:
    release = platform.release().lower()
    version = ""
    with contextlib.suppress(OSError):
        version = Path("/proc/version").read_text(encoding="utf-8").lower()
    return {
        "docker": Path("/.dockerenv").exists(),
        "wsl": "microsoft" in release or "microsoft" in version,
    }


def _power(notes: list[str]) -> dict[str, Any]:
    power: dict[str, Any] = {"on_ac": None, "windows_plan": None}
    try:
        battery = psutil.sensors_battery()
        power["on_ac"] = None if battery is None else bool(battery.power_plugged)
    except (AttributeError, NotImplementedError, OSError):
        notes.append("battery state unavailable")
    if sys.platform == "win32":
        power["windows_plan"] = _run(["powercfg", "/getactivescheme"])
    return power


def collect_manifest(repo_root: Path | None = None, **extra: Any) -> dict[str, Any]:
    notes: list[str] = []
    packages: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    try:
        import onnxruntime as ort

        ort_info: dict[str, Any] = {
            "version": ort.__version__,
            "providers": list(ort.get_available_providers()),
        }
    except ImportError as exc:
        ort_info = {"version": None, "providers": [], "error": str(exc)}
    manifest: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "cpu": _cpu(notes),
        "memory": {"total_gb": round(psutil.virtual_memory().total / 1024**3, 2)},
        "gpu": _gpu(notes),
        "packages": packages,
        "onnxruntime": ort_info,
        "git": _git(repo_root or Path.cwd()),
        "container": _container(),
        "power": _power(notes),
        "env": {
            k: os.environ[k]
            for k in ("OMP_NUM_THREADS", "OPENCV_FFMPEG_CAPTURE_OPTIONS")
            if k in os.environ
        },
        "notes": notes,
    }
    manifest.update(extra)
    return manifest


def missing_keys(manifest: dict[str, Any]) -> list[str]:
    return [key for key in REQUIRED_KEYS if manifest.get(key) in (None, {}, "")]


def dumps(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n"
