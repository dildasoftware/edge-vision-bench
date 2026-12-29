"""CPU, memory and (optionally) GPU sampling at a fixed rate (plan §2.2, Sprint 4).

* CPU and memory come from psutil. ``process_cpu_percent`` follows psutil's convention: 100 means
  one fully busy logical core, so it can exceed 100 on a multi-core machine.
* GPU utilisation, memory and temperature come from NVML (``nvidia-ml-py``, imported as
  ``pynvml``), only in the GPU install. Without the package, without an NVIDIA driver, or when a
  call fails, the GPU fields stay ``None`` and `gpu_status` says why; the monitor never raises.
  The API names were checked against nvidia-ml-py 13.620.70 (Sprint 4).
* Samples go into a bounded ring; the thread is a daemon and stops with `stop()`.
"""

from __future__ import annotations

import importlib
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any

import psutil

from edgevision.core.clock import MonotonicClock
from edgevision.ports.interfaces import Clock

_MB = 1024 * 1024


@dataclass(frozen=True, slots=True)
class SystemSample:
    t_ns: int
    process_cpu_percent: float
    system_cpu_percent: float
    rss_mb: float
    threads: int
    system_memory_percent: float
    gpu_util_percent: float | None = None
    gpu_memory_used_mb: float | None = None
    gpu_memory_total_mb: float | None = None
    gpu_temperature_c: float | None = None


class _Nvml:
    """Thin wrapper so the monitor works with the real pynvml or a test double."""

    def __init__(self, module: Any, index: int) -> None:
        self._m = module
        module.nvmlInit()
        self._handle = module.nvmlDeviceGetHandleByIndex(index)
        name = module.nvmlDeviceGetName(self._handle)
        self.name = name.decode() if isinstance(name, bytes) else str(name)

    def read(self) -> tuple[float, float, float, float]:
        m, h = self._m, self._handle
        util = m.nvmlDeviceGetUtilizationRates(h)
        memory = m.nvmlDeviceGetMemoryInfo(h)
        temperature = m.nvmlDeviceGetTemperature(h, m.NVML_TEMPERATURE_GPU)
        return float(util.gpu), memory.used / _MB, memory.total / _MB, float(temperature)

    def close(self) -> None:
        try:
            self._m.nvmlShutdown()
        except Exception:
            return


class SystemMonitor:
    def __init__(
        self,
        interval_s: float = 1.0,
        *,
        use_nvml: bool = True,
        gpu_index: int = 0,
        capacity: int = 3600,
        clock: Clock | None = None,
        process: Any = None,
        psutil_module: Any = psutil,
        nvml_module: Any = None,
    ) -> None:
        if interval_s <= 0 or capacity <= 0:
            raise ValueError("interval_s and capacity must be positive")
        self._interval_s = interval_s
        self._clock: Clock = clock if clock is not None else MonotonicClock()
        self._psutil = psutil_module
        self._process = process if process is not None else psutil_module.Process()
        self._samples: deque[SystemSample] = deque(maxlen=capacity)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: _Nvml | None = None
        self.gpu_name: str | None = None
        self.gpu_status = "disabled"
        if use_nvml:
            self._init_nvml(nvml_module, gpu_index)
        # psutil's cpu_percent(None) measures since the previous call: prime both counters.
        self._process.cpu_percent(None)
        self._psutil.cpu_percent(None)

    def _init_nvml(self, module: Any, index: int) -> None:
        try:
            nvml = module if module is not None else importlib.import_module("pynvml")
        except ImportError:
            self.gpu_status = "nvidia-ml-py not installed"
            return
        try:
            self._nvml = _Nvml(nvml, index)
        except Exception as exc:
            self.gpu_status = f"NVML unavailable: {type(exc).__name__}: {exc}"
            return
        self.gpu_name = self._nvml.name
        self.gpu_status = "ok"

    # -- sampling -----------------------------------------------------------------------------

    def sample(self) -> SystemSample:
        """Take one sample now, store it and return it."""
        memory = self._process.memory_info()
        gpu: tuple[float | None, ...] = (None, None, None, None)
        if self._nvml is not None:
            try:
                gpu = self._nvml.read()
            except Exception as exc:
                self.gpu_status = f"NVML read failed: {type(exc).__name__}: {exc}"
        result = SystemSample(
            t_ns=self._clock.now_ns(),
            process_cpu_percent=float(self._process.cpu_percent(None)),
            system_cpu_percent=float(self._psutil.cpu_percent(None)),
            rss_mb=memory.rss / _MB,
            threads=int(self._process.num_threads()),
            system_memory_percent=float(self._psutil.virtual_memory().percent),
            gpu_util_percent=gpu[0],
            gpu_memory_used_mb=gpu[1],
            gpu_memory_total_mb=gpu[2],
            gpu_temperature_c=gpu[3],
        )
        with self._lock:
            self._samples.append(result)
        return result

    def latest(self) -> SystemSample | None:
        with self._lock:
            return self._samples[-1] if self._samples else None

    def samples(self) -> list[SystemSample]:
        with self._lock:
            return list(self._samples)

    # -- thread -------------------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("system monitor already started")
        self._thread = threading.Thread(target=self._run, name="system-monitor", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            try:
                self.sample()
            except Exception:
                continue

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        if self._nvml is not None:
            self._nvml.close()
            self._nvml = None
