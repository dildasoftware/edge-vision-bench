"""System monitor with psutil and NVML replaced by test doubles (plan S4)."""

from __future__ import annotations

import importlib
import time
from types import SimpleNamespace
from typing import Any

import pytest

from edgevision.telemetry.system_monitor import SystemMonitor

MB = 1024 * 1024


class FakeProcess:
    def __init__(self) -> None:
        self.cpu_calls = 0

    def cpu_percent(self, interval: float | None) -> float:
        self.cpu_calls += 1
        return 150.0  # 1.5 logical cores busy

    def memory_info(self) -> SimpleNamespace:
        return SimpleNamespace(rss=200 * MB)

    def num_threads(self) -> int:
        return 9


class FakePsutil:
    def __init__(self) -> None:
        self.process = FakeProcess()

    def Process(self) -> FakeProcess:  # noqa: N802 - psutil's name
        return self.process

    def cpu_percent(self, interval: float | None) -> float:
        return 37.5

    def virtual_memory(self) -> SimpleNamespace:
        return SimpleNamespace(percent=61.0)


class FakeNvml:
    NVML_TEMPERATURE_GPU = 0

    def __init__(self, *, fail_init: bool = False, fail_read: bool = False) -> None:
        self.fail_init = fail_init
        self.fail_read = fail_read
        self.shutdowns = 0

    def nvmlInit(self) -> None:  # noqa: N802
        if self.fail_init:
            raise RuntimeError("NVML Shared Library Not Found")

    def nvmlDeviceGetHandleByIndex(self, index: int) -> int:  # noqa: N802
        return index

    def nvmlDeviceGetName(self, handle: int) -> bytes:  # noqa: N802
        return b"NVIDIA GeForce RTX 4050 Laptop GPU"

    def nvmlDeviceGetUtilizationRates(self, handle: int) -> SimpleNamespace:  # noqa: N802
        if self.fail_read:
            raise RuntimeError("GPU is lost")
        return SimpleNamespace(gpu=42, memory=10)

    def nvmlDeviceGetMemoryInfo(self, handle: int) -> SimpleNamespace:  # noqa: N802
        return SimpleNamespace(used=1024 * MB, total=6141 * MB, free=5117 * MB)

    def nvmlDeviceGetTemperature(self, handle: int, sensor: int) -> int:  # noqa: N802
        return 56

    def nvmlShutdown(self) -> None:  # noqa: N802
        self.shutdowns += 1


def monitor(**kwargs: Any) -> SystemMonitor:
    kwargs.setdefault("use_nvml", False)
    return SystemMonitor(0.01, psutil_module=FakePsutil(), **kwargs)


def test_cpu_and_memory_fields() -> None:
    sample = monitor().sample()
    assert sample.process_cpu_percent == 150.0
    assert sample.system_cpu_percent == 37.5
    assert sample.rss_mb == 200.0
    assert sample.threads == 9
    assert sample.system_memory_percent == 61.0
    assert sample.gpu_util_percent is None


def test_without_nvml_the_gpu_fields_stay_empty_and_nothing_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(name: str) -> Any:
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", missing)
    m = monitor(use_nvml=True)
    assert m.gpu_status == "nvidia-ml-py not installed"
    sample = m.sample()
    assert (sample.gpu_util_percent, sample.gpu_memory_used_mb, sample.gpu_temperature_c) == (
        None,
        None,
        None,
    )
    m.stop()


def test_nvml_present_but_no_driver() -> None:
    m = monitor(use_nvml=True, nvml_module=FakeNvml(fail_init=True))
    assert m.gpu_status.startswith("NVML unavailable")
    assert m.sample().gpu_util_percent is None


def test_gpu_fields_from_nvml_and_shutdown_on_stop() -> None:
    nvml = FakeNvml()
    m = monitor(use_nvml=True, nvml_module=nvml)
    assert m.gpu_status == "ok"
    assert m.gpu_name == "NVIDIA GeForce RTX 4050 Laptop GPU"
    sample = m.sample()
    assert sample.gpu_util_percent == 42.0
    assert sample.gpu_memory_used_mb == 1024.0
    assert sample.gpu_memory_total_mb == 6141.0
    assert sample.gpu_temperature_c == 56.0
    m.stop()
    assert nvml.shutdowns == 1


def test_a_failing_gpu_read_keeps_cpu_sampling() -> None:
    m = monitor(use_nvml=True, nvml_module=FakeNvml(fail_read=True))
    sample = m.sample()
    assert sample.rss_mb == 200.0
    assert sample.gpu_util_percent is None
    assert m.gpu_status.startswith("NVML read failed")


def test_thread_samples_periodically_into_a_bounded_ring() -> None:
    m = SystemMonitor(0.01, use_nvml=False, capacity=5, psutil_module=FakePsutil())
    assert m.latest() is None
    m.start()
    time.sleep(0.2)
    m.stop()
    samples = m.samples()
    assert len(samples) == 5
    assert m.latest() is samples[-1]
    assert [s.t_ns for s in samples] == sorted(s.t_ns for s in samples)
    with pytest.raises(RuntimeError, match="already started"):
        m.start()


def test_cpu_counters_are_primed_at_construction() -> None:
    fake = FakePsutil()
    SystemMonitor(1.0, use_nvml=False, psutil_module=fake)
    assert fake.process.cpu_calls == 1


def test_real_psutil_smoke() -> None:
    sample = SystemMonitor(1.0, use_nvml=False).sample()
    assert sample.rss_mb > 10
    assert sample.threads >= 1
    assert 0 <= sample.system_memory_percent <= 100


def test_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError, match="positive"):
        SystemMonitor(0, psutil_module=FakePsutil())
