"""LoadMeter: CPU used by other programs during a benchmark run."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from edgevision.bench.load import LoadMeter


def _spin(seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def test_own_work_is_not_counted_as_other_load() -> None:
    with LoadMeter() as meter:
        _spin(0.6)
    assert meter.other_load is not None
    assert meter.other_load < 0.35  # our own busy loop must not show up as "other"


@pytest.mark.slow
def test_another_process_shows_up_as_other_load() -> None:
    busy = "import time\nend = time.perf_counter() + 2.5\nwhile time.perf_counter() < end: pass"
    worker = subprocess.Popen([sys.executable, "-c", busy])
    time.sleep(0.5)
    with LoadMeter() as meter:
        time.sleep(1.5)
    worker.wait(timeout=10)
    cpus = os.cpu_count() or 1
    assert meter.other_load is not None
    assert meter.other_load > 0.6 / cpus  # one fully busy foreign core out of `cpus`
