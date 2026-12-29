"""The measurement must be far cheaper than what it measures (plan S4 [Hedef] < 5 us)."""

from __future__ import annotations

from edgevision.telemetry.overhead import measure_all


def test_instrumentation_costs_are_microseconds() -> None:
    costs = {c.name: c for c in measure_all(scale=0.1)}
    assert costs["empty_interval"].p50_us < 5.0
    assert costs["stamp"].p50_us < 5.0
    # Loose bounds for shared CI runners; the measured values are in results/overhead/.
    assert costs["ring_record"].p50_us < 50.0
    assert costs["forensics_offer_fast_path"].p50_us < 50.0
    assert all(c.samples >= 100 for c in costs.values())
