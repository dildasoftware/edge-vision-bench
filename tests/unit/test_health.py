"""Health states and degradation levels (plan §2.2)."""

from __future__ import annotations

import json

from edgevision.domain.health import DegradationLevel, HealthState


def test_degradation_levels_are_ordered_integers() -> None:
    levels = list(DegradationLevel)
    assert levels == sorted(levels)
    assert [int(level) for level in levels] == [0, 1, 2, 3]
    assert DegradationLevel.L0 < DegradationLevel.L3


def test_health_states_serialise_as_lowercase_strings() -> None:
    assert json.dumps([state.value for state in HealthState]) == (
        '["starting", "running", "degraded", "reconnecting", "stopping", "stopped", "failed"]'
    )
    assert HealthState("running") is HealthState.RUNNING
