"""Event invariants (plan §2.1)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from edgevision.domain.events import Event, EventKind


def test_event_is_json_serialisable_and_data_is_frozen() -> None:
    event = Event(EventKind.ZONE_ENTER, t_ns=123, frame_id=4, data={"zone": "gate", "track": 9})
    assert json.loads(json.dumps(event.to_dict())) == {
        "kind": "zone_enter",
        "t_ns": 123,
        "frame_id": 4,
        "data": {"zone": "gate", "track": 9},
    }
    with pytest.raises(TypeError):
        event.data["zone"] = "other"  # type: ignore[index]


def test_event_copies_its_data() -> None:
    data: dict[str, Any] = {"reason": "timeout"}
    event = Event(EventKind.SOURCE_LOST, t_ns=1, data=data)
    data["reason"] = "changed"
    assert event.data["reason"] == "timeout"


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"kind": "zone_enter", "t_ns": 1}, TypeError),
        ({"kind": EventKind.ZONE_EXIT, "t_ns": 0}, ValueError),
        ({"kind": EventKind.ZONE_EXIT, "t_ns": 1, "frame_id": -1}, ValueError),
        ({"kind": EventKind.ZONE_EXIT, "t_ns": 1, "data": {"x": [1, 2]}}, TypeError),
        ({"kind": EventKind.ZONE_EXIT, "t_ns": 1, "data": {3: "x"}}, TypeError),
    ],
)
def test_invalid_events_are_rejected(kwargs: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        Event(**kwargs)
