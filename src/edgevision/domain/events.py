"""Pipeline events (plan §2.1). Events are immutable and JSON-serialisable."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

EventValue = str | int | float | bool


class EventKind(StrEnum):
    """Closed list of event kinds; adding one requires an ADR."""

    ZONE_ENTER = "zone_enter"
    ZONE_EXIT = "zone_exit"
    SOURCE_LOST = "source_lost"
    SOURCE_RECOVERED = "source_recovered"
    BACKEND_FALLBACK = "backend_fallback"
    DEGRADATION_CHANGED = "degradation_changed"
    BUDGET_BREACH = "budget_breach"
    WORKER_RESTARTED = "worker_restarted"


@dataclass(frozen=True, slots=True)
class Event:
    """Something that happened in the pipeline, stamped with the monotonic clock."""

    kind: EventKind
    t_ns: int
    frame_id: int | None = None
    data: Mapping[str, EventValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EventKind):
            raise TypeError(f"kind must be an EventKind, got {type(self.kind).__name__}")
        if self.t_ns <= 0:
            raise ValueError(f"t_ns must be positive, got {self.t_ns}")
        if self.frame_id is not None and self.frame_id < 0:
            raise ValueError(f"frame_id must be non-negative, got {self.frame_id}")
        frozen: dict[str, EventValue] = {}
        for key, value in self.data.items():
            if not isinstance(key, str):
                raise TypeError(f"data keys must be str, got {type(key).__name__}")
            if not isinstance(value, str | int | float | bool):
                raise TypeError(f"data[{key!r}] must be str, int, float or bool")
            frozen[key] = value
        object.__setattr__(self, "data", MappingProxyType(frozen))

    def to_dict(self) -> dict[str, object]:
        """Return a plain dict suitable for `json.dumps`."""
        return {
            "kind": self.kind.value,
            "t_ns": self.t_ns,
            "frame_id": self.frame_id,
            "data": dict(self.data),
        }
