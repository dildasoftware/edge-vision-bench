"""Health states and degradation levels (plan §2.2)."""

from __future__ import annotations

from enum import IntEnum, StrEnum


class HealthState(StrEnum):
    """Pipeline health; transitions follow the state machine in plan §2.2."""

    STARTING = "starting"
    RUNNING = "running"
    DEGRADED = "degraded"
    RECONNECTING = "reconnecting"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class DegradationLevel(IntEnum):
    """Graceful-degradation ladder; at most one step changes per controller tick."""

    L0 = 0  # normal operation
    L1 = 1  # UI encoding throttled
    L2 = 2  # switch to the pre-loaded INT8 session
    L3 = 3  # inference on every second frame, tracker prediction in between
