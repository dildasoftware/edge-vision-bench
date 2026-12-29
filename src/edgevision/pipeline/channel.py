"""The interface shared by `LatestSlot` and the H4-only `UnboundedQueue`."""

from __future__ import annotations

from typing import Protocol

from edgevision.pipeline.latest_slot import SlotStats


class Channel[T](Protocol):
    def put(self, item: T) -> bool: ...

    def put_blocking(self, item: T, timeout: float | None = None) -> bool: ...

    def get(self, timeout: float | None = None) -> tuple[T, int] | None: ...

    def close(self) -> None: ...

    @property
    def closed(self) -> bool: ...

    def stats(self) -> SlotStats: ...
