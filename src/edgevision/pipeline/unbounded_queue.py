"""Unbounded FIFO with the `LatestSlot` interface -- for the H4 experiment only.

Hypothesis H4 (research report): with an unbounded queue the frame age grows without limit when
the source is faster than inference; with the capacity-1 slot it stays bounded. This class exists
so the experiment can swap one for the other behind ``pipeline.experiment_unbounded_queue``.
It is never used by default because it violates "no unbounded queues on the hot path"
(ADR-0002).
"""

from __future__ import annotations

import threading
from collections import deque

from edgevision.pipeline.latest_slot import SlotClosedError, SlotStats


class UnboundedQueue[T]:
    """FIFO: `put` never drops, `get` returns the oldest item (dropped count is always 0)."""

    def __init__(self, name: str = "unbounded") -> None:
        self.name = name
        self._cond = threading.Condition()
        self._items: deque[T] = deque()
        self._closed = False
        self._puts = 0
        self._gets = 0
        self._max_depth = 0

    def put(self, item: T) -> bool:
        with self._cond:
            if self._closed:
                raise SlotClosedError(f"{self.name} is closed")
            self._items.append(item)
            self._puts += 1
            self._max_depth = max(self._max_depth, len(self._items))
            self._cond.notify_all()
            return False

    def put_blocking(self, item: T, timeout: float | None = None) -> bool:
        del timeout  # never full
        self.put(item)
        return True

    def get(self, timeout: float | None = None) -> tuple[T, int] | None:
        with self._cond:
            self._cond.wait_for(lambda: bool(self._items) or self._closed, timeout)
            if not self._items:
                return None
            self._gets += 1
            return self._items.popleft(), 0

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    @property
    def depth(self) -> int:
        with self._cond:
            return len(self._items)

    @property
    def max_depth(self) -> int:
        with self._cond:
            return self._max_depth

    def stats(self) -> SlotStats:
        with self._cond:
            return SlotStats(
                puts=self._puts,
                gets=self._gets,
                drops=0,
                pending=bool(self._items),
                closed=self._closed,
            )
