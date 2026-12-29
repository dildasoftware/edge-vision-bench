"""Capacity-1 mailbox between pipeline stages (plan §2.2; ADR-0002).

Live mode uses `put`: a new item replaces an unconsumed one and the drop is counted, so latency
stays bounded when the producer is faster than the consumer. Offline mode uses `put_blocking`:
the producer waits until the consumer has taken the previous item, so nothing is dropped.

Invariant (checked by tests): ``puts == gets + drops + (1 if an item is pending else 0)``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import cast


class SlotClosedError(RuntimeError):
    """Raised when putting into a closed slot."""


@dataclass(frozen=True, slots=True)
class SlotStats:
    puts: int
    gets: int
    drops: int
    pending: bool
    closed: bool


class LatestSlot[T]:
    """Thread-safe single-item slot that always hands out the newest item."""

    def __init__(self, name: str = "slot") -> None:
        self.name = name
        self._cond = threading.Condition()
        self._item: T | None = None
        self._pending = False
        self._closed = False
        self._puts = 0
        self._gets = 0
        self._drops = 0
        self._dropped_since_get = 0

    def put(self, item: T) -> bool:
        """Store `item`, replacing an unconsumed one. Returns True if an item was dropped."""
        with self._cond:
            if self._closed:
                raise SlotClosedError(f"{self.name} is closed")
            replaced = self._pending
            if replaced:
                self._drops += 1
                self._dropped_since_get += 1
            self._item = item
            self._pending = True
            self._puts += 1
            self._cond.notify_all()
            return replaced

    def put_blocking(self, item: T, timeout: float | None = None) -> bool:
        """Wait until the slot is empty, then store `item`. Returns False on timeout."""
        with self._cond:
            ready = self._cond.wait_for(lambda: not self._pending or self._closed, timeout)
            if self._closed:
                raise SlotClosedError(f"{self.name} is closed")
            if not ready:
                return False
            self._item = item
            self._pending = True
            self._puts += 1
            self._cond.notify_all()
            return True

    def get(self, timeout: float | None = None) -> tuple[T, int] | None:
        """Take the newest item and the number of items dropped since the previous `get`.

        Returns None on timeout, or when the slot is closed and empty. A pending item is still
        handed out after `close()` so shutdown can drain the pipeline.
        """
        with self._cond:
            self._cond.wait_for(lambda: self._pending or self._closed, timeout)
            if not self._pending:
                return None
            # `_pending` (not `_item is not None`) says whether an item is stored.
            item = cast("T", self._item)
            self._item = None
            self._pending = False
            self._gets += 1
            dropped = self._dropped_since_get
            self._dropped_since_get = 0
            self._cond.notify_all()
            return item, dropped

    def close(self) -> None:
        """Close the slot and wake every waiting thread."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed

    def stats(self) -> SlotStats:
        with self._cond:
            return SlotStats(
                puts=self._puts,
                gets=self._gets,
                drops=self._drops,
                pending=self._pending,
                closed=self._closed,
            )
