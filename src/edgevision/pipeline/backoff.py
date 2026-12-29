"""Exponential backoff for reconnects (plan §2.2: 0.5 s -> 8 s cap, ±20 % jitter)."""

from __future__ import annotations

import random


class ExponentialBackoff:
    """Delay sequence base, base*factor, base*factor**2, ... capped at `cap_s`.

    Jitter multiplies each capped delay by a factor drawn uniformly from
    [1 - jitter, 1 + jitter], so a jittered delay may exceed `cap_s` by at most `jitter`.
    """

    def __init__(
        self,
        base_s: float = 0.5,
        cap_s: float = 8.0,
        factor: float = 2.0,
        jitter: float = 0.2,
        rng: random.Random | None = None,
    ) -> None:
        if base_s <= 0 or cap_s < base_s:
            raise ValueError("require 0 < base_s <= cap_s")
        if factor < 1:
            raise ValueError("factor must be >= 1")
        if not 0 <= jitter < 1:
            raise ValueError("jitter must be in [0, 1)")
        self.base_s = base_s
        self.cap_s = cap_s
        self.factor = factor
        self.jitter = jitter
        self._rng = rng if rng is not None else random.Random()
        self._attempt = 0

    @property
    def attempt(self) -> int:
        """Number of delays handed out since the last reset."""
        return self._attempt

    def next_delay(self) -> float:
        """Return the next delay in seconds and advance the attempt counter."""
        delay = min(self.cap_s, self.base_s * self.factor**self._attempt)
        self._attempt += 1
        if self.jitter:
            delay *= 1.0 + self._rng.uniform(-self.jitter, self.jitter)
        return delay

    def reset(self) -> None:
        """Start again from `base_s` (called after a successful reconnect)."""
        self._attempt = 0
