"""Events to a JSON Lines file (plan §2.3). One JSON object per line, written in the background.

A failing disk never stops the pipeline: the event is dropped and counted in `stats()`.
"""

from __future__ import annotations

import json
from pathlib import Path

from edgevision.domain.events import Event
from edgevision.ports.interfaces import EventSink
from edgevision.telemetry.background_writer import BackgroundLineWriter, WriterStats


class JsonlEventSink:
    """`EventSink` appending ``Event.to_dict()`` as JSON lines."""

    def __init__(self, path: Path, max_buffer: int = 10_000) -> None:
        self._writer = BackgroundLineWriter(
            Path(path), max_buffered=max_buffer, name="events-jsonl"
        )

    @property
    def path(self) -> Path:
        return self._writer.path

    def emit(self, event: Event) -> None:
        try:
            line = json.dumps(event.to_dict(), ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):  # pragma: no cover - Event values are JSON scalars
            return
        self._writer.write_line(line)

    def stats(self) -> WriterStats:
        return self._writer.stats()

    def close(self) -> None:
        self._writer.close()


class FanOutEventSink:
    """Send each event to several sinks; one failing sink does not affect the others."""

    def __init__(self, *sinks: EventSink | None) -> None:
        self._sinks = [s for s in sinks if s is not None]

    def emit(self, event: Event) -> None:
        for sink in self._sinks:
            try:
                sink.emit(event)
            except Exception:
                continue
