"""Append text lines to a file from a background thread, without ever blocking the caller.

Used by the CSV trace writer and the JSONL event sink. The hot path only formats a line and does
``put_nowait`` on a bounded queue; when the queue is full the line is dropped and counted. Write
errors (read-only directory, full disk) are counted too and never raised into the pipeline
(plan §2.2, failure table: event log not writable).
"""

from __future__ import annotations

import contextlib
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

_STOP = object()


@dataclass(frozen=True, slots=True)
class WriterStats:
    accepted: int
    written: int
    dropped: int
    write_errors: int
    last_error: str | None


class BackgroundLineWriter:
    """Bounded, non-blocking line writer. Call `close()` to flush and stop the thread."""

    def __init__(
        self,
        path: Path,
        *,
        header: str | None = None,
        max_buffered: int = 10_000,
        flush_every: int = 256,
        name: str = "line-writer",
    ) -> None:
        if max_buffered <= 0 or flush_every <= 0:
            raise ValueError("max_buffered and flush_every must be positive")
        self.path = Path(path)
        self._header = header
        self._flush_every = flush_every
        self._queue: queue.Queue[object] = queue.Queue(maxsize=max_buffered)
        self._lock = threading.Lock()
        self._accepted = 0
        self._written = 0
        self._dropped = 0
        self._write_errors = 0
        self._last_error: str | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def write_line(self, line: str) -> None:
        """Queue one line (without trailing newline). Never blocks, never raises."""
        with self._lock:
            if self._closed:
                self._dropped += 1
                return
        try:
            self._queue.put_nowait(line)
        except queue.Full:
            with self._lock:
                self._dropped += 1
            return
        with self._lock:
            self._accepted += 1

    def stats(self) -> WriterStats:
        with self._lock:
            return WriterStats(
                self._accepted, self._written, self._dropped, self._write_errors, self._last_error
            )

    def close(self, timeout: float = 5.0) -> None:
        """Write everything still queued, close the file and stop the thread."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        with contextlib.suppress(queue.Full):
            self._queue.put(_STOP, timeout=timeout)
        self._thread.join(timeout)

    # -- writer thread ------------------------------------------------------------------------

    def _error(self, exc: BaseException) -> None:
        with self._lock:
            self._write_errors += 1
            self._last_error = f"{type(exc).__name__}: {exc}"

    def _open(self) -> TextIO | None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fresh = not self.path.exists() or self.path.stat().st_size == 0
            handle = self.path.open("a", encoding="utf-8", newline="\n")
            if self._header is not None and fresh:
                handle.write(self._header + "\n")
            return handle
        except OSError as exc:
            self._error(exc)
            return None

    def _run(self) -> None:
        handle = self._open()
        pending = 0
        while True:
            item = self._queue.get()
            if item is _STOP:
                break
            if handle is None:
                with self._lock:
                    self._dropped += 1
                continue
            try:
                handle.write(f"{item}\n")
                pending += 1
                if pending >= self._flush_every or self._queue.empty():
                    handle.flush()
                    pending = 0
            except OSError as exc:
                self._error(exc)
                with self._lock:
                    self._dropped += 1
                continue
            with self._lock:
                self._written += 1
        if handle is not None:
            try:
                handle.close()
            except OSError as exc:  # pragma: no cover - close rarely fails after flush
                self._error(exc)
