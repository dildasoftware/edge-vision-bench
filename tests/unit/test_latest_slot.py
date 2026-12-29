"""LatestSlot behaviour and Sprint 1 acceptance criteria (plan §3, Sprint 1)."""

from __future__ import annotations

import threading
import time

import pytest

from edgevision.pipeline.latest_slot import LatestSlot, SlotClosedError


def test_put_reports_replacement_and_get_reports_drops() -> None:
    slot: LatestSlot[int] = LatestSlot()
    assert slot.put(1) is False
    assert slot.put(2) is True
    assert slot.put(3) is True
    assert slot.get(timeout=0) == (3, 2)
    stats = slot.stats()
    assert (stats.puts, stats.gets, stats.drops, stats.pending) == (3, 1, 2, False)


def test_get_times_out_when_empty() -> None:
    slot: LatestSlot[int] = LatestSlot()
    started = time.perf_counter()
    assert slot.get(timeout=0.05) is None
    assert time.perf_counter() - started >= 0.04


def test_put_blocking_waits_for_consumer_and_times_out() -> None:
    slot: LatestSlot[str] = LatestSlot()
    assert slot.put_blocking("a", timeout=0.1) is True
    assert slot.put_blocking("b", timeout=0.05) is False  # "a" not consumed yet

    def consume_later() -> None:
        time.sleep(0.05)
        slot.get(timeout=1)

    consumer = threading.Thread(target=consume_later)
    consumer.start()
    assert slot.put_blocking("c", timeout=1.0) is True
    consumer.join()
    assert slot.get(timeout=0) == ("c", 0)
    assert slot.stats().drops == 0


def test_none_is_a_valid_item() -> None:
    slot: LatestSlot[int | None] = LatestSlot()
    slot.put(None)
    assert slot.get(timeout=0) == (None, 0)


def test_put_after_close_raises() -> None:
    slot: LatestSlot[int] = LatestSlot()
    slot.close()
    with pytest.raises(SlotClosedError):
        slot.put(1)
    with pytest.raises(SlotClosedError):
        slot.put_blocking(1, timeout=0)


def test_pending_item_is_drained_after_close() -> None:
    slot: LatestSlot[int] = LatestSlot()
    slot.put(7)
    slot.close()
    assert slot.get(timeout=0) == (7, 0)
    assert slot.get(timeout=0) is None
    assert slot.closed


def test_close_wakes_all_blocked_threads_within_100ms() -> None:
    slot: LatestSlot[int] = LatestSlot()
    results: list[object] = []

    def wait_forever() -> None:
        results.append(slot.get(timeout=None))

    threads = [threading.Thread(target=wait_forever) for _ in range(4)]
    for thread in threads:
        thread.start()
    time.sleep(0.05)  # let them block
    started = time.perf_counter()
    slot.close()
    for thread in threads:
        thread.join(timeout=0.1)
    elapsed = time.perf_counter() - started
    assert not any(thread.is_alive() for thread in threads)
    assert elapsed < 0.1
    assert results == [None] * 4


def test_stress_fast_producer_slow_consumer_keeps_newest_and_counts_drops() -> None:
    """Producer ~1000 Hz, consumer ~100 Hz for 2 s (plan §3, Sprint 1 acceptance)."""
    slot: LatestSlot[int] = LatestSlot()
    stop = threading.Event()
    received: list[tuple[int, int]] = []

    def produce() -> None:
        value = 0
        while not stop.is_set():
            slot.put(value)
            value += 1
            time.sleep(0.001)

    def consume() -> None:
        while not stop.is_set():
            item = slot.get(timeout=0.05)
            if item is not None:
                received.append(item)
            time.sleep(0.01)

    producer = threading.Thread(target=produce)
    consumer = threading.Thread(target=consume)
    producer.start()
    consumer.start()
    time.sleep(2.0)
    stop.set()
    producer.join()
    consumer.join()
    slot.close()
    leftover = slot.get(timeout=0)
    if leftover is not None:
        received.append(leftover)

    # About 200 items at 100 Hz; allow +-15 % for scheduler jitter.
    assert 170 <= len(received) <= 230, len(received)

    # Every item handed out is newer than the previous one, and the gap equals the drop count.
    previous = -1
    for value, dropped in received:
        assert value > previous
        assert dropped == value - previous - 1
        previous = value

    stats = slot.stats()
    assert stats.puts == stats.gets + stats.drops
    assert not stats.pending
