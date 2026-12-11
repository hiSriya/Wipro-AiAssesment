"""Thread-to-async streaming bridge used by every local model adapter.

Input: blocking generators run in a worker thread.
Expected: items arrive in order; producer errors surface on the event loop;
setting the cancellation event stops the worker thread within one step even
while the consumer is waiting, and abandoning iteration also stops it.
"""

import asyncio
import threading
import time

import pytest

from src.common.threaded_stream import iterate_in_thread


def test_items_are_forwarded_in_order() -> None:
    async def run() -> list[int]:
        return [item async for item in iterate_in_thread(lambda stop: iter(range(50)), asyncio.Event(), maxsize=4)]

    assert asyncio.run(run()) == list(range(50))


def test_producer_error_is_raised_to_consumer() -> None:
    def produce(stop: threading.Event):
        yield 1
        raise ValueError("model failed")

    async def run() -> None:
        async for _ in iterate_in_thread(produce, asyncio.Event()):
            pass

    with pytest.raises(ValueError, match="model failed"):
        asyncio.run(run())


def test_cancel_stops_worker_thread_promptly() -> None:
    """A producer stuck between items (like model.generate mid-step) must see stop."""
    stopped = threading.Event()

    def produce(stop: threading.Event):
        try:
            yield "first"
            while not stop.is_set():
                time.sleep(0.005)  # one "decoding step"
        finally:
            stopped.set()

    async def run() -> float:
        cancel = asyncio.Event()
        received = []
        consumer = asyncio.create_task(_collect(iterate_in_thread(produce, cancel), received))
        while not received:
            await asyncio.sleep(0.001)
        cancelled_at = time.perf_counter()
        cancel.set()
        await asyncio.wait_for(consumer, 0.5)
        await asyncio.to_thread(stopped.wait, 0.5)
        return time.perf_counter() - cancelled_at

    assert asyncio.run(run()) < 0.1
    assert stopped.is_set()


def test_abandoning_iteration_stops_worker() -> None:
    stopped = threading.Event()

    def produce(stop: threading.Event):
        try:
            for index in range(1000):
                if stop.is_set():
                    return
                time.sleep(0.002)
                yield index
        finally:
            stopped.set()

    async def run() -> None:
        stream = iterate_in_thread(produce, asyncio.Event())
        async for item in stream:
            if item == 2:
                break
        await stream.aclose()

    asyncio.run(run())
    assert stopped.wait(0.5)


async def _collect(stream, sink: list) -> None:
    async for item in stream:
        sink.append(item)
