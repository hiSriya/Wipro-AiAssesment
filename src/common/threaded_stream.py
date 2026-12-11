"""Run a blocking iterator in a worker thread and consume it asynchronously.

Model libraries (``transformers.generate``, Kokoro) are synchronous. Running
them with ``asyncio.to_thread`` makes them impossible to stop: the coroutine
can be cancelled but the thread keeps computing until the model finishes.

``iterate_in_thread`` instead hands the producer a ``threading.Event`` that is
set the moment the consumer's asyncio cancellation event fires (or the
consumer stops iterating). Producers check it between steps - for
transformers through a ``StoppingCriteria`` - so barge-in stops compute within
one generation step. Items cross back to the event loop over a bounded queue.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from typing import TypeVar

from src.common.event_bus import get_unless_cancelled


T = TypeVar("T")
Producer = Callable[[threading.Event], Iterator[T]]


class _End:
    pass


class _Failure:
    def __init__(self, error: BaseException) -> None:
        self.error = error


_END = _End()


async def iterate_in_thread(
    produce: Producer[T],
    cancel: asyncio.Event,
    *,
    maxsize: int = 32,
    name: str = "model-worker",
) -> AsyncIterator[T]:
    """Yield items from ``produce(stop)`` running in a daemon thread."""
    if maxsize <= 0:
        raise ValueError("maxsize must be positive")
    loop = asyncio.get_running_loop()
    # The semaphore bounds items in flight (backpressure on the producer);
    # handing items over with call_soon_threadsafe avoids creating coroutines
    # in the worker thread that could be stranded if the loop shuts down.
    queue: asyncio.Queue[object] = asyncio.Queue()
    slots = threading.Semaphore(maxsize)
    stop = threading.Event()

    def forward(item: object, *, control: bool = False) -> bool:
        if not control:
            while not slots.acquire(timeout=0.05):
                if stop.is_set():
                    return False
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:  # event loop already closed
            return False
        return True

    def worker() -> None:
        iterator = produce(stop)
        try:
            for item in iterator:
                if stop.is_set() or not forward(item):
                    return
        except BaseException as error:  # noqa: BLE001 - re-raised on the loop
            forward(_Failure(error), control=True)
            return
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()
        forward(_END, control=True)

    async def propagate_cancel() -> None:
        await cancel.wait()
        stop.set()

    watcher = asyncio.ensure_future(propagate_cancel())
    thread = threading.Thread(target=worker, name=name, daemon=True)
    thread.start()
    try:
        while True:
            received, item = await get_unless_cancelled(queue, cancel)
            if not received or isinstance(item, _End):
                return
            if isinstance(item, _Failure):
                raise item.error
            slots.release()
            yield item  # type: ignore[misc]
    finally:
        stop.set()
        watcher.cancel()
