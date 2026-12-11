"""Bounded asynchronous event queues with explicit shutdown."""

from __future__ import annotations

import asyncio
from typing import Generic, TypeVar


T = TypeVar("T")


class QueueClosed(Exception):
    """Raised when a consumer reads from a closed queue."""


class BoundedEventQueue(Generic[T]):
    def __init__(self, maxsize: int) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive")
        self._queue: asyncio.Queue[T | None] = asyncio.Queue(maxsize=maxsize)
        self._closed = False

    def __len__(self) -> int:
        return self._queue.qsize()

    @property
    def maxsize(self) -> int:
        return self._queue.maxsize

    async def put(self, item: T) -> None:
        if self._closed:
            raise QueueClosed
        await self._queue.put(item)

    def put_nowait(self, item: T) -> None:
        if self._closed:
            raise QueueClosed
        self._queue.put_nowait(item)

    def get_nowait(self) -> T:
        item = self._queue.get_nowait()
        self._queue.task_done()
        if item is None:
            raise QueueClosed
        return item

    async def get(self) -> T:
        item = await self._queue.get()
        if item is None:
            self._queue.task_done()
            raise QueueClosed
        return item

    def task_done(self) -> None:
        self._queue.task_done()

    async def join(self) -> None:
        await self._queue.join()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._queue.full():
                self._queue.get_nowait()
                self._queue.task_done()
            self._queue.put_nowait(None)

    @property
    def closed(self) -> bool:
        return self._closed



async def put_unless_cancelled(queue: asyncio.Queue[T], item: T, cancel: asyncio.Event) -> bool:
    """Put ``item`` with backpressure, giving up as soon as ``cancel`` is set.

    Returns True when the item was queued. A full queue never blocks a
    cancelled pipeline, which is what lets barge-in unwind producers promptly.
    """
    if cancel.is_set():
        return False
    if not queue.full():
        queue.put_nowait(item)
        return True
    putter = asyncio.ensure_future(queue.put(item))
    waiter = asyncio.ensure_future(cancel.wait())
    try:
        await asyncio.wait({putter, waiter}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        waiter.cancel()
        if not putter.done():
            putter.cancel()
    return putter.done() and not putter.cancelled()


async def get_unless_cancelled(queue: asyncio.Queue[T], cancel: asyncio.Event) -> tuple[bool, T | None]:
    """Return ``(True, item)``, or ``(False, None)`` once ``cancel`` is set."""
    if cancel.is_set():
        return False, None
    if not queue.empty():
        return True, queue.get_nowait()
    getter = asyncio.ensure_future(queue.get())
    waiter = asyncio.ensure_future(cancel.wait())
    try:
        await asyncio.wait({getter, waiter}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        # Also runs when the caller itself is cancelled: never leave a
        # pending queue.get() behind, or it would silently steal a later item.
        waiter.cancel()
        if not getter.done():
            getter.cancel()
    if getter.done() and not getter.cancelled():
        item = getter.result()
        if cancel.is_set():
            return False, None
        return True, item
    return False, None
