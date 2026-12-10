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

