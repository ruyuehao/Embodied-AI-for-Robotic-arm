"""
Event bus: a global asynchronous message channel backed by asyncio.Queue.

Connects the perception, decision and execution modules, decoupling their direct
dependencies. All event producers and consumers communicate through this bus.
"""

import asyncio
from typing import Optional, Callable, Awaitable
from .event_definitions import Event


class EventBus:
    """
    Global asynchronous event bus.

    Implements a producer-consumer pattern with asyncio.Queue:
    - Modules post events via publish()
    - Scheduler consumes events via consume()
    - stop() posts the _STOP sentinel; the consume loop should check it and exit
    """

    _STOP = object()  # Sentinel: stop signal

    def __init__(self, max_queue_size: int = 256):
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=max_queue_size)
        self._subscribers: list[Callable[[Event], Awaitable[None]]] = []
        self._stopped: bool = False

    async def publish(self, event: Event) -> None:
        """Post an event to the queue and notify all subscribers."""
        if self._stopped:
            return
        await self._queue.put(event)
        for callback in self._subscribers:
            await callback(event)

    async def consume(self) -> Optional[Event]:
        """Block until the next event arrives. Returns None when the bus is stopped."""
        item = await self._queue.get()
        if item is self._STOP:
            return None
        return item

    async def consume_nonblocking(self) -> Optional[Event]:
        """Get an event without blocking; returns None when the queue is empty."""
        try:
            item = self._queue.get_nowait()
            if item is self._STOP:
                return None
            return item
        except asyncio.QueueEmpty:
            return None

    def subscribe(self, callback: Callable[[Event], Awaitable[None]]) -> None:
        """Register an event callback."""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[Event], Awaitable[None]]) -> None:
        """Unregister an event callback."""
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def stop(self) -> None:
        """Stop the bus — post a sentinel to the queue."""
        self._stopped = True
        self._queue.put_nowait(self._STOP)

    @property
    def pending_count(self) -> int:
        """Number of events currently pending in the queue."""
        return self._queue.qsize()
