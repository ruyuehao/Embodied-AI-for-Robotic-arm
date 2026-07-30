"""
事件总线：基于 asyncio.Queue 的全局异步消息通道。

连接感知、决策与执行模块，解耦各组件的直接依赖。
所有事件生产者和消费者通过此总线通信。
"""

import asyncio
from typing import Optional, Callable, Awaitable
from .event_definitions import Event


class EventBus:
    """
    全局异步事件总线。

    使用 asyncio.Queue 实现生产者-消费者模式：
    - 各模块通过 publish() 投递事件
    - Scheduler 通过 consume() 消费事件
    - stop() 投递 _STOP 哨兵，消费循环应检查并退出
    """

    _STOP = object()  # 哨兵：停止信号

    def __init__(self, max_queue_size: int = 256):
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=max_queue_size)
        self._subscribers: list[Callable[[Event], Awaitable[None]]] = []
        self._stopped: bool = False

    async def publish(self, event: Event) -> None:
        """将事件投递到队列，并通知所有订阅者。"""
        if self._stopped:
            return
        await self._queue.put(event)
        for callback in self._subscribers:
            await callback(event)

    async def consume(self) -> Optional[Event]:
        """阻塞等待下一个事件。返回 None 表示总线已停止。"""
        item = await self._queue.get()
        if item is self._STOP:
            return None
        return item

    async def consume_nonblocking(self) -> Optional[Event]:
        """非阻塞获取事件，队列为空时返回 None。"""
        try:
            item = self._queue.get_nowait()
            if item is self._STOP:
                return None
            return item
        except asyncio.QueueEmpty:
            return None

    def subscribe(self, callback: Callable[[Event], Awaitable[None]]) -> None:
        """注册事件回调。"""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[Event], Awaitable[None]]) -> None:
        """取消注册事件回调。"""
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def stop(self) -> None:
        """停止总线 — 投递哨兵到队列。"""
        self._stopped = True
        self._queue.put_nowait(self._STOP)

    @property
    def pending_count(self) -> int:
        """当前队列中待处理的事件数。"""
        return self._queue.qsize()
