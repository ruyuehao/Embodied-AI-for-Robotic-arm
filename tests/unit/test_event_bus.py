"""
测试 EventBus — 异步事件总线。

验证：
- publish / consume 基本流程
- 订阅者回调
- 非阻塞 consume
- 队列满时的背压行为 (Case 2.1.3)
"""

import asyncio
import pytest
from src.core.event_bus import EventBus
from src.core.event_definitions import Event, UserCommandEvent, EventType


class TestEventBus:
    """EventBus 单元测试"""

    @pytest.fixture
    def bus(self) -> EventBus:
        return EventBus(max_queue_size=256)

    # ---- 基本 publish / consume ----

    @pytest.mark.asyncio
    async def test_publish_and_consume_single(self, bus: EventBus):
        """发布一个事件，消费端应收到同一个事件。"""
        event = UserCommandEvent(text="test")

        await bus.publish(event)
        received = await bus.consume()

        assert received is event
        assert received.type == EventType.USER_COMMAND
        assert received.text == "test"

    @pytest.mark.asyncio
    async def test_publish_and_consume_multiple_ordered(self, bus: EventBus):
        """多个事件应按发布顺序被消费。"""
        events = [
            UserCommandEvent(text=f"cmd_{i}")
            for i in range(10)
        ]

        for e in events:
            await bus.publish(e)

        received = []
        for _ in range(10):
            received.append(await bus.consume())

        for i, r in enumerate(received):
            assert r.text == f"cmd_{i}"

    @pytest.mark.asyncio
    async def test_consume_blocks_when_empty(self, bus: EventBus):
        """队列为空时 consume 应阻塞直到有事件。"""
        async def delayed_publish():
            await asyncio.sleep(0.05)
            await bus.publish(UserCommandEvent(text="late"))

        task = asyncio.create_task(delayed_publish())
        received = await bus.consume()

        assert received.text == "late"
        await task

    # ---- 订阅者回调 ----

    @pytest.mark.asyncio
    async def test_subscriber_receives_event(self, bus: EventBus):
        """订阅者回调应在 publish 时被调用。"""
        received: list[Event] = []

        async def callback(event: Event):
            received.append(event)

        bus.subscribe(callback)
        event = UserCommandEvent(text="hello")
        await bus.publish(event)

        assert len(received) == 1
        assert received[0] is event

    @pytest.mark.asyncio
    async def test_unsubscribed_callback_not_invoked(self, bus: EventBus):
        """取消订阅后回调不应再被调用。"""
        received: list[Event] = []

        async def callback(event: Event):
            received.append(event)

        bus.subscribe(callback)
        bus.unsubscribe(callback)
        await bus.publish(UserCommandEvent(text="should not see"))

        assert len(received) == 0

    @pytest.mark.asyncio
    async def test_multiple_subscribers_all_receive(self, bus: EventBus):
        """多个订阅者都应收到事件。"""
        counts = {"a": 0, "b": 0, "c": 0}

        async def make_cb(name: str):
            async def cb(event: Event):
                counts[name] += 1
            return cb

        for name in counts:
            bus.subscribe(await make_cb(name))

        await bus.publish(UserCommandEvent(text="multi"))

        assert counts == {"a": 1, "b": 1, "c": 1}

    # ---- 非阻塞 consume ----

    @pytest.mark.asyncio
    async def test_consume_nonblocking_returns_none_when_empty(
        self, bus: EventBus,
    ):
        """队列为空时非阻塞 consume 应返回 None。"""
        result = await bus.consume_nonblocking()
        assert result is None

    @pytest.mark.asyncio
    async def test_consume_nonblocking_returns_event(self, bus: EventBus):
        """队列有事件时非阻塞 consume 应立即返回。"""
        await bus.publish(UserCommandEvent(text="instant"))
        result = await bus.consume_nonblocking()
        assert result is not None
        assert result.text == "instant"

    # ---- 队列容量与背压 (Case 2.1.3) ----

    @pytest.mark.asyncio
    async def test_pending_count_tracks_queue_size(self, bus: EventBus):
        """pending_count 应准确反映队列中待处理事件数。"""
        assert bus.pending_count == 0

        await bus.publish(UserCommandEvent(text="a"))
        assert bus.pending_count == 1

        await bus.publish(UserCommandEvent(text="b"))
        assert bus.pending_count == 2

        await bus.consume()
        assert bus.pending_count == 1

    @pytest.mark.asyncio
    async def test_queue_full_blocks_producer(self, bus: EventBus):
        """
        当队列满时，生产者应被阻塞（asyncio.Queue 的默认行为）。

        使用 max_queue_size=2 的小队列验证背压。
        """
        small_bus = EventBus(max_queue_size=2)

        await small_bus.publish(UserCommandEvent(text="1"))
        await small_bus.publish(UserCommandEvent(text="2"))

        # 第三个 publish 应该阻塞（队列满）
        # 使用超时机制验证
        async def try_publish():
            await small_bus.publish(UserCommandEvent(text="3"))

        task = asyncio.create_task(try_publish())

        # 短暂等待后 publish 不应完成
        await asyncio.sleep(0.05)
        assert not task.done()

        # 消费一个事件后 publish 应完成
        await small_bus.consume()
        await asyncio.sleep(0.05)
        assert task.done()

    # ---- 错误路径 ----

    @pytest.mark.asyncio
    async def test_publish_to_unsubscribed_does_not_crash(self, bus: EventBus):
        """所有订阅者取消后 publish 不应崩溃。"""
        received: list[Event] = []

        async def cb(e: Event):
            received.append(e)

        bus.subscribe(cb)
        bus.unsubscribe(cb)
        # 无人订阅时 publish 应正常完成
        await bus.publish(UserCommandEvent(text="orphan"))
        await bus.publish(UserCommandEvent(text="orphan2"))
        assert len(received) == 0

    @pytest.mark.asyncio
    async def test_consume_nonblocking_after_full_queue(
        self, bus: EventBus,
    ):
        """消费后队列数正确减少，非阻塞读取后计数为 0。"""
        await bus.publish(UserCommandEvent(text="a"))
        await bus.consume()
        result = await bus.consume_nonblocking()
        assert result is None
        assert bus.pending_count == 0

    @pytest.mark.asyncio
    async def test_multiple_consumers_share_queue(self, bus: EventBus):
        """多个消费者应竞争同一队列，每个事件只被消费一次。"""
        await bus.publish(UserCommandEvent(text="only_one"))

        # 第一个消费者拿到事件
        e1 = await bus.consume()
        assert e1.text == "only_one"

        # 第二个消费者阻塞（队列已空）
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(bus.consume(), timeout=0.05)
