"""
AgentScheduler：状态机调度器。

管理系统在 IDLE / PLANNING / ACTING 之间的状态转换，
协调 LLM 热备激活、视觉快照流程和 VLA 执行。
"""

import asyncio
from enum import Enum
from typing import Optional
import time

from .event_bus import EventBus
from .event_definitions import (
    Event, EventType, UserCommandEvent, CollisionEvent,
    VisualSnapshotRequestEvent, SafetyViolationEvent,
)

from ..brain.prompts import (
    SYSTEM_PROMPT, build_text_prompt, build_visual_prompt, extract_instruction,
)


class SchedulerState(Enum):
    """调度器状态"""
    IDLE = "idle"                   # 待机：LLM 热备，VLA 维持姿态
    PLANNING = "planning"           # 规划中：LLM 推理进行中
    ACTING = "acting"               # 执行中：VLA 控制机器人


class AgentScheduler:
    """
    双速调度器。

    核心职责：
    1. 监听 EventBus，根据事件类型决定状态转换
    2. 管理 LLM 热备生命周期（激活 → 推理 → 释放 KV Cache）
    3. 协调视觉快照请求的整个流程
    """

    def __init__(self, event_bus: EventBus):
        self._event_bus = event_bus
        self._state = SchedulerState.IDLE
        self._consecutive_anomalies: int = 0
        self._max_anomalies_before_snapshot: int = 3
        self._last_snapshot_time: float = 0.0
        self._min_snapshot_interval: float = 2.0  # 秒

        # 工作记忆
        self._working_memory: list[str] = []

        # 外部模块引用（初始化后注入）
        self._orchestrator = None       # LLMOrchestrator
        self._vla_wrapper = None        # SmolVLAWrapper
        self._visual_processor = None   # VisualProcessor
        self._safety_filter = None      # SafetyFilter
        self._ring_buffer = None        # RingBuffer

    def inject_dependencies(
        self, orchestrator, vla_wrapper, visual_processor,
        safety_filter, ring_buffer,
    ) -> None:
        """注入所有外部依赖模块。"""
        self._orchestrator = orchestrator
        self._vla_wrapper = vla_wrapper
        self._visual_processor = visual_processor
        self._safety_filter = safety_filter
        self._ring_buffer = ring_buffer

    @property
    def state(self) -> SchedulerState:
        return self._state

    async def run(self) -> None:
        """
        主循环：持续消费事件并调度。

        在独立 asyncio Task 中运行，不阻塞物理线程。
        consume() 返回 None 时退出。
        """
        while True:
            event = await self._event_bus.consume()
            if event is None:
                break  # 总线已停止
            await self._dispatch(event)

    async def _dispatch(self, event: Event) -> None:
        """根据事件类型分发到对应处理函数。"""
        match event.type:
            case EventType.USER_COMMAND:
                await self._handle_user_command(event)
            case EventType.COLLISION | EventType.TORQUE_LIMIT | EventType.POSE_CHANGE:
                await self._handle_anomaly(event)
            case EventType.VISUAL_SNAPSHOT_REQUEST:
                await self._handle_visual_request(event)
            case EventType.SAFETY_VIOLATION | EventType.E_STOP:
                await self._handle_safety(event)
            case EventType.TASK_COMPLETE:
                await self._handle_task_complete(event)

    # ---- 处理函数 ----

    async def _handle_user_command(self, event: UserCommandEvent) -> None:
        """
        用户指令流程：
        1. PLANNING → LLM 推理 → 自然语言指令
        2. 指令注入 SmolVLA wrapper
        3. ACTING → VLA 高频执行
        """
        self._state = SchedulerState.PLANNING

        # 添加到工作记忆
        self._working_memory.append(f"[用户] {event.text}")

        # LLM 推理（阻塞，通过 run_in_executor 避免阻塞事件循环）
        loop = asyncio.get_event_loop()
        orchestrator = self._orchestrator

        orchestrator.activate_context()
        prompt = build_text_prompt(event.text, self._working_memory)

        raw_response = await loop.run_in_executor(
            None, orchestrator.infer_text, SYSTEM_PROMPT, prompt,
        )

        # 检查是否需要视觉快照
        if "<NEED_VISION>" in raw_response:
            snapshot_event = VisualSnapshotRequestEvent(
                reason="LLM 请求视觉快照",
                triggered_by="llm",
            )
            await self._event_bus.publish(snapshot_event)
            self._state = SchedulerState.IDLE
            return

        # 提取指令
        instruction = extract_instruction(raw_response)
        self._working_memory.append(f"[LLM] {instruction}")

        # 注入 VLA
        if self._vla_wrapper:
            self._vla_wrapper.set_instruction(instruction)

        # 切换到执行
        self._state = SchedulerState.ACTING

        # 进入 Standby（释放 KV Cache，保留权重）
        orchestrator.standby()

    async def _handle_anomaly(self, event: Event) -> None:
        """
        物理异常累积：
        - 连续 N 次自动触发视觉快照
        - 触发间隔门控（避免风暴）
        """
        self._consecutive_anomalies += 1
        event_desc = f"{event.type.value}: {getattr(event, 'body_a', '?')}↔{getattr(event, 'body_b', '?')}"
        self._working_memory.append(f"[异常] {event_desc}")

        if self._consecutive_anomalies >= self._max_anomalies_before_snapshot:
            now = time.time()
            if now - self._last_snapshot_time >= self._min_snapshot_interval:
                snapshot_event = VisualSnapshotRequestEvent(
                    reason=f"连续 {self._consecutive_anomalies} 次物理异常",
                    triggered_by="auto",
                )
                await self._event_bus.publish(snapshot_event)
                self._consecutive_anomalies = 0
                self._last_snapshot_time = now

    async def _handle_visual_request(self, event: VisualSnapshotRequestEvent) -> None:
        """
        视觉快照流程（完整热备路径）：
        1. 从 RingBuffer 取最新帧（<1ms）
        2. LLM 热备推理（看图决策）
        3. 提取指令 → 写回工作记忆 → VLA 执行
        """
        prev_state = self._state
        self._state = SchedulerState.PLANNING

        loop = asyncio.get_event_loop()

        # 1. 取图
        image = None
        if self._ring_buffer:
            image = self._ring_buffer.get_latest()
        if image is None:
            print("[Scheduler] ⚠️ RingBuffer 无图像，视觉快照跳过")
            self._state = prev_state
            return

        # 2. 构建视觉 prompt
        context = build_visual_prompt(event.reason, self._working_memory)

        # 3. LLM 视觉推理
        orchestrator = self._orchestrator
        orchestrator.activate_context()
        raw_response = await loop.run_in_executor(
            None, orchestrator.infer_with_image,
            image, SYSTEM_PROMPT, context,
        )

        # 4. 提取指令
        instruction = extract_instruction(raw_response)
        self._working_memory.append(f"[视觉快照] {instruction}")

        # 5. 注入 VLA
        if self._vla_wrapper:
            self._vla_wrapper.set_instruction(instruction)

        # 6. Standby
        orchestrator.standby()
        self._state = SchedulerState.ACTING

    async def _handle_safety(self, event: Event) -> None:
        """安全违规 / E-Stop → IDLE。"""
        self._state = SchedulerState.IDLE
        self._working_memory.append(
            f"[安全] {event.type.value}: {getattr(event, 'reason', 'unknown')}"
        )

    async def _handle_task_complete(self, event: Event) -> None:
        """任务完成 → IDLE，重置异常计数。"""
        self._state = SchedulerState.IDLE
        self._consecutive_anomalies = 0
        self._working_memory.append("[任务] 完成")
        # TODO: 触发 ChromaDB 后台异步存储经验
