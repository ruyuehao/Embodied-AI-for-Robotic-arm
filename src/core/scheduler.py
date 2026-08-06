"""
AgentScheduler: state-machine scheduler.

Manages the state transitions of the system between IDLE / PLANNING / ACTING,
and coordinates LLM hot-standby activation, the visual snapshot flow and VLA execution.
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
    SYSTEM_PROMPT_BIMANUAL, build_text_prompt, build_visual_prompt,
    extract_instruction, normalize_instruction,
)


class SchedulerState(Enum):
    """Scheduler states"""
    IDLE = "idle"                   # Standby: LLM hot-standby, VLA holds posture
    PLANNING = "planning"           # Planning: LLM inference in progress
    ACTING = "acting"               # Acting: VLA controls the robot


class AgentScheduler:
    """
    Dual-speed scheduler.

    Core responsibilities:
    1. Listen to the EventBus and decide state transitions based on event type
    2. Manage the LLM hot-standby lifecycle (activate → infer → release KV Cache)
    3. Coordinate the whole visual snapshot request flow
    """

    def __init__(self, event_bus: EventBus):
        self._event_bus = event_bus
        self._state = SchedulerState.IDLE
        self._consecutive_anomalies: int = 0
        self._max_anomalies_before_snapshot: int = 3
        self._last_snapshot_time: float = 0.0
        self._min_snapshot_interval: float = 2.0  # seconds

        # Working memory
        self._working_memory: list[str] = []

        # References to external modules (injected after initialization)
        self._orchestrator = None       # LLMOrchestrator
        self._vla_wrapper = None        # SmolVLAWrapper
        self._visual_processor = None   # VisualProcessor
        self._safety_filter = None      # SafetyFilter
        self._ring_buffer = None        # RingBuffer
        self._snapshot_service = None   # SnapshotService

    def inject_dependencies(
        self, orchestrator, vla_wrapper, visual_processor,
        safety_filter, ring_buffer, snapshot_service=None,
    ) -> None:
        """Inject all external dependency modules."""
        self._orchestrator = orchestrator
        self._vla_wrapper = vla_wrapper
        self._visual_processor = visual_processor
        self._safety_filter = safety_filter
        self._ring_buffer = ring_buffer
        self._snapshot_service = snapshot_service

    @property
    def state(self) -> SchedulerState:
        return self._state

    async def run(self) -> None:
        """
        Main loop: continuously consume events and dispatch them.

        Runs in its own asyncio Task and does not block the physics thread.
        Exits when consume() returns None.
        """
        while True:
            event = await self._event_bus.consume()
            if event is None:
                break  # Bus stopped
            await self._dispatch(event)

    async def _dispatch(self, event: Event) -> None:
        """Dispatch an event to its handler based on event type."""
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

    # ---- Handlers ----

    async def _handle_user_command(self, event: UserCommandEvent) -> None:
        """
        User command flow:
        1. PLANNING → LLM inference → natural-language instruction
        2. Instruction injected into the SmolVLA wrapper
        3. ACTING → VLA runs at high frequency
        """
        self._state = SchedulerState.PLANNING

        # Append to working memory
        self._working_memory.append(f"[User] {event.text}")

        # LLM inference (blocking; run in executor to avoid blocking the event loop)
        loop = asyncio.get_event_loop()
        orchestrator = self._orchestrator

        orchestrator.activate_context()

        # Dual-arm decision inference (output aligned with the training set task format)
        decision = await loop.run_in_executor(
            None, orchestrator.infer_bimanual_task,
            event.text, self._working_memory,
        )
        raw_response = decision["raw"]

        # Check whether a visual snapshot is needed
        if decision["need_vision"] or "<NEED_VISION>" in raw_response:
            snapshot_event = VisualSnapshotRequestEvent(
                reason="LLM requested a visual snapshot",
                triggered_by="llm",
            )
            await self._event_bus.publish(snapshot_event)
            self._state = SchedulerState.IDLE
            return

        # Extract the instruction (already normalized with \n terminator)
        instruction = decision["instruction"]
        self._working_memory.append(f"[LLM] {instruction.strip()}")
        if decision["task_name"]:
            self._working_memory.append(f"[Task match] {decision['task_name']}")

        # Inject into VLA
        if self._vla_wrapper:
            self._vla_wrapper.set_instruction(instruction)

        # Switch to acting
        self._state = SchedulerState.ACTING

        # Enter standby (release KV Cache, keep weights)
        orchestrator.standby()

    async def _handle_anomaly(self, event: Event) -> None:
        """
        Physical anomaly accumulation:
        - Automatically triggers a visual snapshot after N consecutive anomalies
        - Trigger interval gating (avoids storms)
        """
        self._consecutive_anomalies += 1
        event_desc = f"{event.type.value}: {getattr(event, 'body_a', '?')}↔{getattr(event, 'body_b', '?')}"
        self._working_memory.append(f"[Anomaly] {event_desc}")

        if self._consecutive_anomalies >= self._max_anomalies_before_snapshot:
            now = time.time()
            if now - self._last_snapshot_time >= self._min_snapshot_interval:
                snapshot_event = VisualSnapshotRequestEvent(
                    reason=f"{self._consecutive_anomalies} consecutive physical anomalies",
                    triggered_by="auto",
                )
                await self._event_bus.publish(snapshot_event)
                self._consecutive_anomalies = 0
                self._last_snapshot_time = now

    async def _handle_visual_request(self, event: VisualSnapshotRequestEvent) -> None:
        """
        Visual snapshot flow (full hot-standby path):
        1. Grab the latest frame from the RingBuffer (<1ms)
        2. LLM hot-standby inference (image-based decision)
        3. Extract instruction → write back to working memory → VLA executes
        """
        prev_state = self._state
        self._state = SchedulerState.PLANNING

        loop = asyncio.get_event_loop()

        # 1. Get images: prefer SnapshotService (3 camera views + view labels), fall back to a single RingBuffer frame
        images = None
        if self._snapshot_service is not None:
            images = self._snapshot_service.get_latest_images()
            if any(img is None for _, img in images):
                images = None
        if images is None and self._snapshot_service is not None:
            try:
                images = self._snapshot_service.capture()
            except Exception:
                images = None
        if images is None and self._ring_buffer:
            frame = self._ring_buffer.get_latest()
            if frame is not None:
                images = [("head view", frame)]

        if not images:
            print("[Scheduler] ⚠️ No image available, visual snapshot skipped")
            self._state = prev_state
            return

        # 2. Build the visual prompt
        context = build_visual_prompt(event.reason, self._working_memory)

        # 3. LLM visual inference (multi-image + view labels)
        orchestrator = self._orchestrator
        orchestrator.activate_context()
        if hasattr(orchestrator, "infer_bimanual_visual") and len(images) >= 3:
            decision = await loop.run_in_executor(
                None, orchestrator.infer_bimanual_visual,
                images, context, self._working_memory,
            )
            raw_response = decision["raw"]
            instruction = decision["instruction"]
            task_name = decision["task_name"]
        else:
            raw_response = await loop.run_in_executor(
                None, orchestrator.infer_with_image,
                images[0][1], SYSTEM_PROMPT_BIMANUAL, context,
            )
            instruction = normalize_instruction(extract_instruction(raw_response))
            task_name = None

        # 4. Extract the instruction
        self._working_memory.append(f"[Visual snapshot] {instruction.strip()}")
        if task_name:
            self._working_memory.append(f"[Task match] {task_name}")

        # 5. Inject into VLA
        if self._vla_wrapper:
            self._vla_wrapper.set_instruction(instruction)

        # 6. Standby
        orchestrator.standby()
        self._state = SchedulerState.ACTING

    async def _handle_safety(self, event: Event) -> None:
        """Safety violation / E-Stop → IDLE."""
        self._state = SchedulerState.IDLE
        self._working_memory.append(
            f"[Safety] {event.type.value}: {getattr(event, 'reason', 'unknown')}"
        )

    async def _handle_task_complete(self, event: Event) -> None:
        """Task complete → IDLE, reset anomaly counter."""
        self._state = SchedulerState.IDLE
        self._consecutive_anomalies = 0
        self._working_memory.append("[Task] done")
        # TODO: trigger background asynchronous experience storage into ChromaDB
