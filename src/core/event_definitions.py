"""
Event definitions: declarations of all event types in the system.

All events are dispatched asynchronously through the EventManager (event_bus.py);
the Scheduler decides state transitions based on the event type.
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import time
import numpy as np


class EventType(Enum):
    """Event type enumeration"""
    USER_COMMAND = auto()           # User natural-language command
    COLLISION = auto()              # Collision detection
    TORQUE_LIMIT = auto()           # Joint torque limit exceeded
    POSE_CHANGE = auto()            # Object pose change
    VISUAL_SNAPSHOT_REQUEST = auto()  # LLM requests a visual snapshot
    TASK_COMPLETE = auto()          # Task completed
    SAFETY_VIOLATION = auto()       # Safety violation
    E_STOP = auto()                 # Emergency stop


@dataclass
class Event:
    """Base event class"""
    type: EventType
    timestamp: float = field(default_factory=time.time)
    source: str = "unknown"


@dataclass
class UserCommandEvent(Event):
    """User command event — natural-language input"""
    type: EventType = EventType.USER_COMMAND
    text: str = ""


@dataclass
class CollisionEvent(Event):
    """Collision event — from Genesis physics callbacks"""
    type: EventType = EventType.COLLISION
    body_a: str = ""                # Name of colliding body A
    body_b: str = ""                # Name of colliding body B
    contact_force: float = 0.0      # Contact force (N)
    contact_point: Optional[np.ndarray] = None


@dataclass
class TorqueLimitEvent(Event):
    """Torque overload event"""
    type: EventType = EventType.TORQUE_LIMIT
    joint_name: str = ""
    torque_value: float = 0.0
    threshold: float = 0.0


@dataclass
class PoseChangeEvent(Event):
    """Object pose change event"""
    type: EventType = EventType.POSE_CHANGE
    entity_name: str = ""
    old_pose: Optional[np.ndarray] = None
    new_pose: Optional[np.ndarray] = None
    translation_delta: float = 0.0


@dataclass
class VisualSnapshotRequestEvent(Event):
    """Visual snapshot request — LLM needs images to reason"""
    type: EventType = EventType.VISUAL_SNAPSHOT_REQUEST
    reason: str = ""                # Request reason (for logging/memory)
    triggered_by: str = "auto"      # "llm" | "auto" (auto-triggered by scheduler)


@dataclass
class TaskCompleteEvent(Event):
    """Task completed event"""
    type: EventType = EventType.TASK_COMPLETE
    success: bool = True
    summary: str = ""


@dataclass
class SafetyViolationEvent(Event):
    """Safety violation event"""
    type: EventType = EventType.SAFETY_VIOLATION
    description: str = ""
    severity: str = "warning"       # "warning" | "critical"
