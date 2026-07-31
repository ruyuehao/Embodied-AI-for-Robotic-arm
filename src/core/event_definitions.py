"""
事件定义：系统中所有事件类型的声明。

所有事件通过 EventManager (event_bus.py) 异步分发，
Scheduler 根据事件类型决定状态转换。
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional
import time
import numpy as np


class EventType(Enum):
    """事件类型枚举"""
    USER_COMMAND = auto()           # 用户自然语言指令
    COLLISION = auto()              # 碰撞检测
    TORQUE_LIMIT = auto()           # 关节力矩超限
    POSE_CHANGE = auto()            # 物体位姿变化
    VISUAL_SNAPSHOT_REQUEST = auto()  # LLM 请求视觉快照
    TASK_COMPLETE = auto()          # 任务完成
    SAFETY_VIOLATION = auto()       # 安全违规
    E_STOP = auto()                 # 紧急停止


@dataclass
class Event:
    """事件基类"""
    type: EventType
    timestamp: float = field(default_factory=time.time)
    source: str = "unknown"


@dataclass
class UserCommandEvent(Event):
    """用户指令事件 — 自然语言输入"""
    type: EventType = EventType.USER_COMMAND
    text: str = ""


@dataclass
class CollisionEvent(Event):
    """碰撞事件 — 来自 Genesis 物理回调"""
    type: EventType = EventType.COLLISION
    body_a: str = ""                # 碰撞体 A 名称
    body_b: str = ""                # 碰撞体 B 名称
    contact_force: float = 0.0      # 接触力 (N)
    contact_point: Optional[np.ndarray] = None


@dataclass
class TorqueLimitEvent(Event):
    """力矩过载事件"""
    type: EventType = EventType.TORQUE_LIMIT
    joint_name: str = ""
    torque_value: float = 0.0
    threshold: float = 0.0


@dataclass
class PoseChangeEvent(Event):
    """物体位姿变化事件"""
    type: EventType = EventType.POSE_CHANGE
    entity_name: str = ""
    old_pose: Optional[np.ndarray] = None
    new_pose: Optional[np.ndarray] = None
    translation_delta: float = 0.0


@dataclass
class VisualSnapshotRequestEvent(Event):
    """视觉快照请求 — LLM 需要看图推理"""
    type: EventType = EventType.VISUAL_SNAPSHOT_REQUEST
    reason: str = ""                # 请求原因（用于日志/记忆）
    triggered_by: str = "auto"      # "llm" | "auto" (scheduler 自动触发)


@dataclass
class TaskCompleteEvent(Event):
    """任务完成事件"""
    type: EventType = EventType.TASK_COMPLETE
    success: bool = True
    summary: str = ""


@dataclass
class SafetyViolationEvent(Event):
    """安全违规事件"""
    type: EventType = EventType.SAFETY_VIOLATION
    description: str = ""
    severity: str = "warning"       # "warning" | "critical"
