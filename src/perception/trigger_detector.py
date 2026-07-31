"""
TriggerDetector：物理优先触发器。

完全依赖 Genesis 物理引擎的几何与力学回调：
- on_contact: 碰撞检测
- torque monitoring: 关节力矩过载
- pose monitoring: 物体位姿变化

不运行任何深度学习推理模型。
"""

from typing import Callable, Optional
import numpy as np

from ..core.event_definitions import (
    CollisionEvent, TorqueLimitEvent, PoseChangeEvent,
)


class TriggerDetector:
    """
    物理优先触发器。

    所有检测基于 Genesis 的物理回调和状态查询，
    严格禁止运行 CV 模型（CLIP/YOLO 等）。
    """

    def __init__(
        self,
        force_threshold: float = 5.0,
        torque_threshold_ratio: float = 0.8,
        translation_threshold: float = 0.01,
        rotation_threshold: float = 0.05,
    ):
        self._force_threshold = force_threshold
        self._torque_threshold_ratio = torque_threshold_ratio
        self._translation_threshold = translation_threshold
        self._rotation_threshold = rotation_threshold

        # 位姿追踪（用于检测变化）
        self._prev_poses: dict[str, np.ndarray] = {}

        # 事件回调
        self._on_collision: Optional[Callable[[CollisionEvent], None]] = None
        self._on_torque_limit: Optional[Callable[[TorqueLimitEvent], None]] = None
        self._on_pose_change: Optional[Callable[[PoseChangeEvent], None]] = None

    # ---- 回调注册 ----

    def register_collision_callback(
        self, callback: Callable[[CollisionEvent], None]
    ) -> None:
        """注册碰撞事件回调。"""
        self._on_collision = callback

    def register_torque_callback(
        self, callback: Callable[[TorqueLimitEvent], None]
    ) -> None:
        """注册力矩过载回调。"""
        self._on_torque_limit = callback

    def register_pose_callback(
        self, callback: Callable[[PoseChangeEvent], None]
    ) -> None:
        """注册位姿变化回调。"""
        self._on_pose_change = callback

    # ---- Genesis 回调适配器 ----

    def on_contact(self, body_a: str, body_b: str, force: np.ndarray) -> None:
        """
        Genesis on_contact 回调入口。

        Args:
            body_a, body_b: 碰撞体名称
            force: 接触力向量 (N)
        """
        force_magnitude = float(np.linalg.norm(force))
        if force_magnitude >= self._force_threshold and self._on_collision:
            event = CollisionEvent(
                body_a=body_a,
                body_b=body_b,
                contact_force=force_magnitude,
                contact_point=None,  # Genesis 可能提供
            )
            self._on_collision(event)

    # ---- 主动轮询接口 ----

    def check_torque(self, joint_torques: dict[str, float]) -> list[TorqueLimitEvent]:
        """
        检查各关节力矩是否过载。

        Args:
            joint_torques: {joint_name: current_torque}

        Returns:
            触发的过载事件列表
        """
        events: list[TorqueLimitEvent] = []
        # TODO: 需要关节最大力矩的配置，当前仅做占位
        for name, torque in joint_torques.items():
            if abs(torque) > 100:  # 占位阈值
                event = TorqueLimitEvent(
                    joint_name=name,
                    torque_value=torque,
                    threshold=100,
                )
                events.append(event)
                if self._on_torque_limit:
                    self._on_torque_limit(event)
        return events

    def check_pose_changes(
        self, current_poses: dict[str, np.ndarray]
    ) -> list[PoseChangeEvent]:
        """
        检查物体位姿变化。

        Args:
            current_poses: {entity_name: 4x4 pose matrix}

        Returns:
            触发的位姿变化事件列表
        """
        events: list[PoseChangeEvent] = []
        for name, pose in current_poses.items():
            if name in self._prev_poses:
                delta = pose - self._prev_poses[name]
                trans_delta = float(np.linalg.norm(delta[:3, 3]))
                if trans_delta >= self._translation_threshold:
                    event = PoseChangeEvent(
                        entity_name=name,
                        old_pose=self._prev_poses[name],
                        new_pose=pose,
                        translation_delta=trans_delta,
                    )
                    events.append(event)
                    if self._on_pose_change:
                        self._on_pose_change(event)
        self._prev_poses = current_poses.copy()
        return events
