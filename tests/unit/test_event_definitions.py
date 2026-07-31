"""
测试 EventDefinitions — 事件数据类。

验证：
- 各事件类型正确实例化
- 默认字段正确填充
- 类型标注一致
"""

import pytest
from src.core.event_definitions import (
    Event, EventType,
    UserCommandEvent, CollisionEvent, TorqueLimitEvent,
    PoseChangeEvent, VisualSnapshotRequestEvent,
    TaskCompleteEvent, SafetyViolationEvent,
)


class TestEventDefinitions:

    def test_user_command_event_defaults(self):
        """UserCommandEvent 默认值和类型。"""
        e = UserCommandEvent(text="Grasp the cube")
        assert e.type == EventType.USER_COMMAND
        assert e.text == "Grasp the cube"
        assert e.timestamp > 0

    def test_collision_event_fields(self):
        """CollisionEvent 包含碰撞体信息和接触力。"""
        e = CollisionEvent(
            body_a="arm",
            body_b="table",
            contact_force=12.5,
        )
        assert e.type == EventType.COLLISION
        assert e.body_a == "arm"
        assert e.body_b == "table"
        assert e.contact_force == pytest.approx(12.5)

    def test_torque_limit_event(self):
        """TorqueLimitEvent 包含关节名和力矩值。"""
        e = TorqueLimitEvent(
            joint_name="joint_3",
            torque_value=85.0,
            threshold=80.0,
        )
        assert e.type == EventType.TORQUE_LIMIT
        assert e.joint_name == "joint_3"
        assert e.torque_value == pytest.approx(85.0)

    def test_pose_change_event(self):
        """PoseChangeEvent 包含实体名和位移增量。"""
        e = PoseChangeEvent(
            entity_name="red_cube",
            translation_delta=0.03,
        )
        assert e.type == EventType.POSE_CHANGE
        assert e.entity_name == "red_cube"
        assert e.translation_delta == pytest.approx(0.03)

    def test_visual_snapshot_request_default_trigger(self):
        """VisualSnapshotRequestEvent 默认 triggered_by='auto'。"""
        e = VisualSnapshotRequestEvent(reason="need visual")
        assert e.type == EventType.VISUAL_SNAPSHOT_REQUEST
        assert e.triggered_by == "auto"

    def test_visual_snapshot_request_by_llm(self):
        """LLM 主动请求快照。"""
        e = VisualSnapshotRequestEvent(
            reason="ambiguous scene",
            triggered_by="llm",
        )
        assert e.triggered_by == "llm"

    def test_task_complete_event_defaults(self):
        """TaskCompleteEvent 默认 success=True。"""
        e = TaskCompleteEvent()
        assert e.type == EventType.TASK_COMPLETE
        assert e.success is True

    def test_task_complete_event_failure(self):
        """失败的任务完成事件。"""
        e = TaskCompleteEvent(success=False, summary="grasp failed")
        assert e.success is False
        assert e.summary == "grasp failed"

    def test_safety_violation_severity_default(self):
        """SafetyViolationEvent 默认 severity='warning'。"""
        e = SafetyViolationEvent(description="speed limit")
        assert e.type == EventType.SAFETY_VIOLATION
        assert e.severity == "warning"

    def test_all_event_types_have_unique_enum_values(self):
        """确保所有事件类型的枚举值唯一。"""
        values = [t.value for t in EventType]
        assert len(values) == len(set(values))

    def test_timestamp_auto_populated(self):
        """Event 的 timestamp 应自动填充当前时间。"""
        import time
        before = time.time()
        e = Event(type=EventType.USER_COMMAND)
        after = time.time()
        assert before <= e.timestamp <= after
