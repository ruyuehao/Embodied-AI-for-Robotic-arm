"""
测试 TriggerDetector — 物理优先触发器。

验证：
- 碰撞回调正确生成 CollisionEvent
- 力矩过载检测
- 位姿变化检测
- 阈值以下的正常信号不误触发
"""

import pytest
import numpy as np
from src.perception.trigger_detector import TriggerDetector
from src.core.event_definitions import CollisionEvent, TorqueLimitEvent, PoseChangeEvent


class TestTriggerDetector:
    """TriggerDetector 单元测试 (Case 1.1.1, 1.1.2)"""

    @pytest.fixture
    def detector(self) -> TriggerDetector:
        return TriggerDetector(
            force_threshold=5.0,
            torque_threshold_ratio=0.8,
            translation_threshold=0.01,
            rotation_threshold=0.05,
        )

    # ---- 碰撞检测 (Case 1.1.1) ----

    def test_on_contact_above_threshold_generates_event(
        self, detector: TriggerDetector,
    ):
        """碰撞力超过阈值时应生成 CollisionEvent。"""
        received: list[CollisionEvent] = []
        detector.register_collision_callback(lambda e: received.append(e))

        # 10N 力 > 5N 阈值
        detector.on_contact("robot_arm", "obstacle", np.array([10.0, 0.0, 0.0]))

        assert len(received) == 1
        event = received[0]
        assert isinstance(event, CollisionEvent)
        assert event.body_a == "robot_arm"
        assert event.body_b == "obstacle"
        assert event.contact_force == pytest.approx(10.0)

    def test_on_contact_below_threshold_no_event(
        self, detector: TriggerDetector,
    ):
        """碰撞力低于阈值时不应生成事件。"""
        received: list[CollisionEvent] = []
        detector.register_collision_callback(lambda e: received.append(e))

        # 3N 力 < 5N 阈值
        detector.on_contact("robot_arm", "table", np.array([3.0, 0.0, 0.0]))

        assert len(received) == 0

    def test_on_contact_at_threshold_boundary(
        self, detector: TriggerDetector,
    ):
        """恰好等于阈值时应生成事件（>= 比较）。"""
        received: list[CollisionEvent] = []
        detector.register_collision_callback(lambda e: received.append(e))

        detector.on_contact("a", "b", np.array([5.0, 0.0, 0.0]))

        assert len(received) == 1

    def test_contact_force_magnitude_computed_correctly(
        self, detector: TriggerDetector,
    ):
        """验证力的大小计算正确（欧几里得范数）。"""
        received: list[CollisionEvent] = []
        detector.register_collision_callback(lambda e: received.append(e))

        # 3-4-5 三角形：sqrt(9+16+0) = 5.0
        detector.on_contact("a", "b", np.array([3.0, 4.0, 0.0]))

        assert len(received) == 1
        assert received[0].contact_force == pytest.approx(5.0)

    # ---- 力矩检测 (Case 1.1.2) ----

    def test_check_torque_no_overload_when_normal(
        self, detector: TriggerDetector,
    ):
        """正常力矩不应触发事件。"""
        torques = {"joint_1": 10.0, "joint_2": -5.0}

        events = detector.check_torque(torques)

        assert len(events) == 0

    def test_check_torque_callback_invoked(
        self, detector: TriggerDetector,
    ):
        """力矩超限时应触发回调。"""
        received: list[TorqueLimitEvent] = []
        detector.register_torque_callback(lambda e: received.append(e))

        torques = {"joint_3": 150.0}  # > 100 占位阈值
        events = detector.check_torque(torques)

        assert len(events) == 1
        assert len(received) == 1
        assert events[0].joint_name == "joint_3"
        assert events[0].torque_value == 150.0
        assert isinstance(events[0], TorqueLimitEvent)

    # ---- 位姿变化检测 ----

    def test_check_pose_change_detects_translation(
        self, detector: TriggerDetector,
    ):
        """物体平移超过阈值时应生成事件。"""
        received: list[PoseChangeEvent] = []
        detector.register_pose_callback(lambda e: received.append(e))

        old_pose = np.eye(4)
        # 平移 (0.02, 0, 0) > 0.01 阈值
        new_pose = old_pose.copy()
        new_pose[0, 3] = 0.02

        events = detector.check_pose_changes({"cube": new_pose})

        assert len(events) == 1
        assert events[0].entity_name == "cube"
        assert events[0].translation_delta == pytest.approx(0.02)
        assert len(received) == 1

    def test_check_pose_change_no_event_when_stationary(
        self, detector: TriggerDetector,
    ):
        """物体未移动时不应生成事件。"""
        received: list[PoseChangeEvent] = []
        detector.register_pose_callback(lambda e: received.append(e))

        pose = np.eye(4)
        # 第一次：建立基准
        detector.check_pose_changes({"cube": pose})
        # 第二次：相同位姿
        events = detector.check_pose_changes({"cube": pose})

        assert len(events) == 0
        assert len(received) == 0

    def test_check_pose_change_small_movement_ignored(
        self, detector: TriggerDetector,
    ):
        """微小位移（低于阈值）应被忽略。"""
        received: list[PoseChangeEvent] = []
        detector.register_pose_callback(lambda e: received.append(e))

        old_pose = np.eye(4)
        detector.check_pose_changes({"cube": old_pose})

        new_pose = old_pose.copy()
        new_pose[0, 3] = 0.005  # < 0.01 阈值

        events = detector.check_pose_changes({"cube": new_pose})

        assert len(events) == 0

    # ---- 错误路径：回调未注册 ----

    def test_on_contact_without_callback_does_not_crash(
        self, detector: TriggerDetector,
    ):
        """未注册回调时 on_contact 不应崩溃，静默忽略。"""
        # 不注册任何 callback
        try:
            detector.on_contact("arm", "box", np.array([100.0, 0.0, 0.0]))
        except Exception as e:
            pytest.fail(f"on_contact without callback should not raise: {e}")

    def test_check_torque_without_callback_does_not_crash(
        self, detector: TriggerDetector,
    ):
        """未注册回调时 check_torque 应正常返回事件列表，不崩溃。"""
        torques = {"joint_1": 200.0}
        events = detector.check_torque(torques)
        assert isinstance(events, list)
        assert len(events) == 1

    def test_check_pose_changes_without_callback_does_not_crash(
        self, detector: TriggerDetector,
    ):
        """未注册回调时 check_pose_changes 应正常返回事件列表。"""
        pose = np.eye(4)
        pose[0, 3] = 0.05
        events = detector.check_pose_changes({"cube": pose})
        assert isinstance(events, list)

    # ---- 错误路径：空输入 ----

    def test_check_torque_empty_dict_returns_empty(self, detector: TriggerDetector):
        """空力矩字典应返回空列表，不崩溃。"""
        events = detector.check_torque({})
        assert events == []

    def test_check_pose_changes_empty_dict_returns_empty(
        self, detector: TriggerDetector,
    ):
        """空位姿字典应返回空列表，不崩溃。"""
        events = detector.check_pose_changes({})
        assert events == []

    def test_check_pose_changes_new_entity_no_previous(
        self, detector: TriggerDetector,
    ):
        """首次出现的实体（无历史位姿）不应触发变化事件。"""
        pose = np.eye(4)
        pose[0, 3] = 0.05  # 位移很大，但是新实体
        events = detector.check_pose_changes({"new_entity": pose})
        assert len(events) == 0  # 无历史基准，不算变化
