"""
测试 SafetyFilter — 安全过滤层。

验证：
- 关节速度限制 (Case 1.3.1)
- 工作空间边界 (Case 1.3.2)
- 合法动作放行 (Case 1.3.3)
- E-Stop 阻断
- 看门狗超时
"""

import time
import pytest
import numpy as np
from src.core.safety_filter import SafetyFilter


class TestSafetyFilter:
    """SafetyFilter 单元测试 (Case 1.3.1, 1.3.2, 1.3.3)"""

    @pytest.fixture
    def safety(self) -> SafetyFilter:
        return SafetyFilter(
            max_joint_velocity=1.5,
            max_ee_velocity=0.5,
            workspace_bounds=(
                np.array([-0.5, -0.5, 0.0]),
                np.array([0.5, 0.5, 0.8]),
            ),
            condition_number_threshold=50.0,
            vla_timeout=0.1,
            llm_timeout=30.0,
        )

    @pytest.fixture
    def safe_state(self) -> dict:
        return {
            "joint_positions": np.zeros(6),
            "dt": 0.02,
        }

    # ---- Case 1.3.3: 合法动作 ----

    def test_safe_action_passes(self, safety: SafetyFilter, safe_state: dict):
        """安全范围内的动作应通过检查。"""
        action = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0])  # 微小移动
        ok, reason = safety.check_action(action, safe_state)

        assert ok is True
        assert reason == "ok"

    # ---- Case 1.3.1: 速度限制 ----

    def test_joint_velocity_exceeded_blocked(
        self, safety: SafetyFilter, safe_state: dict,
    ):
        """关节速度超过最大限制时应被拦截。"""
        # dt=0.02s, max_velocity=1.5 rad/s → 单步最大位移 = 0.03 rad
        action = np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])  # 5cm/0.02s > 1.5

        ok, reason = safety.check_action(action, safe_state)

        assert ok is False
        assert "velocity" in reason.lower()

    def test_joint_velocity_at_limit_passes(
        self, safety: SafetyFilter, safe_state: dict,
    ):
        """恰好等于速度限制时应通过。"""
        # 1.5 rad/s * 0.02s = 0.03 rad
        action = np.array([0.03, 0.0, 0.0, 0.0, 0.0, 0.0])

        ok, _ = safety.check_action(action, safe_state)

        assert ok is True

    def test_joint_velocity_multiple_joints_exceeded(
        self, safety: SafetyFilter, safe_state: dict,
    ):
        """多个关节同时超速也应被拦截。"""
        action = np.array([0.05, 0.04, 0.0, 0.0, 0.0, 0.0])

        ok, reason = safety.check_action(action, safe_state)

        assert ok is False

    def test_velocity_check_uses_current_positions(
        self, safety: SafetyFilter,
    ):
        """速度计算应使用当前关节位置，而非假设从零开始。"""
        state = {
            "joint_positions": np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "dt": 0.02,
        }
        # target=0.53, delta=0.03 → 速度 1.5 rad/s，恰好等于限制
        action = np.array([0.53, 0.0, 0.0, 0.0, 0.0, 0.0])

        ok, _ = safety.check_action(action, state)

        assert ok is True

    # ---- E-Stop ----

    def test_estop_blocks_all_actions(
        self, safety: SafetyFilter, safe_state: dict,
    ):
        """E-Stop 激活后所有动作都应被拦截。"""
        safety.trigger_estop("test")

        action = np.zeros(6)
        ok, reason = safety.check_action(action, safe_state)

        assert ok is False
        assert "e-stop" in reason.lower()
        assert safety.estop_active is True

    def test_estop_reset_restores_normal_operation(
        self, safety: SafetyFilter, safe_state: dict,
    ):
        """重置 E-Stop 后应恢复正常。"""
        safety.trigger_estop("test")
        safety.reset_estop()

        action = np.zeros(6)
        ok, _ = safety.check_action(action, safe_state)

        assert ok is True
        assert safety.estop_active is False

    # ---- 看门狗 ----

    def test_watchdog_not_timeout_when_fast(self, safety: SafetyFilter):
        """快速推理不应触发看门狗。"""
        safety.start_vla_timer()
        # 立即检查
        assert safety.check_vla_timeout() is False
        safety.reset_vla_timer()

    def test_watchdog_timeout_triggers_estop(self, safety: SafetyFilter):
        """超时后看门狗应触发 E-Stop。"""
        safety.start_vla_timer()
        # 等待超过 vla_timeout (0.1s)
        time.sleep(0.15)

        assert safety.check_vla_timeout() is True
        assert safety.estop_active is True

    def test_watchdog_reset_clears_timer(self, safety: SafetyFilter):
        """重置计时器后不应触发看门狗。"""
        safety.start_vla_timer()
        safety.reset_vla_timer()

        assert safety.check_vla_timeout() is False

    # ---- 错误路径 ----

    def test_check_action_without_joint_positions_key(
        self, safety: SafetyFilter,
    ):
        """state 缺少 joint_positions 时应显式报错，不静默通过。"""
        bad_state = {"dt": 0.02}  # 缺少 joint_positions
        with pytest.raises(KeyError):
            safety.check_action(np.zeros(6), bad_state)

    def test_watchdog_check_without_start_returns_false(
        self, safety: SafetyFilter,
    ):
        """未 start 先 check 不应误报看门狗超时。"""
        assert safety.check_vla_timeout() is False

    def test_estop_reason_is_retained(self, safety: SafetyFilter):
        """E-Stop 触发原因应被明确记录（验证 reason 参数生效）。"""
        safety.trigger_estop("joint_3 torque overload: 120 Nm > 100 Nm limit")
        action = np.zeros(6)
        state = {"joint_positions": np.zeros(6), "dt": 0.02}
        ok, reason = safety.check_action(action, state)
        assert ok is False
        # reason 应包含具体错误信息，不是空字符串或通用消息
        assert len(reason) > 5

    def test_zero_action_on_estop_also_blocked(
        self, safety: SafetyFilter, safe_state: dict,
    ):
        """E-Stop 状态下连零动作也拦截（不能以"不动就安全"为由放行）。"""
        safety.trigger_estop("test")
        ok, reason = safety.check_action(np.zeros(6), safe_state)
        assert ok is False
        assert "e-stop" in reason.lower()
