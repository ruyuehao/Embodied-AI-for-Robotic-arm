"""
SafetyFilter：安全过滤层。

在动作发送给 Genesis 之前进行硬安全检查：
- 速度限制
- 工作空间边界
- 奇异点检测
- 看门狗超时监控
"""

import time
import threading
from typing import Optional, Tuple
import numpy as np


class SafetyFilter:
    """
    硬安全检查层。

    不依赖深度学习，纯规则校验。
    位于 SmolVLA 输出 → Genesis 执行之间的关键路径上。
    """

    def __init__(
        self,
        max_joint_velocity: float = 1.5,
        max_ee_velocity: float = 0.5,
        workspace_bounds: Tuple[np.ndarray, np.ndarray] = (
            np.array([-0.5, -0.5, 0.0]),
            np.array([0.5, 0.5, 0.8]),
        ),
        condition_number_threshold: float = 50.0,
        vla_timeout: float = 0.1,
        llm_timeout: float = 30.0,
    ):
        self._max_joint_velocity = max_joint_velocity
        self._max_ee_velocity = max_ee_velocity
        self._workspace_lower, self._workspace_upper = workspace_bounds
        self._condition_number_threshold = condition_number_threshold
        self._vla_timeout = vla_timeout
        self._llm_timeout = llm_timeout

        # 看门狗状态
        self._vla_inference_start: Optional[float] = None
        self._estop_triggered: bool = False

    def check_action(
        self, action: np.ndarray, current_state: dict
    ) -> Tuple[bool, str]:
        """
        校验动作是否安全。

        Args:
            action: SmolVLA 输出的动作向量
            current_state: 当前机器人状态（关节位置、速度等）

        Returns:
            (is_safe, reason) — 通过返回 (True, "ok")
        """
        if self._estop_triggered:
            return False, "E-Stop active"

        # 1. 关节速度检查
        if not self._check_joint_velocity(action, current_state):
            return False, "Joint velocity exceeds limit"

        # 2. 工作空间边界检查
        if not self._check_workspace(action, current_state):
            return False, "Action would violate workspace boundary"

        # 3. 奇异点检查
        if not self._check_singularity(current_state):
            return False, "Near singular configuration"

        return True, "ok"

    def _check_joint_velocity(
        self, action: np.ndarray, state: dict
    ) -> bool:
        """检查关节速度是否超限。"""
        dt = state.get("dt", 0.02)
        current_q = state.get("joint_positions", np.zeros_like(action))
        velocity = np.abs(action - current_q) / dt
        return bool(np.all(velocity <= self._max_joint_velocity))

    def _check_workspace(
        self, action: np.ndarray, state: dict
    ) -> bool:
        """检查末端执行器是否在工作空间内（需正运动学，暂留骨架）。"""
        # TODO: 实现基于 FK 的工作空间检查
        return True

    def _check_singularity(self, state: dict) -> bool:
        """检查雅可比矩阵条件数是否超限（需正运动学，暂留骨架）。"""
        # TODO: 实现基于 Jacobian 的奇异点检测
        return True

    # ---- 看门狗 ----

    def start_vla_timer(self) -> None:
        """VLA 推理开始计时。"""
        self._vla_inference_start = time.time()

    def check_vla_timeout(self) -> bool:
        """检查 VLA 推理是否超时，超时触发 E-Stop。"""
        if self._vla_inference_start is None:
            return False
        if time.time() - self._vla_inference_start > self._vla_timeout:
            self.trigger_estop("VLA inference timeout")
            return True
        return False

    def reset_vla_timer(self) -> None:
        """VLA 推理正常完成，重置计时器。"""
        self._vla_inference_start = None

    def trigger_estop(self, reason: str) -> None:
        """触发紧急停止。"""
        self._estop_triggered = True
        print(f"[SafetyFilter] E-STOP triggered: {reason}")

    def reset_estop(self) -> None:
        """重置紧急停止状态。"""
        self._estop_triggered = False

    @property
    def estop_active(self) -> bool:
        return self._estop_triggered
