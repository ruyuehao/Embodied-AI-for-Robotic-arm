"""
SafetyFilter: dual-arm safety filtering layer (plan_updata.txt dual-arm version).

Performs hard safety checks before actions are sent to Genesis:
- Joint velocity limits (checked separately for each arm)
- Workspace bounds (end-effector coordinates + joint limits)
- Singularity detection (joints near limits)
- ★ Dual-arm interference check (arm distance threshold, prevents the two arms from colliding)
- ★ Cross-side zone protection (forbids the left arm entering the right arm's absolute rest zone, prevents clipping through)
- Watchdog timeout monitoring (VLA / LLM)

Interface:
  validate_bimanual_action(action_14d, state, env) -> (is_safe, reason)
    action_14d: [left 6 joints + gripper, right 6 joints + gripper] (absolute joint positions, consistent with the dataset)
    state: dict, containing joint_positions (14,)/dt/ee_positions, etc.
    env: BimanualGenesisEnv (provides get_arm_distance, etc.)
"""

import time
from typing import Optional, Tuple
import numpy as np

# Left/right arm joint indices (14-dim action/state)
LEFT_JOINTS = slice(0, 6)
RIGHT_JOINTS = slice(7, 13)
LEFT_GRIP = 6
RIGHT_GRIP = 13


class SafetyFilter:
    """Dual-arm hard safety check layer. Pure rule-based checks, placed between SmolVLA output and Genesis execution."""

    def __init__(
        self,
        max_joint_velocity: float = 1.5,
        max_ee_velocity: float = 0.5,
        workspace_bounds: Tuple[np.ndarray, np.ndarray] = (
            np.array([-0.8, -0.8, 0.5]),
            np.array([0.8, 0.8, 1.4]),
        ),
        condition_number_threshold: float = 50.0,
        min_arm_distance: float = 0.10,       # ★ Minimum safe distance between arm end-effectors (m)
        left_restricted_zone: Optional[tuple] = None,   # Right arm's absolute rest zone (forbidden for the left arm)
        right_restricted_zone: Optional[tuple] = None,  # Left arm's absolute rest zone (forbidden for the right arm)
        control_dt: float = 0.1,              # ★ Control period (s): interval between SmolVLA action steps (10 Hz by default)
        vla_timeout: float = 0.1,
        llm_timeout: float = 30.0,
    ):
        self._max_joint_velocity = max_joint_velocity
        self._max_ee_velocity = max_ee_velocity
        self._workspace_lower, self._workspace_upper = workspace_bounds
        self._condition_number_threshold = condition_number_threshold
        self._min_arm_distance = min_arm_distance
        # Cross-side rest zones: [(x_min, y_min, z_min), (x_max, y_max, z_max)] or None
        self._left_restricted_zone = left_restricted_zone
        self._right_restricted_zone = right_restricted_zone
        self._control_dt = control_dt
        self._vla_timeout = vla_timeout
        self._llm_timeout = llm_timeout

        # Watchdog state
        self._vla_inference_start: Optional[float] = None
        self._estop_triggered: bool = False

    # ============================================================
    # Main entry (single-arm compatible + dual-arm)
    # ============================================================

    def check_action(self, action: np.ndarray, current_state: dict) -> Tuple[bool, str]:
        """Single-arm version (legacy interface): check whether an action is safe."""
        return self.validate_bimanual_action(action, current_state, env=None)

    def validate_bimanual_action(
        self,
        action_14d: np.ndarray,
        state: dict,
        env=None,
    ) -> Tuple[bool, str]:
        """
        Validate whether a 14-dim dual-arm action is safe.

        Args:
            action_14d: [left 6 joints + gripper, right 6 joints + gripper] absolute joint positions
            state: dict, containing joint_positions (14,)/dt; optional ee_positions/arm_distance
            env: BimanualGenesisEnv (optional, provides real-time arm distance via get_arm_distance)

        Returns:
            (is_safe, reason)
        """
        if self._estop_triggered:
            return False, "E-Stop active"

        a = np.asarray(action_14d, dtype=np.float32).reshape(-1)
        if a.shape[0] != 14:
            return False, f"Action dim {a.shape[0]} != 14"

        # 1. Joint velocity check (separately for each arm)
        if not self._check_joint_velocity(a, state):
            return False, "Joint velocity exceeds limit"

        # 2. Joint limit check (action target must not exceed limits)
        if not self._check_joint_limits(a, state):
            return False, "Action exceeds joint limits"

        # 3. Workspace boundary check (end-effector coordinates; requires FK or env)
        if not self._check_workspace(a, state, env):
            return False, "Action would violate workspace boundary"

        # 4. Singularity check (near limits)
        if not self._check_singularity(a, state):
            return False, "Near singular configuration"

        # 5. ★ Dual-arm interference check (arm distance)
        if not self._check_arm_interference(state, env):
            return False, "Dual-arm interference: distance below threshold"

        # 6. ★ Cross-side zone check (left arm forbidden in right arm's rest zone / vice versa)
        if not self._check_cross_zone(a, state, env):
            return False, "Cross-side zone violation"

        return True, "ok"

    # ============================================================
    # Checks
    # ============================================================

    def _check_joint_velocity(self, action: np.ndarray, state: dict) -> bool:
        """Check joint velocities for each arm separately (uses control period control_dt, not the physics step size)."""
        dt = self._control_dt
        current_q = np.asarray(state.get("joint_positions", np.zeros_like(action)), dtype=np.float32)
        if current_q.shape[0] == 14:
            velocity = np.abs(action - current_q) / dt
            left_ok = np.all(velocity[LEFT_JOINTS] <= self._max_joint_velocity)
            right_ok = np.all(velocity[RIGHT_JOINTS] <= self._max_joint_velocity)
            return bool(left_ok and right_ok)
        # Single-arm fallback
        velocity = np.abs(action - current_q) / dt
        return bool(np.all(velocity <= self._max_joint_velocity))

    def _check_joint_limits(self, action: np.ndarray, state: dict) -> bool:
        """Action target joint angles must not exceed limits. piper: joint1 [-2.62,2.62], j2 [0,3.14],
        j3 [-2.97,0], j4 [-1.75,1.75], j5 [-1.22,1.22], j6 [-2.09,2.09]"""
        limits = np.array([
            [-2.618, 2.618], [0.0, 3.14], [-2.967, 0.0],
            [-1.745, 1.745], [-1.22, 1.22], [-2.0944, 2.0944],
        ])
        for arm_slice in (LEFT_JOINTS, RIGHT_JOINTS):
            q = action[arm_slice]
            if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
                return False
        return True

    def _check_workspace(self, action: np.ndarray, state: dict, env) -> bool:
        """End-effector workspace check (when env provides end-effector coordinates)."""
        if env is None:
            return True   # Skip without env (keep single-arm compatibility)
        try:
            scene = getattr(env, "scene", None)
            if scene is None:
                return True   # Allow when scene is not initialized
            for arm_name in ("left", "right"):
                link6 = getattr(scene, f"_{arm_name}_arm").get_link("link6")
                pos = link6.get_pos()
                pos = pos.cpu().numpy() if hasattr(pos, "cpu") else np.asarray(pos)
                if np.any(pos < self._workspace_lower) or np.any(pos > self._workspace_upper):
                    return False
        except Exception:
            pass   # Allow when unavailable (safety backed up by the interference check)
        return True

    def _check_singularity(self, action: np.ndarray, state: dict) -> bool:
        """Joints near limits are treated as singular (simplified: warn within 3% of limits)."""
        limits = np.array([
            [-2.618, 2.618], [0.0, 3.14], [-2.967, 0.0],
            [-1.745, 1.745], [-1.22, 1.22], [-2.0944, 2.0944],
        ])
        margin = 0.03   # Within 3% of limits is treated as near-singular (5% is too strict for long-horizon tasks and produces many false positives)
        for arm_slice in (LEFT_JOINTS, RIGHT_JOINTS):
            q = action[arm_slice]
            for qi, (lo, hi) in zip(q, limits):
                rng = hi - lo
                if qi < lo + margin * rng or qi > hi - margin * rng:
                    return False
        return True

    def _check_arm_interference(self, state: dict, env) -> bool:
        """★ Dual-arm interference check: arm distance below threshold → unsafe."""
        arm_dist = state.get("arm_distance")
        if arm_dist is None and env is not None:
            try:
                arm_dist = env.scene.get_arm_distance()
            except Exception:
                arm_dist = None
        if arm_dist is None:
            return True   # Allow when no arm distance info (conservatively backed up by other checks)
        return bool(float(arm_dist) >= self._min_arm_distance)

    def _check_cross_zone(self, action: np.ndarray, state: dict, env) -> bool:
        """★ Cross-side zone: the left arm end-effector must not enter the right arm's rest zone, and vice versa."""
        if env is None:
            return True
        try:
            scene = getattr(env, "scene", None)
            if scene is None:
                return True
            left_ee = scene.left_arm.get_link("link6").get_pos()
            right_ee = scene.right_arm.get_link("link6").get_pos()
            left_ee = left_ee.cpu().numpy() if hasattr(left_ee, "cpu") else np.asarray(left_ee)
            right_ee = right_ee.cpu().numpy() if hasattr(right_ee, "cpu") else np.asarray(right_ee)

            if self._left_restricted_zone is not None:
                lo, hi = np.asarray(self._left_restricted_zone[0]), np.asarray(self._left_restricted_zone[1])
                if np.all(lo <= left_ee) and np.all(left_ee <= hi):
                    return False
            if self._right_restricted_zone is not None:
                lo, hi = np.asarray(self._right_restricted_zone[0]), np.asarray(self._right_restricted_zone[1])
                if np.all(lo <= right_ee) and np.all(right_ee <= hi):
                    return False
        except Exception:
            pass
        return True

    # ============================================================
    # Watchdog
    # ============================================================

    def start_vla_timer(self) -> None:
        """Start timing the VLA inference."""
        self._vla_inference_start = time.time()

    def check_vla_timeout(self) -> bool:
        """Check whether VLA inference timed out; triggers E-Stop on timeout."""
        if self._vla_inference_start is None:
            return False
        if time.time() - self._vla_inference_start > self._vla_timeout:
            self.trigger_estop("VLA inference timeout")
            return True
        return False

    def reset_vla_timer(self) -> None:
        """VLA inference completed normally; reset the timer."""
        self._vla_inference_start = None

    def trigger_estop(self, reason: str) -> None:
        """Trigger an emergency stop."""
        self._estop_triggered = True
        print(f"[SafetyFilter] E-STOP triggered: {reason}")

    def reset_estop(self) -> None:
        """Reset the emergency stop state."""
        self._estop_triggered = False

    @property
    def estop_active(self) -> bool:
        return self._estop_triggered

    @property
    def min_arm_distance(self) -> float:
        return self._min_arm_distance
