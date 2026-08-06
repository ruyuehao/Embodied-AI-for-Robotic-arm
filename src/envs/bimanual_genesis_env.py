"""
BimanualGenesisEnv — LeRobot/SmolVLA adapter layer for the dual-arm Genesis environment.

Responsibilities:
  1. Wrap BimanualScene (dual-arm piper + table + book/bookend + 3 cameras)
  2. Observation: 14-dim dual-arm state [left 6 joints + gripper, right 6 joints + gripper] + 3 images (head/left/right)
  3. Action: unpack the 14-dim action -> 8 dof control per arm (6 joints + 2 gripper fingers)
  4. Action mapping: dataset ALOHA gripper (1 dim, [0,0.1]) -> piper two fingers (joint7 in [0,0.035], joint8 in [-0.035,0])

SmolVLA input format (aligned with the preprocessor of the fine-tuned final checkpoint):
  {
    "observation.state":               (14,) float32
    "observation.images.head_cam":     (480,640,3) uint8
    "observation.images.left_cam":     (480,640,3) uint8
    "observation.images.right_cam":    (480,640,3) uint8
    "task": str
  }
"""

from __future__ import annotations
from typing import Optional

import numpy as np

from scenes.bimanual_scene import BimanualScene, BimanualSceneConfig

# Dataset gripper range [0, 0.1] (0 = fully closed, 0.1 = fully open)
GRIPPER_OPEN = 0.1
# piper gripper finger stroke
FINGER_STROKE = 0.035


def _gripper_to_fingers(g: float) -> tuple[float, float]:
    """Map the 1-dim dataset gripper opening to piper 2-finger positions (joint7, joint8)."""
    g = float(np.clip(g, 0.0, GRIPPER_OPEN))
    ratio = g / GRIPPER_OPEN
    j7 = FINGER_STROKE * ratio      # finger 1: 0(closed) -> 0.035(open)
    j8 = -FINGER_STROKE * ratio     # finger 2: 0(closed) -> -0.035(open)
    return j7, j8


class BimanualGenesisEnv:
    """Dual-arm Genesis environment adapter (14-dim action space, aligned with FluxBisimData)."""

    def __init__(self, scene_cfg: Optional[BimanualSceneConfig] = None,
                 max_joint_step: float = 0.15):
        """max_joint_step: max per-step joint displacement (rad); clamps the action to avoid exceeding the velocity limit (1.5 rad/s @ 10Hz)."""
        self._scene_cfg = scene_cfg or BimanualSceneConfig()
        self._scene: Optional[BimanualScene] = None
        self._task = "pick up the red book with the left arm, pass it to the right arm, then put it on the bookshelf"
        self._safety_filter = None          # SafetyFilter (optionally injected)
        self._last_safety_reason = ""
        self._max_joint_step = max_joint_step

    def set_safety_filter(self, safety_filter) -> None:
        """Inject the SafetyFilter (validates the action before it is sent)."""
        self._safety_filter = safety_filter
        print(f"[Env] SafetyFilter injected: {type(safety_filter).__name__}")

    # ---- Lifecycle ----
    def initialize(self) -> None:
        """Build the Genesis scene."""
        self._scene = BimanualScene(self._scene_cfg)
        self._scene.build()

    def reset(self) -> dict:
        """Reset the scene and return the observation."""
        self._scene.reset()
        return self.get_observation()

    def step(self, action_14d: np.ndarray) -> tuple[dict, float, bool, dict]:
        """
        Execute the 14-dim action, step the physics, and return (obs, reward, done, info).

        action_14d: [left 6 joints + gripper, right 6 joints + gripper] (absolute joint positions, consistent with the dataset)
        """
        a = np.asarray(action_14d, dtype=np.float32).reshape(-1)
        assert a.shape[0] == 14, f"expected a 14-dim action, got {a.shape}"

        # ★ Action clamping: clamp the target-to-current joint position difference to ±max_joint_step (prevent velocity overrun)
        cur = self._scene.get_bimanual_state()
        delta = np.clip(a - cur, -self._max_joint_step, self._max_joint_step)
        a = cur + delta

        # ★ Safety check (before the action is sent)
        if self._safety_filter is not None:
            state = {
                "joint_positions": cur,
                "dt": self._scene_cfg.sim_dt,
                "arm_distance": self._scene.get_arm_distance(),
            }
            is_safe, reason = self._safety_filter.validate_bimanual_action(a, state, env=self)
            self._last_safety_reason = reason
            if not is_safe:
                # Unsafe: keep the current posture (do not execute the action) and mark the interception
                obs = self.get_observation()
                info = {"left_q8": None, "right_q8": None,
                        "safety_blocked": True, "safety_reason": reason}
                return obs, 0.0, False, info

        # Unpack: 6 joints + 1 gripper for each arm
        left_joints = a[:6]
        right_joints = a[7:13]
        left_grip = a[6]
        right_grip = a[13]

        # Gripper 1-dim -> piper 2 fingers
        l_j7, l_j8 = _gripper_to_fingers(left_grip)
        r_j7, r_j8 = _gripper_to_fingers(right_grip)

        # Assemble the 8 dof per arm and apply
        left_q = np.concatenate([left_joints, [l_j7, l_j8]])
        right_q = np.concatenate([right_joints, [r_j7, r_j8]])
        self._scene.set_arm_qpos("left", left_q)
        self._scene.set_arm_qpos("right", right_q)
        self._scene.step_physics(1)

        obs = self.get_observation()

        # ★ Task success check (xy 2-dim + z 1-dim)
        task_state = self.evaluate_task()
        reward = 1.0 if task_state["success"] else 0.0
        done = bool(task_state["success"])
        info = {"left_q8": left_q, "right_q8": right_q,
                "safety_blocked": False, "safety_reason": self._last_safety_reason,
                "task": task_state}
        return obs, reward, done, info

    # ---- Handover detection (lightweight, used by the handover_book task) ----

    def check_handover(
        self,
        object_name: str = "book",
        grip_eps: float = 0.02,       # gripper-closed criterion (gripper value < 0.02 = closed)
        reach_eps: float = 0.12,      # distance threshold from the object to the gripper (m); within this range the arm is considered to hold the object
    ) -> dict:
        """
        Detect the handover state: which arm currently holds the object, and whether a handover occurred.

        Logic (matching the handover_book task):
          - hold = object xy distance to an arm's end-effector < reach_eps and that arm's gripper is closed (gripper < grip_eps)
          - handover = held by arm A at the previous step and by arm B at the current step (A != B)

        Returns:
            {
              "holder": "left"|"right"|None,   # current holder
              "prev_holder": ...,               # holder at the previous step
              "handover_detected": bool,        # whether a handover was detected by this call
              "from_arm": str|None, "to_arm": str|None,
              "object_pos": np.ndarray|None,
            }
        """
        from collections import deque
        if not hasattr(self, "_holder_history"):
            self._holder_history: deque = deque(maxlen=2)
            self._prev_holder = None

        obj_pos = self._scene.get_object_pose(object_name)
        if obj_pos is None:
            return {"holder": None, "prev_holder": self._prev_holder,
                    "handover_detected": False, "from_arm": None, "to_arm": None,
                    "object_pos": None}

        # Determine the current holder
        holder = None
        for arm_name in ("left", "right"):
            arm = getattr(self._scene, f"_{arm_name}_arm")
            ee = arm.get_link("link6").get_pos()
            ee = ee.cpu().numpy() if hasattr(ee, "cpu") else np.asarray(ee)
            dist = float(np.linalg.norm(obj_pos[:2] - ee[:2]))   # xy distance
            q = self._scene.get_joint_positions(arm_name)
            gripper = float(q[6])                                 # gripper opening (joint7)
            if dist < reach_eps and gripper < grip_eps:
                holder = arm_name
                break

        handover = False
        from_arm, to_arm = None, None
        prev = getattr(self, "_prev_holder", None)
        if prev is not None and holder is not None and prev != holder:
            handover = True
            from_arm, to_arm = prev, holder

        self._prev_holder = holder
        return {
            "holder": holder,
            "prev_holder": prev,
            "handover_detected": handover,
            "from_arm": from_arm,
            "to_arm": to_arm,
            "object_pos": obj_pos,
        }

    # ---- Task success check (xy 2-dim distance + z 1-dim height, matching the official Checker) ----

    def evaluate_task(
        self,
        object_name: str = "book",
        target_name: str = "bookend",
        # Grasp/handover check parameters (3-dim auxiliary, but the main criterion is the holder state)
        grip_eps: float = 0.02,
        reach_eps: float = 0.12,
        # Place check: xy 2-dim distance range (matching the official PLACE_THRESHOLD)
        place_xy_min: float = 0.15,
        place_xy_max: float = 0.20,
        # Place check: z 1-dim height range (matching the official HEIGHT)
        place_z_min: float = 0.80,
        place_z_max: float = 0.88,
    ) -> dict:
        """
        Evaluate the three phases of the handover_book task (xy 2-dim + z 1-dim, consistent with the official Checker).

        Phases:
          1. grasp   : book held by the left arm (holder check of check_handover)
          2. handover: book goes from left -> right (handover detection)
          3. place   : book xy distance to bookend in [place_xy_min, place_xy_max]
                       and book z in [place_z_min, place_z_max]

        Returns:
            {
              "phase": "idle"|"grasping"|"handover"|"placing"|"done",
              "grasp_done": bool, "handover_done": bool, "place_done": bool,
              "success": bool,
              "book_pos": (3,), "bookend_pos": (3,),
              "xy_distance": float, "book_z": float,
            }
        """
        book_pos = self._scene.get_object_pose(object_name)
        bookend_pos = self._scene.get_object_pose(target_name)

        result = {
            "phase": "idle",
            "grasp_done": False, "handover_done": False, "place_done": False,
            "success": False,
            "book_pos": book_pos, "bookend_pos": bookend_pos,
            "xy_distance": None, "book_z": None,
        }
        if book_pos is None or bookend_pos is None:
            return result

        # xy 2-dim distance + z 1-dim height
        xy_dist = float(np.linalg.norm(book_pos[:2] - bookend_pos[:2]))
        book_z = float(book_pos[2])
        result["xy_distance"] = xy_dist
        result["book_z"] = book_z

        # Phase 1+2: holder / handover (provided by check_handover)
        h = self.check_handover(object_name=object_name, grip_eps=grip_eps, reach_eps=reach_eps)
        grasp_done = h["holder"] is not None
        handover_done = bool(h["handover_detected"]) or (
            h["holder"] == "right" and h["prev_holder"] == "left"
        )

        # Phase 3: place (xy + z dual criteria, both must hold)
        place_done = (
            place_xy_min <= xy_dist <= place_xy_max
            and place_z_min <= book_z <= place_z_max
        )

        result["grasp_done"] = grasp_done
        result["handover_done"] = handover_done
        result["place_done"] = place_done

        # Phase advancement
        if place_done:
            result["phase"] = "done"
            result["success"] = True
        elif handover_done:
            result["phase"] = "placing"
        elif grasp_done:
            result["phase"] = "handover" if h["holder"] == "right" else "grasping"
        else:
            result["phase"] = "idle"

        return result

    # ---- Observation ----
    def get_observation(self) -> dict:
        """Build the SmolVLA input (14-dim state + 3 cameras, torch Tensor CHW, consistent with the LeRobotDataset frames)."""
        import torch

        def _chw(img: np.ndarray) -> torch.Tensor:
            """(H,W,3) uint8 -> (3,H,W) float32 CHW torch.Tensor (0-1)."""
            arr = np.ascontiguousarray(np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0)
            return torch.from_numpy(arr)

        state = np.ascontiguousarray(self._scene.get_bimanual_state()).astype(np.float32)
        return {
            "observation.state": torch.from_numpy(state),
            "observation.images.head_cam": _chw(self._scene.get_image("head_cam")),
            "observation.images.left_cam": _chw(self._scene.get_image("left_wrist_cam")),
            "observation.images.right_cam": _chw(self._scene.get_image("right_wrist_cam")),
            "task": self._task,
        }

    # ---- Properties ----
    @property
    def scene(self) -> Optional[BimanualScene]:
        return self._scene

    @property
    def task(self) -> str:
        return self._task
