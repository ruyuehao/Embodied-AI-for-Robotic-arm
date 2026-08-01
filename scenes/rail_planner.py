"""独立滑轨逻辑 (RailPlanner).

设计原则
========
- 滑轨 (linear rail) 只负责"把机械臂 base 沿 x 平移", 让目标点落在臂的可达区。
- **绝不进入 IK 求解器**: IK 保持原版世界系解算 (base 被 move_rail 移动后,
  Genesis 的 inverse_kinematics 会自动考虑 base 世界位姿), 因此本类不修改
  ik() 的任何参数、dofs 或 init_qpos。
- rail 切换时机由调用方控制: 只在机械臂处于安全高度 (物体已被提起/未接触桌面)
  时移动, 避免平移 base 时碰倒物体。

物理模型
========
- scene.move_rail(x): x 是行程坐标 ∈ [0, rail_length] (rail_length=1.0)。
- 机械臂 base 的世界 x = x - rail_length/2 (rail_position[0]=0 时)。
- 世界点 X 相对 base 的 x 距离 = X - (x - rail_length/2)。
  要让 X 落在 base 前方 ARM_REF 米处:
      X - x + rail_length/2 = ARM_REF
      x = X - ARM_REF + rail_length/2          (clamp 到 [0, rail_length])

用法
====
    rail = RailPlanner(scene)
    rail.move_to_grasp(gx)   # 抓取段: 物体落在臂前方 ARM_REF
    # ... 执行 grasp 段轨迹 ...
    rail.move_to_place(tx)   # 放置段: 笔筒落在臂前方 ARM_REF (此时物体已提到安全高度)
    # ... 执行 place 段轨迹 ...

依赖: 仅 numpy; 通过 scene.move_rail / scene.get_rail_position 与场景交互。
"""
from __future__ import annotations

import numpy as np


class RailPlanner:
    """独立滑轨控制器: 移动 base, 不污染 IK 求解。"""

    #: 滑轨行程长度 (与 SceneConfig.rail_length 一致)
    RAIL_LENGTH: float = 1.0

    #: 目标点相对 base 的理想前方距离 (m)。Franka 臂总长约 0.85m,
    #: 0.45 落在可达舒适区; 物体 y 差 ≤0.55 时 IK 必可解。
    ARM_REF: float = 0.45

    def __init__(self, scene) -> None:
        self.scene = scene
        self.x = float(scene.get_rail_position())  # 当前行程 [0, RAIL_LENGTH]

    # ---- 行程 → 世界坐标换算 ----

    def base_world_x(self, x: float | None = None) -> float:
        """行程 x 对应的 base 世界 x."""
        x = self.x if x is None else x
        return float(x - self.RAIL_LENGTH / 2)

    def world_to_travel(self, world_x: float) -> float:
        """世界点 world_x → 落在 base 前方 ARM_REF 处的行程坐标 (clamp 后)."""
        return float(
            np.clip(
                world_x - self.ARM_REF + self.RAIL_LENGTH / 2,
                0.0,
                self.RAIL_LENGTH,
            )
        )

    # ---- 移动 ----

    def move_to_world(self, world_x: float) -> float:
        """移动 base, 使世界点 world_x 落在 base 前方 ARM_REF 处. 返回行程."""
        self.x = self.world_to_travel(world_x)
        self.scene.move_rail(self.x)
        return self.x

    def move_to_grasp(self, grasp_x: float) -> float:
        """抓取段: 对准抓取点 x (物体)."""
        return self.move_to_world(grasp_x)

    def move_to_place(self, place_x: float) -> float:
        """放置段: 对准放置点 x (笔筒/堆叠区). 调用前物体须已在安全高度."""
        return self.move_to_world(place_x)

    def align_current(self) -> float:
        """把 rail 移到当前已计算的行程 (幂等, 用于轨迹执行前复位)."""
        self.scene.move_rail(self.x)
        return self.x
