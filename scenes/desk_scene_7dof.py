"""
7-DOF Franka + 导轨 DeskScene（保留原 desk_scene.py 不动）。

特性:
  - Franka: 7 arm DOF + 2 finger DOF = 9 total + 1 rail
  - action: 9D (7 arm + 1 rail + 1 gripper)
  - obs.state: 7 arm joints + 1 rail = 8D
  - IK-ready: get_end_effector() → hand link
"""

from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

# ---- 复用原 DeskScene 的对象/目标区定义 ----
from .objects import OBJECT_CATALOG, TARGET_ZONES, DeskObject
from .desk_scene import SpawnedObject  # noqa: F401


@dataclass
class SceneConfig7DoF:
    # ---- 桌面 & 导轨 ----
    table_size: tuple = (0.9, 0.6, 0.05)
    table_position: tuple = (0.0, 0.0, 0.0)
    rail_length: float = 1.0
    rail_position: tuple = (0.0, -0.5, 0.0)
    # ---- 域随机化 ----
    num_objects: tuple = (6, 10)
    spawn_range_x: tuple = (-0.20, 0.20)   # 避开目标区(笔筒/tray/书堆), 只在桌面中央区
    # y 范围必须保证可达: base y=-0.5, 物体 y 差 ≤0.55 才能被 IK 解出
    # (0.55² + z² < 0.855² 臂展), 之前 y=0.09 差 0.59 导致 IK 不可达
    spawn_range_y: tuple = (-0.05, 0.05)
    object_whitelist: Optional[set] = None  # 只 spawn 这些物体 (None = 全部)
    max_rotation_xy: float = 0.3
    gap: float = 0.01
    settle_steps: int = 8
    max_placement_retries: int = 50
    # ---- 相机 ----
    cam_top_pos: tuple = (0.0, -0.15, 2.0)    # 抬高+后移, 完整俯拍导轨+机械臂
    cam_top_lookat: tuple = (0.0, -0.15, 0.05)
    cam_side_pos: tuple = (1.7, 0.0, 1.0)     # 侧面 (x 方向): 看清夹爪开合 + 沿导轨移动
    cam_side_lookat: tuple = (0.0, -0.1, 0.35)
    cam_fov: float = 55.0
    cam_resolution: tuple = (640, 480)
    # ---- 物理 ----
    sim_dt: float = 0.01     # 官方 grasp 示例用 dt=0.01; 0.002 太慢, 机械臂收敛不完
    gravity: tuple = (0.0, 0.0, -9.81)


class DeskScene7DoF:
    """7-DOF Franka + 导轨版桌面场景。"""

    def __init__(self, config: Optional[SceneConfig7DoF] = None):
        self.config = config or SceneConfig7DoF()
        self._built = False
        self._pool: list[tuple[DeskObject, object]] = []
        self.spawned_objects: list = []
        self._gs = None

    # ================================================================
    # Build
    # ================================================================

    def build(self) -> None:
        import genesis as gs

        try:
            gs.destroy()
        except Exception:
            pass
        gs.init(backend=gs.gpu, precision="32")
        self._gs = gs
        cfg = self.config

        self._scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=cfg.sim_dt, gravity=cfg.gravity),
            vis_options=gs.options.VisOptions(ambient_light=(0.4, 0.4, 0.4)),
            renderer=gs.renderers.Rasterizer(),
            show_viewer=False,
        )

        self._scene.add_entity(gs.morphs.Plane())

        # 桌面
        self._scene.add_entity(
            gs.morphs.Box(pos=cfg.table_position, size=cfg.table_size, fixed=True),
            surface=gs.surfaces.Rough(color=(0.55, 0.35, 0.15, 1.0)),
        )

        # 导轨
        self._scene.add_entity(
            gs.morphs.Box(
                pos=cfg.rail_position,
                size=(cfg.rail_length, 0.02, 0.02),
                fixed=True,
            ),
            surface=gs.surfaces.Metal(),
        )

        # 目标区：笔筒(Mesh) + 托盘/书堆(Box 垫板)
        # 注意: 位置有域随机化扰动, 放置逻辑必须读取这里存的实际位置, 不能硬编码
        self._zone_positions: dict = {}   # name -> [x, y, z] 实际位置
        self._zone_mouth: dict = {}       # name -> 目标面/口部 z (m)
        self._zone_entities: dict = {}    # name -> 实体 (mesh 需 build 后测 AABB)
        self._zone_local_half: dict = {}  # name -> 局部 OBB 半轴 (旋转矩阵顶面用)
        for zone in TARGET_ZONES:
            p = list(zone.base_position)
            p[0] += random.uniform(-zone.random_range, zone.random_range)
            p[1] += random.uniform(-zone.random_range, zone.random_range)
            if zone.zone_type == "box":
                # 垫板: 半厚抬升到桌面顶面
                p[2] += zone.size[2] / 2
                self._scene.add_entity(
                    gs.morphs.Box(pos=p, size=zone.size, fixed=True),
                    surface=gs.surfaces.Rough(color=zone.color),
                )
                self._zone_positions[zone.name] = p
                self._zone_mouth[zone.name] = p[2] + zone.size[2] / 2
            else:
                e = self._scene.add_entity(
                    gs.morphs.Mesh(file=zone.mesh_path, pos=p, scale=zone.scale, fixed=True),
                    surface=gs.surfaces.Rough(color=(0.2, 0.6, 0.3, 1.0)),
                )
                self._zone_positions[zone.name] = p
                self._zone_entities[zone.name] = e
                self._zone_mouth[zone.name] = None   # scene.build() 后测 AABB

        # 物体池
        HIDE = (0.0, -5.0, -1.0)
        for obj_def in OBJECT_CATALOG:
            if obj_def.obj_type == "mjcf":
                e = self._scene.add_entity(
                    gs.morphs.MJCF(file=obj_def.path, pos=HIDE, scale=obj_def.scale))
            elif obj_def.obj_type == "cylinder":
                mat = gs.materials.Rigid(friction=obj_def.friction) if obj_def.friction else None
                e = self._scene.add_entity(
                    gs.morphs.Cylinder(
                        pos=HIDE, radius=obj_def.size[0], height=obj_def.size[2],
                    ),
                    material=mat,
                    surface=gs.surfaces.Rough(color=obj_def.color),
                )
            else:
                e = self._scene.add_entity(
                    gs.morphs.Box(pos=HIDE, size=obj_def.size),
                    surface=gs.surfaces.Rough(color=obj_def.color),
                )
            self._pool.append((obj_def, e))

        # Franka 7-DOF
        self._robot = self._scene.add_entity(
            gs.morphs.MJCF(
                file="xml/franka_emika_panda/panda.xml",
                pos=(0.0, -0.5, 0.0),
            ),
        )

        # 固定双相机 (top + side)
        self._cam_top = self._scene.add_camera(
            res=cfg.cam_resolution, pos=cfg.cam_top_pos,
            lookat=cfg.cam_top_lookat, fov=cfg.cam_fov,
        )
        self._cam_side = self._scene.add_camera(
            res=cfg.cam_resolution, pos=cfg.cam_side_pos,
            lookat=cfg.cam_side_lookat, fov=cfg.cam_fov,
        )

        self._scene.build()

        # 测 mesh 目标区口部高度 (笔筒): 优先用实测口沿 (不含插笔), 否则 AABB 顶面
        for name, e in self._zone_entities.items():
            lo, hi = e.get_AABB()
            hi_z = hi.cpu().numpy() if hasattr(hi, "cpu") else np.array(hi)
            lo_z = lo.cpu().numpy() if hasattr(lo, "cpu") else np.array(lo)
            z_zone = next(z for z in TARGET_ZONES if z.name == name)
            if z_zone.mouth_local_z is not None:
                # 口沿 = mesh 基准 z + 实测口沿局部 z (笔筒身, 非插笔笔尖)
                self._zone_mouth[name] = float(self._zone_positions[name][2]) + z_zone.mouth_local_z
            else:
                self._zone_mouth[name] = float(np.squeeze(hi_z)[2])
            # fixed mesh quat=identity → AABB 尺寸 = 局部尺寸 (OBB 半轴)
            self._zone_local_half[name] = (np.squeeze(hi_z) - np.squeeze(lo_z)) / 2.0
        for nm, mz in self._zone_mouth.items():
            half_disp = self._zone_local_half.get(nm, "box垫板无半轴")
            print(f"   [目标区] {nm}: pos={self._zone_positions[nm]} 口面z={mz:.3f} 半轴={half_disp}")

        # Franka DOF 控制器配置
        # ★ 手指 KP/KV 提到 1000/30: 位置控制力=KP×目标超前, 原 KP=100 每帧超前1mm 只有 0.1N → 闭合 0.5cm/s 太慢;
        #   KP=1000 时力≈1-2N, 速度上限≈6cm/s, 能跟上插值且不挤飞 (夹住即停)
        KP = np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 1000, 1000], dtype=np.float32)
        KV = np.array([450, 450, 350, 350, 200, 200, 200, 30, 30], dtype=np.float32)
        FR_L = np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100], dtype=np.float32)
        FR_U = np.array([87, 87, 87, 87, 12, 12, 12, 100, 100], dtype=np.float32)
        all_dof = list(range(9))
        self._robot.set_dofs_kp(KP, all_dof)
        self._robot.set_dofs_kv(KV, all_dof)
        self._robot.set_dofs_force_range(FR_L, FR_U, all_dof)

        self._built = True

    # ================================================================
    # 域随机化 — 复用原 DeskScene 的 _reset 逻辑
    # ================================================================

    def reset(self) -> list:
        from .desk_scene import DeskScene as Orig

        # 借用原始 reset()
        orig = Orig.__new__(Orig)
        orig.config = self.config
        orig._built = True
        orig._gs = self._gs
        orig._scene = self._scene
        orig._pool = self._pool
        orig.spawned_objects = []
        orig._robot = self._robot
        result = orig.reset()
        self.spawned_objects = orig.spawned_objects

        # 重置机器人到固定 HOME 位姿 (机械臂不做域随机化, 每次起点一致)
        home = np.array([0, -0.3, 0, -2.2, 0, 2.0, 0.79, 0.04, 0.04], dtype=np.float32)
        self._robot.set_qpos(home)
        self._robot.zero_all_dofs_velocity()
        # 物理稳定: 控制器收敛到 HOME, 避免视频开头机械臂乱动
        for _ in range(20):
            self._robot.control_dofs_position(home, list(range(9)))
            self._scene.step()
        return result

    # ================================================================
    # 感知
    # ================================================================

    def get_image(self, cam: str = "side") -> np.ndarray:
        if cam == "top":
            camera = self._cam_top
        else:
            camera = self._cam_side
        rgb, _, _, _ = camera.render(rgb=True, antialiasing=True, force_render=True)
        return rgb

    def get_joint_state(self) -> dict:
        def _n(t):
            return t.cpu().numpy() if hasattr(t, "cpu") else np.array(t)

        return {
            "joint_positions": _n(self._robot.get_qpos())[:7].astype(np.float32),
            "joint_velocities": _n(self._robot.get_dofs_velocity())[:7].astype(np.float32),
            "rail_position": np.float32(self.get_rail_position()),
        }

    def get_end_effector(self):
        """返回 hand link，用于 IK."""
        return self._robot.get_link("hand")

    # ================================================================
    # 控制
    # ================================================================

    def send_action(self, action: np.ndarray) -> None:
        """
        9-DOF: [δarm1..δarm7, δrail, gripper_open]
        """
        def _n(t):
            return t.cpu().numpy() if hasattr(t, "cpu") else np.array(t)

        cur = _n(self._robot.get_qpos())  # 9D

        # arm: 7 DOF
        self._robot.control_dofs_position(cur[:7] + action[:7], list(range(7)))

        # rail
        self.move_rail(self.get_rail_position() + float(action[7]))

        # gripper
        f = np.array([float(action[8]), float(action[8])], dtype=np.float32)
        self._robot.control_dofs_position(f, [7, 8])

    def send_joint_target(self, target: np.ndarray) -> None:
        """直接设置 9D 关节目标（7 arm + 2 finger），用于 IK 轨迹回放."""
        self._robot.control_dofs_position(np.asarray(target, dtype=np.float32), list(range(9)))

    def send_arm_target(self, arm: np.ndarray) -> None:
        """只控制 7 个手臂关节 (手指另用 force/pos 控制)."""
        self._robot.control_dofs_position(np.array(arm, dtype=np.float32), list(range(7)))

    def send_finger_pos(self, p: float) -> None:
        """手指位置控制 (张开 0.04 / 闭合 0.0)."""
        self._robot.control_dofs_position(np.array([p, p], dtype=np.float32), [7, 8])

    def set_finger_force(self, f: float) -> None:
        """手指力控制: 负力 = 夹紧 (官方 grasp 示例做法).

        Franka 手指是 tendon 驱动, 位置控制不可靠, 闭合必须用 force.
        """
        self._robot.control_dofs_force(np.array([f, f], dtype=np.float32), [7, 8])

    def move_rail(self, x: float) -> None:
        cfg = self.config
        x = max(0.0, min(cfg.rail_length, x))
        self._robot.set_pos(
            torch.tensor(
                [x - cfg.rail_length / 2, cfg.rail_position[1],
                 cfg.rail_position[2] + 0.02],
                dtype=torch.float32, device=self._gs.device,
            ).unsqueeze(0),
        )

    def get_rail_position(self) -> float:
        pos = self._robot.get_pos()
        if hasattr(pos, "cpu"):
            pos = pos.cpu().numpy()
        return float(pos[0] + self.config.rail_length / 2)

    def step_physics(self, n: int = 1) -> None:
        """推进物理 n 步 (默认 1 步).

        每步 dt=0.01s。执行 IK 轨迹时建议 n=5 (每帧 0.05s 物理时间),
        否则 PD 控制器来不及收敛, 机械臂追不上轨迹。
        """
        for _ in range(n):
            self._scene.step()
