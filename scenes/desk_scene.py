"""
书桌整理 — Genesis 仿真场景（真实 3D 模型版）。

Franka Panda 6-DOF + 1-DOF 线性滑轨，0.9m×0.6m 桌面。
每次 reset() 域随机化物体位置/旋转。
"""

import random
import numpy as np
import torch
from typing import Optional
from dataclasses import dataclass

from scenes.objects import DeskObject, OBJECT_CATALOG, TargetZone, TARGET_ZONES


@dataclass
class SceneConfig:
    table_size: tuple = (0.9, 0.6, 0.05)
    table_position: tuple = (0.0, 0.0, 0.0)    # 与滑轨中心对齐 (x=0)
    rail_length: float = 1.0
    rail_position: tuple = (0.0, -0.5, 0.0)
    num_objects: tuple = (6, 10)
    spawn_range_x: tuple = (-0.35, 0.35)       # 桌面 x 范围内
    spawn_range_y: tuple = (-0.15, 0.15)
    max_rotation_xy: float = 0.3
    gap: float = 0.01
    settle_steps: int = 8
    max_placement_retries: int = 50
    # ---- 相机 ----
    cam_top_pos: tuple = (0.0, 0.0, 1.5)       # OBS_IMAGE_1: 俯视
    cam_top_lookat: tuple = (0.0, 0.0, 0.05)
    cam_side_pos: tuple = (0.0, 1.0, 0.8)       # OBS_IMAGE_2: 侧视
    cam_side_lookat: tuple = (0.0, 0.0, 0.40)
    cam_fov: float = 50.0
    cam_resolution: tuple = (640, 480)
    sim_dt: float = 0.002
    gravity: tuple = (0.0, 0.0, -9.81)


@dataclass
class SpawnedObject:
    obj: DeskObject
    genesis_entity: object
    target_zone: str
    position: np.ndarray
    color: tuple
    local_aabb_half: np.ndarray = None   # 局部坐标系 OBB 半轴 (3,), 用于 OBB 抓取规划


class DeskScene:

    def __init__(self, config: Optional[SceneConfig] = None):
        self.config = config or SceneConfig()
        self._scene = None
        self._robot = None
        self._cam_top = None
        self._cam_side = None
        self._built = False
        self._pool: list[tuple[DeskObject, object]] = []
        self.spawned_objects: list[SpawnedObject] = []

    # ================================================================
    # 构建（entity 全部在 scene.build() 之前创建）
    # ================================================================

    def build(self) -> None:
        if self._built:
            return
        import genesis as gs
        self._gs = gs
        try:
            gs.destroy()
        except Exception:
            pass
        gs.init(backend=gs.gpu, precision="32")
        cfg = self.config

        self._scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=cfg.sim_dt, gravity=cfg.gravity),
            vis_options=gs.options.VisOptions(ambient_light=(0.4, 0.4, 0.4)),
            renderer=gs.renderers.Rasterizer(),
            show_viewer=False,
        )

        self._scene.add_entity(gs.morphs.Plane())

        self._scene.add_entity(
            gs.morphs.Box(pos=cfg.table_position, size=cfg.table_size, fixed=True),
            surface=gs.surfaces.Rough(color=(0.55, 0.35, 0.15, 1.0)),
        )

        self._scene.add_entity(
            gs.morphs.Box(pos=cfg.rail_position, size=(cfg.rail_length, 0.02, 0.02), fixed=True),
            surface=gs.surfaces.Metal(),
        )

        # 目标区：笔筒（Mesh 固定）
        for zone in TARGET_ZONES:
            p = list(zone.base_position)
            p[0] += random.uniform(-zone.random_range, zone.random_range)
            p[1] += random.uniform(-zone.random_range, zone.random_range)
            self._scene.add_entity(
                gs.morphs.Mesh(file=zone.mesh_path, pos=p, scale=1.0, fixed=True),
            )

        # 预创建物体池（混合：MJCF + Box/Cylinder）
        HIDE = (0.0, -5.0, -1.0)
        for obj_def in OBJECT_CATALOG:
            if obj_def.obj_type == "mjcf":
                e = self._scene.add_entity(
                    gs.morphs.MJCF(file=obj_def.path, pos=HIDE),
                )
            elif obj_def.obj_type == "cylinder":
                mat = gs.materials.Rigid(friction=obj_def.friction) if obj_def.friction else None
                e = self._scene.add_entity(
                    gs.morphs.Cylinder(pos=HIDE, radius=obj_def.size[0], height=obj_def.size[2]),
                    material=mat,
                    surface=gs.surfaces.Rough(color=obj_def.color),
                )
            else:  # box
                e = self._scene.add_entity(
                    gs.morphs.Box(pos=HIDE, size=obj_def.size),
                    surface=gs.surfaces.Rough(color=obj_def.color),
                )
            self._pool.append((obj_def, e))

        # Franka
        self._robot = self._scene.add_entity(
            gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml", pos=(0.0, -0.5, 0.0)),
        )

        # 双相机（top + side, 对应 SmolVLA OBS_IMAGE_1/3）
        self._cam_top = self._scene.add_camera(
            res=cfg.cam_resolution, pos=cfg.cam_top_pos,
            lookat=cfg.cam_top_lookat, fov=cfg.cam_fov,
        )
        self._cam_side = self._scene.add_camera(
            res=cfg.cam_resolution, pos=cfg.cam_side_pos,
            lookat=cfg.cam_side_lookat, fov=cfg.cam_fov,
        )

        self._scene.build()
        self._built = True

    # ================================================================
    # 域随机化（AABB 接地 + 大优先扫描线 + 物理落定 + 自检）
    # ================================================================

    def reset(self) -> list[SpawnedObject]:
        if not self._built:
            self.build()
        gs = self._gs
        cfg = self.config

        table_top = cfg.table_position[2] + cfg.table_size[2] / 2
        # 白名单过滤: 只从指定物体集合里选 (None = 全部)
        pool_idx_all = list(range(len(self._pool)))
        if getattr(cfg, "object_whitelist", None):
            pool_idx_all = [i for i in pool_idx_all if self._pool[i][0].name in cfg.object_whitelist]
        hi = min(cfg.num_objects[1], len(pool_idx_all))
        lo = min(cfg.num_objects[0], hi)   # 白名单物体少于下限时 clamp, 避免 randint 空范围
        num = random.randint(lo, hi)
        idxs = random.sample(pool_idx_all, num)

        # 大物体优先排序：MJCF 实体通常比圆柱/方块大
        HIDE = torch.tensor([0.0, -5.0, -1.0], dtype=torch.float32, device=gs.device)
        for i in set(range(len(self._pool))) - set(idxs):
            _, e = self._pool[i]
            e.set_pos(HIDE)

        selected = [(idx, *self._pool[idx]) for idx in idxs]
        _order = {"mjcf": 3, "cylinder": 2, "box": 1}
        selected.sort(key=lambda t: _order.get(t[1].obj_type, 0), reverse=True)

        placed: list[tuple[float, float, float]] = []  # (x, y, r)
        spawned: list[SpawnedObject] = []

        for pool_idx, obj, e in selected:
            # 先归位 identity 测局部 AABB (OBB 半轴), 供抓取规划用
            _idq = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=gs.device)
            e.set_quat(_idq.unsqueeze(0))
            _lo, _hi = e.get_AABB()
            local_half = ((_hi - _lo) / 2.0).cpu().numpy().squeeze()

            # 旋转
            if obj.lying:
                # 横躺沿 x 轴 (绕 y 转 90°): 笔轴向 x, 夹爪沿 y 开合夹住直径
                # rz 小扰动 ±30°, 避免轴向偏到 y 方向夹不住
                rx, ry = 0.0, np.pi / 2.0
                rz = random.uniform(-np.pi / 6, np.pi / 6)
            elif obj.can_tip_over:
                rx = random.uniform(0, cfg.max_rotation_xy) * random.choice([-1, 1])
                ry = random.uniform(0, cfg.max_rotation_xy) * random.choice([-1, 1])
                rz = random.uniform(0, 2 * np.pi)
            else:
                rx = ry = 0.0
                rz = random.uniform(0, 2 * np.pi)
            quat = gs.utils.geom.xyz_to_quat(
                torch.tensor([rx, ry, rz], dtype=torch.float32, device=gs.device),
            )
            e.set_quat(quat.unsqueeze(0))

            # 静态足迹半径（不取 AABB，避免物理同步开销）；用实测局部半轴
            r = self._static_footprint(obj, local_half=local_half)

            x, y = self._try_place(placed, r, cfg)
            z = table_top + obj.z_offset + 0.005  # 略高桌面，靠落定下沉

            pos_t = torch.tensor([x, y, z], dtype=torch.float32, device=gs.device)
            e.set_pos(pos_t)
            e.zero_all_dofs_velocity()

            placed.append((x, y, r))
            spawned.append(SpawnedObject(
                obj=obj, genesis_entity=e, target_zone=obj.target_zone,
                position=np.array([x, y, z]), color=(1, 1, 1, 1),
                local_aabb_half=local_half,
            ))

        self.spawned_objects = spawned

        # 轴3：物理落定
        for _ in range(cfg.settle_steps):
            self._scene.step()

        for s in spawned:
            pos = s.genesis_entity.get_pos()
            if hasattr(pos, "cpu"):
                pos = pos.cpu().numpy().squeeze()
            else:
                pos = np.array(pos).squeeze()
            s.position = pos

        self._self_check(table_top)
        return spawned

    # ---- AABB helpers ----

    def _try_place(
        self, placed: list[tuple[float, float, float]], r: float, cfg,
    ) -> tuple[float, float]:
        """拒绝采样 — 大优先，减小重试次数。"""
        for _ in range(cfg.max_placement_retries):
            x = random.uniform(*cfg.spawn_range_x)
            y = random.uniform(*cfg.spawn_range_y)
            ok = True
            for px, py, pr in placed:
                if np.hypot(x - px, y - py) < r + pr + cfg.gap:
                    ok = False
                    break
            if ok:
                return x, y
        # fallback: gap 减半
        for _ in range(cfg.max_placement_retries):
            x = random.uniform(*cfg.spawn_range_x)
            y = random.uniform(*cfg.spawn_range_y)
            ok = True
            for px, py, pr in placed:
                if np.hypot(x - px, y - py) < r + pr + cfg.gap * 0.5:
                    ok = False
                    break
            if ok:
                return x, y
        return random.uniform(*cfg.spawn_range_x), random.uniform(*cfg.spawn_range_y)

    def _static_footprint(self, obj: DeskObject, local_half=None) -> float:
        """基于物体类型的旋转后 xy 投影包围半径（不调 get_AABB，避免物理同步）。

        必须覆盖"旋转后的实际 xy 占据"，否则横躺笔/大 MJCF 会与邻居重叠:
        - cylinder lying: 绕 y 90° 后沿 x 占半长 height/2 → 取 max(radius, height/2)
        - box: 绕 z 旋转 xy 投影不变 → max(w, d)/2
        - mjcf: 用 reset 实测局部半轴 → 平放 xy 对角线/2, 保守取 max(对角, 厚半轴)
        """
        if obj.obj_type == "cylinder":
            if obj.lying:
                return max(obj.size[0], obj.size[2] / 2) + 0.005
            return obj.size[0] + 0.005          # radius + padding
        elif obj.obj_type == "box":
            return max(obj.size[0], obj.size[1]) / 2 + 0.005
        else:  # mjcf — 用实测局部半轴 (覆盖书/剪刀/DVD 不同尺寸, 不再固定 0.06)
            if local_half is not None:
                h = np.asarray(local_half, dtype=np.float64)
                return float(max(np.hypot(h[0], h[1]), h[2])) + 0.005
            return 0.06

    def _self_check(self, table_top: float, eps: float = 0.005) -> None:
        """穿模自检：低于桌面警告 + 两两重叠警告。"""
        for s in self.spawned_objects:
            aabb = s.genesis_entity.get_AABB()
            lo = aabb[0].cpu().numpy() if hasattr(aabb[0], "cpu") else np.array(aabb[0])
            if float(lo[2]) < table_top - eps:
                print(f"⚠️ {s.obj.name} 低于桌面: z_min={lo[2]:.4f}")

        for i in range(len(self.spawned_objects)):
            for j in range(i + 1, len(self.spawned_objects)):
                a = self.spawned_objects[i].genesis_entity.get_AABB()
                b = self.spawned_objects[j].genesis_entity.get_AABB()
                alo = a[0].cpu().numpy() if hasattr(a[0], "cpu") else np.array(a[0])
                ahi = a[1].cpu().numpy() if hasattr(a[1], "cpu") else np.array(a[1])
                blo = b[0].cpu().numpy() if hasattr(b[0], "cpu") else np.array(b[0])
                bhi = b[1].cpu().numpy() if hasattr(b[1], "cpu") else np.array(b[1])

                ox = max(0.0, float(min(ahi[0], bhi[0]) - max(alo[0], blo[0])))
                oy = max(0.0, float(min(ahi[1], bhi[1]) - max(alo[1], blo[1])))
                if ox > eps and oy > eps:
                    print(f"⚠️ {self.spawned_objects[i].obj.name} ↔ "
                          f"{self.spawned_objects[j].obj.name}: 重叠 {ox:.3f}×{oy:.3f}m")

    # ================================================================
    # 滑轨
    # ================================================================

    def move_rail(self, x: float) -> None:
        cfg = self.config
        x = max(0.0, min(cfg.rail_length, x))
        self._robot.set_pos(
            torch.tensor([x - cfg.rail_length / 2, cfg.rail_position[1], cfg.rail_position[2] + 0.02],
                         dtype=torch.float32, device=self._gs.device).unsqueeze(0))

    def get_rail_position(self) -> float:
        pos = self._robot.get_pos()
        if hasattr(pos, "cpu"):
            pos = pos.cpu().numpy()
        return float(pos[0] + self.config.rail_length / 2)

    # ================================================================
    # 感知
    # ================================================================

    def get_image(self, cam: str = "side") -> np.ndarray:
        camera = self._cam_side if cam == "side" else self._cam_top
        rgb, _, _, _ = camera.render(rgb=True, antialiasing=True, force_render=True)
        return rgb

    def get_all_images(self) -> dict[str, np.ndarray]:
        """返回 top 和 side 两个相机的图像."""
        return {
            "top": self.get_image("top"),
            "side": self.get_image("side"),
        }

    def get_joint_state(self) -> dict:
        qpos = self._robot.get_qpos()
        qvel = self._robot.get_dofs_velocity()
        if hasattr(qpos, "cpu"):
            qpos = qpos.cpu().numpy()
        if hasattr(qvel, "cpu"):
            qvel = qvel.cpu().numpy()
        return {
            "joint_positions": np.array(qpos[:6]),
            "joint_velocities": np.array(qvel[:6]),
            "rail_position": self.get_rail_position(),
        }

    def get_entity_poses(self) -> dict[str, np.ndarray]:
        poses = {}
        for s in self.spawned_objects:
            pos = s.genesis_entity.get_pos()
            if hasattr(pos, "cpu"):
                pos = pos.cpu().numpy()
            poses[s.obj.name] = pos
        return poses

    # ================================================================
    # 控制
    # ================================================================

    def send_action(self, action: np.ndarray) -> None:
        cur = self._robot.get_qpos()
        if hasattr(cur, "cpu"):
            cur = cur.cpu().numpy()
        target = np.array(cur[:6]) + action
        self._robot.control_dofs_position(target, list(range(6)))

    def step_physics(self) -> None:
        self._scene.step()
