"""
BimanualScene — bimanual piper scene (for the FluxBisimData handover_book task).

Ported from FluxBisim (Isaac Sim) → Genesis:
  - Two arms: 2× piper (left/right), each arm has 6 revolute joints + 2 gripper fingers (8 dof)
  - Layout aligned with official robots.yaml: left arm base at [0.23956, +0.29974, 0.77633],
    right arm base at [0.23956, -0.29974, 0.77633]
  - Task: handover_book — book (grasped by left arm → handed to right arm → placed on bookend)
  - Objects approximated by primitives (book=flat box, bookend=vertical plate)
  - Cameras: head_cam (above base) + left/right wrist cams (attached to link6)

Usage:
    scene = BimanualScene(cfg)
    scene.build()
    scene.reset()
    rgb = scene.get_image("head_cam")
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

import genesis as gs

# ---- Paths ----
PIPER_MJCF = "/persistent/mine/scenes/piper/piper_clean.xml"   # stable version without actuator/stiffness

# Official robots.yaml dual-arm mounting positions (relative to base, in meters)
LEFT_ARM_POS = (0.23956, 0.29974, 0.77633)
RIGHT_ARM_POS = (0.23956, -0.29974, 0.77633)

# Official initial joint angles (6 arm joints + 2 gripper fingers; left arm joint1=-0.2, right arm +0.2)
LEFT_HOME = np.array([-0.2, 0.3491, -0.3491, 0.0, 0.1, 0.0, 0.035, -0.035])
RIGHT_HOME = np.array([0.2, 0.3491, -0.3491, 0.0, 0.1, 0.0, 0.035, -0.035])

# Official objects.yaml (handover_book): book/bookend world coordinates
BOOK_POS = (0.5, 0.2, 0.75)
BOOKEND_POS = (0.92, -0.35, 0.75)
# Randomization radius (tasks/handover_book.py)
BOOK_RADIUS = 0.02
BOOKEND_RADIUS = 0.01

# ============================================================
# Task object table (unified across 5 tasks; usd = official FluxBisimAssets model, falls back to primitives)
# Each object: dict(name, geom, size, color, pos, usd)
#   geom: "box"|"cylinder"|"sphere"|"capsule"  (fallback when usd is missing)
#   usd: official USD path (relative to mine/assets/fluxbisim/), loaded with priority
# ============================================================
FLUXBISIM_ASSETS = "/persistent/mine/assets/fluxbisim"

TASK_OBJECTS: dict[str, list[dict]] = {
    # close_box: yellow part (left arm) → blue box (right arm closes lid)
    "close_box": [
        dict(name="box", geom="box", size=(0.18, 0.14, 0.12), color=(0.2, 0.4, 0.8, 1.0),
             pos=(0.55, -0.25, 0.0), half_z=False),   # box.usd has no collision geom → fall back to primitive
        dict(name="nut", geom="box", size=(0.06, 0.06, 0.04), color=(0.9, 0.8, 0.1, 1.0),
             pos=(0.70, 0.15, 0.0), half_z=False,
             usd=f"{FLUXBISIM_ASSETS}/close_box/nut.usd"),
    ],
    # pick_place_banana: yellow banana (right arm) → pink plate
    "pick_place_banana": [
        dict(name="plate", geom="box", size=(0.22, 0.16, 0.015), color=(0.95, 0.6, 0.7, 1.0),
             pos=(0.62, -0.25, 0.0), half_z=False, usd_scale=100.0,
             usd=f"{FLUXBISIM_ASSETS}/pick_place_fruit/plate/base.usd"),
        dict(name="banana", geom="capsule", size=(0.16, 0.03), color=(0.9, 0.85, 0.1, 1.0),
             pos=(0.70, 0.15, 0.0), half_z=False,
             usd=f"{FLUXBISIM_ASSETS}/pick_place_fruit/banana/banana.usd"),
    ],
    # handover_book: red book (left arm) → handed to right arm → bookend
    "handover_book": [
        dict(name="book", geom="box", size=(0.24, 0.17, 0.02), color=(0.8, 0.1, 0.1, 1.0),
             pos=BOOK_POS, half_z=False, usd_scale=100.0,
             usd=f"{FLUXBISIM_ASSETS}/handover_book/book/book.usd"),
        dict(name="bookend", geom="box", size=(0.24, 0.02, 0.18), color=(0.3, 0.3, 0.35, 1.0),
             pos=BOOKEND_POS, half_z=False, fixed=True,   # bookend = fixed object
             usd=f"{FLUXBISIM_ASSETS}/handover_book/bookend/bookend.usd"),
    ],
    # pull_push_drawer: pull drawer (right arm) → place apple (left arm) → push back
    "pull_push_drawer": [
        dict(name="drawer", geom="box", size=(0.30, 0.24, 0.10), color=(0.45, 0.35, 0.25, 1.0),
             pos=(0.65, -0.28, 0.0), half_z=False),   # drawer.usd contains joints, fall back to primitive
        dict(name="apple", geom="sphere", size=(0.035,), color=(0.8, 0.2, 0.2, 1.0),
             pos=(0.70, 0.15, 0.0), half_z=False, usd_scale=100.0,
             usd=f"{FLUXBISIM_ASSETS}/pull_push_drawer/apple/apple.usd"),
    ],
    # screw_pitcher_lid: left holds pitcher → right screws on lid
    "screw_pitcher_lid": [
        dict(name="pitcher", geom="cylinder", size=(0.045, 0.13), color=(0.6, 0.7, 0.9, 1.0),
             pos=(0.58, -0.25, 0.0), half_z=False),   # pitcher.usd has no collision geom → fall back to primitive
        dict(name="lid", geom="cylinder", size=(0.055, 0.02), color=(0.3, 0.3, 0.35, 1.0),
             pos=(0.70, 0.15, 0.0), half_z=False,
             usd=f"{FLUXBISIM_ASSETS}/screw_pitcher_lid/PitcherLid/pitcherlid.usd"),
    ],
}

# Task object randomization radii
TASK_OBJECT_RADIUS: dict[str, float] = {
    "close_box": 0.015, "pick_place_banana": 0.015,
    "handover_book": 0.02, "pull_push_drawer": 0.015, "screw_pitcher_lid": 0.015,
}

# Cameras (isaacsim_env / config)
HEAD_CAM_POS = (0.23882, 0.0, 1.5)
WRIST_CAM_POS = (-0.06902, 0.00181, 0.04005)
CAM_RES = (640, 480)
CAM_FOV = 55.0


@dataclass
class BimanualSceneConfig:
    # world / physics
    table_size: tuple = (1.5, 0.8, 0.05)        # table top (length x width x thickness)
    table_pos: tuple = (0.0, 0.0, 0.75)          # table center (top surface = 0.75+0.025)
    sim_dt: float = 0.01
    # arms
    left_arm_pos: tuple = LEFT_ARM_POS
    right_arm_pos: tuple = RIGHT_ARM_POS
    left_home: np.ndarray = field(default_factory=lambda: LEFT_HOME.copy())
    right_home: np.ndarray = field(default_factory=lambda: RIGHT_HOME.copy())
    # task objects (primitive approximations, initially hidden below ground, placed on reset)
    task: str = "handover_book"     # close_box|pick_place_banana|handover_book|pull_push_drawer|screw_pitcher_lid
    use_objects: bool = True
    # cameras
    cam_res: tuple = CAM_RES
    cam_fov: float = CAM_FOV
    head_cam_pos: tuple = HEAD_CAM_POS
    wrist_cam_pos: tuple = WRIST_CAM_POS
    use_wrist_cams: bool = True
    # randomization
    seed: Optional[int] = None


class BimanualScene:
    """Bimanual piper scene: table + left/right piper + book/bookend + 3 cameras."""

    def __init__(self, cfg: Optional[BimanualSceneConfig] = None):
        self.cfg = cfg or BimanualSceneConfig()
        if self.cfg.seed is not None:
            random.seed(self.cfg.seed)
            np.random.seed(self.cfg.seed)
        self._scene = None
        self._left_arm = None
        self._right_arm = None
        self._objects: dict[str, object] = {}   # {object name: Genesis entity}
        self._object_defs: list[dict] = []      # definitions of the current task objects
        self._cams = {}
        self._built = False
        self._kin_mode = True        # kinematic replay mode: lock joints by set_qpos every step
        self._kin_target = {"left": None, "right": None}   # current target qpos (8,)

    # ---- build ----
    def build(self) -> None:
        gs.init(backend=gs.gpu, precision="32")
        self._scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.cfg.sim_dt, gravity=(0, 0, -9.81)),
            vis_options=gs.options.VisOptions(ambient_light=(0.6, 0.6, 0.6)),
            renderer=gs.renderers.Rasterizer(),
            show_viewer=False,
        )

        # ground
        self._scene.add_entity(gs.morphs.Plane())

        # table (top surface = table_pos.z + half_thickness)
        self._scene.add_entity(
            gs.morphs.Box(pos=self.cfg.table_pos, size=self.cfg.table_size, fixed=True),
            surface=gs.surfaces.Rough(color=(0.55, 0.45, 0.3, 1.0)),
        )

        # bimanual piper (MJCF fixed base)
        self._left_arm = self._scene.add_entity(
            gs.morphs.MJCF(file=PIPER_MJCF, pos=self.cfg.left_arm_pos),
            surface=gs.surfaces.Rough(color=(0.79, 0.82, 0.93, 1.0)),
        )
        self._right_arm = self._scene.add_entity(
            gs.morphs.MJCF(file=PIPER_MJCF, pos=self.cfg.right_arm_pos),
            surface=gs.surfaces.Rough(color=(0.79, 0.82, 0.93, 1.0)),
        )

        # task objects (primitive approximations, initially hidden below ground, placed on reset)
        self._object_defs = list(TASK_OBJECTS.get(self.cfg.task, TASK_OBJECTS["handover_book"]))
        if self.cfg.use_objects:
            for obj_def in self._object_defs:
                entity = self._add_object_geom(obj_def, hide=True)
                self._objects[obj_def["name"]] = entity

        # cameras (created before build; wrist cams attached to link6 after build)
        self._cams["head_cam"] = self._scene.add_camera(
            res=self.cfg.cam_res, pos=self.cfg.head_cam_pos,
            lookat=(0.5, 0.0, 0.75), fov=self.cfg.cam_fov,
        )
        if self.cfg.use_wrist_cams:
            for arm_name in ("left", "right"):
                self._cams[f"{arm_name}_wrist_cam"] = self._scene.add_camera(
                    res=self.cfg.cam_res, pos=self.cfg.head_cam_pos,
                    lookat=(0.5, 0.0, 0.75), fov=self.cfg.cam_fov,
                )

        self._scene.build()
        self._built = True

        # attach wrist cams to link6
        if self.cfg.use_wrist_cams:
            for arm_name, arm in (("left", self._left_arm), ("right", self._right_arm)):
                link6 = arm.get_link("link6")
                cam = self._cams[f"{arm_name}_wrist_cam"]
                offset_T = gs.utils.geom.pos_lookat_up_to_T(
                    torch.tensor(self.cfg.wrist_cam_pos, dtype=gs.tc_float, device=gs.device),
                    torch.tensor((0.3, 0.0, 0.0), dtype=gs.tc_float, device=gs.device),
                    torch.tensor((0.0, 0.0, 1.0), dtype=gs.tc_float, device=gs.device),
                )
                cam.attach(rigid_link=link6, offset_T=offset_T)

        # initial pose (kinematic lock) + place objects
        self.reset()

    # ---- reset ----
    def reset(self) -> None:
        """Return to HOME + place objects (with randomization). Both arms kinematically locked."""
        self._kin_target["left"] = torch.tensor(self.cfg.left_home, dtype=gs.tc_float, device=gs.device)
        self._kin_target["right"] = torch.tensor(self.cfg.right_home, dtype=gs.tc_float, device=gs.device)
        self._left_arm.set_qpos(self._kin_target["left"])
        self._right_arm.set_qpos(self._kin_target["right"])

        # place task objects (with randomization), relative=False absolute coords; align AABB bottom with table top
        top_z = self.cfg.table_pos[2] + self.cfg.table_size[2] / 2
        radius = TASK_OBJECT_RADIUS.get(self.cfg.task, 0.015)
        for obj_def in self._object_defs:
            entity = self._objects.get(obj_def["name"])
            if entity is None:
                continue
            px, py, pz = obj_def["pos"]
            px += random.uniform(-radius, radius)
            py += random.uniform(-radius, radius)
            z = self._object_z_on_table(entity, top_z)
            entity.set_pos((px, py, z), relative=False, zero_velocity=True)

        self.step_physics(20)

    # ---- object geometry utilities ----

    def _object_z_on_table(self, entity, top_z: float) -> float:
        """Compute object placement height: align entity AABB bottom with table top surface (accurate for both USD and primitives)."""
        try:
            lo, hi = entity.get_AABB()
            lo = lo.cpu().numpy() if hasattr(lo, "cpu") else np.asarray(lo)
            hi = hi.cpu().numpy() if hasattr(hi, "cpu") else np.asarray(hi)
            bottom = float(lo[2])
            return float(top_z - bottom)   # lift = table top - AABB bottom
        except Exception:
            # fallback: use half-height of the primitive size
            obj_def = next((d for d in self._object_defs if entity in (self._objects.get(d["name"]),)), None)
            if obj_def is None:
                return float(top_z)
            geom, size = obj_def["geom"], obj_def["size"]
            if geom == "box":
                half = size[2] / 2
            elif geom == "cylinder":
                half = size[1] / 2
            elif geom == "capsule":
                half = size[1]
            elif geom == "sphere":
                half = size[0]
            else:
                half = 0.0
            return float(top_z + half)

    def _add_object_geom(self, obj_def: dict, hide: bool = False):
        """Create the object entity. Load the official USD first (usd field and file exists), otherwise use primitives.
        When fixed=True the object is static (target/fixed object, e.g. bookend/drawer)."""
        import os
        fixed = obj_def.get("fixed", False)
        usd_path = obj_def.get("usd")
        if usd_path and os.path.exists(usd_path):
            pos = (0.0, -5.0, 0.0) if hide else (obj_def["pos"][0], obj_def["pos"][1], 0.0)
            usd_scale = obj_def.get("usd_scale", 1.0)
            return self._scene.add_entity(
                gs.morphs.USD(file=usd_path, pos=pos, fixed=fixed, scale=usd_scale),
                surface=gs.surfaces.Rough(),
            )
        geom, size, color = obj_def["geom"], obj_def["size"], obj_def["color"]
        pos = (0.0, -5.0, 0.0) if hide else (obj_def["pos"][0], obj_def["pos"][1], 0.0)
        if geom == "box":
            return self._scene.add_entity(
                gs.morphs.Box(pos=pos, size=size),
                surface=gs.surfaces.Rough(color=color),
            )
        if geom == "cylinder":
            return self._scene.add_entity(
                gs.morphs.Cylinder(pos=pos, radius=size[0], height=size[1]),
                surface=gs.surfaces.Rough(color=color),
            )
        if geom == "sphere":
            return self._scene.add_entity(
                gs.morphs.Sphere(pos=pos, radius=size[0]),
                surface=gs.surfaces.Rough(color=color),
            )
        if geom == "capsule":
            # slender cylinder approximates banana (lying flat, rotated 90° around y)
            return self._scene.add_entity(
                gs.morphs.Cylinder(pos=pos, radius=size[1], height=size[0], euler=(0, 90, 0)),
                surface=gs.surfaces.Rough(color=color),
            )
        raise ValueError(f"unknown geometry type: {geom}")

    # ---- physics stepping (kinematically lock both arms) ----
    def step_physics(self, n: int = 1) -> None:
        """Step n times; in kinematic mode, lock both arms' joints with set_qpos each step."""
        for _ in range(n):
            if self._kin_mode:
                self._left_arm.set_qpos(self._kin_target["left"])
                self._right_arm.set_qpos(self._kin_target["right"])
            self._scene.step()

    def set_arm_qpos(self, arm: str, qpos: np.ndarray) -> None:
        """Set the 8-dim joint target of the given arm and apply it immediately. arm ∈ {'left','right'}."""
        t = torch.tensor(np.asarray(qpos, dtype=np.float32), dtype=gs.tc_float, device=gs.device)
        self._kin_target[arm] = t
        getattr(self, f"_{arm}_arm").set_qpos(t)

    # ---- state ----
    def get_joint_positions(self, arm: str) -> np.ndarray:
        """Return the 8-dim joint positions of the given arm. arm ∈ {'left','right'}"""
        arm = getattr(self, f"_{arm}_arm")
        q = arm.get_dofs_position(dofs_idx_local=list(range(8)))
        return q.cpu().numpy() if hasattr(q, "cpu") else np.asarray(q)

    def get_bimanual_state(self) -> np.ndarray:
        """Concatenate the 14-dim state [left 6 joints + gripper, right 6 joints + gripper] (consistent with the ALOHA dataset)."""
        lq = self.get_joint_positions("left")   # (8,) = 6 joints + 2 gripper fingers
        rq = self.get_joint_positions("right")
        # merge 2 gripper fingers into 1 dim (opening = joint7 value)
        l_state = np.concatenate([lq[:6], [lq[6]]])
        r_state = np.concatenate([rq[:6], [rq[6]]])
        return np.concatenate([l_state, r_state]).astype(np.float32)

    def get_object_pose(self, name: str) -> Optional[np.ndarray]:
        """Return the object's world position (3,). Supports the new self._objects container and legacy _book/_bookend."""
        obj = self._objects.get(name)
        if obj is None:
            obj = getattr(self, f"_{name}", None)
        if obj is None:
            return None
        p = obj.get_pos()
        return p.cpu().numpy() if hasattr(p, "cpu") else np.asarray(p)

    def get_object_poses(self) -> dict[str, np.ndarray]:
        """Return the world positions of all current task objects {name: (3,)}."""
        return {name: self.get_object_pose(name) for name in self._objects}

    def get_arm_distance(self) -> float:
        """Distance between the left and right arm end effectors (link6)."""
        l6 = self._left_arm.get_link("link6").get_pos()
        r6 = self._right_arm.get_link("link6").get_pos()
        l6 = l6.cpu().numpy() if hasattr(l6, "cpu") else np.asarray(l6)
        r6 = r6.cpu().numpy() if hasattr(r6, "cpu") else np.asarray(r6)
        return float(np.linalg.norm(l6 - r6))

    # ---- cameras ----
    def get_image(self, cam: str = "head_cam") -> np.ndarray:
        """Return camera RGB (H, W, 3) uint8."""
        c = self._cams[cam]
        rgb, _, _, _ = c.render(rgb=True, antialiasing=True, force_render=True)
        return rgb

    # ---- properties ----
    @property
    def scene(self):
        return self._scene

    @property
    def left_arm(self):
        return self._left_arm

    @property
    def right_arm(self):
        return self._right_arm

    @property
    def cams(self):
        return self._cams
