"""
桌面整理 — 混合物体定义：MJCF(.obj 可 set_pos) + Box/Cylinder(.glb 替代)
"""

from dataclasses import dataclass

ASSETS = "/persistent/mine/assets"
CUSTOM = "/persistent"


@dataclass
class DeskObject:
    name: str
    target_zone: str
    obj_type: str           # "mjcf" | "box" | "cylinder"
    path: str               # mjcf .xml 文件 或 颜色名
    size: tuple = (0.04, 0.04, 0.04)  # Box/Cylinder 尺寸
    color: tuple = (0.5, 0.5, 0.5, 1.0)
    z_offset: float = 0.02
    can_tip_over: bool = True
    scale: float = 1.0      # MJCF/几何体缩放因子


OBJECT_CATALOG: list[DeskObject] = [
    # === pen_holder: MJCF (.obj 文件) ===
    DeskObject(name="red scissors", target_zone="pen_holder", obj_type="mjcf",
               path=f"{ASSETS}/scissors.xml", z_offset=0.02, can_tip_over=False),
    # === pen_holder: stabilo 笔 → 细圆柱体 ===
    DeskObject(name="stabilo color pen", target_zone="pen_holder", obj_type="cylinder",
               path="blue", size=(0.01, 0.01, 0.10), color=(0.1, 0.3, 0.9, 1.0),
               z_offset=0.08, can_tip_over=False),
    DeskObject(name="stabilo color pen", target_zone="pen_holder", obj_type="cylinder",
               path="red", size=(0.01, 0.01, 0.10), color=(0.9, 0.1, 0.1, 1.0),
               z_offset=0.08, can_tip_over=False),
    DeskObject(name="stabilo color pen", target_zone="pen_holder", obj_type="cylinder",
               path="green", size=(0.01, 0.01, 0.10), color=(0.1, 0.8, 0.2, 1.0),
               z_offset=0.08, can_tip_over=False),

    # === desk: MJCF (.obj 文件) ===
    DeskObject(name="gum box", target_zone="desk", obj_type="mjcf",
               path=f"{ASSETS}/gum_box.xml", z_offset=0.04, can_tip_over=True),
    DeskObject(name="nutrition book", target_zone="desk", obj_type="mjcf",
               path=f"{ASSETS}/book.xml", z_offset=0.02, can_tip_over=False,
               scale=0.7),
    DeskObject(name="Nintendo 3DS game case", target_zone="desk", obj_type="mjcf",
               path=f"{ASSETS}/nintendo_3ds.xml", z_offset=0.01, can_tip_over=False),
    DeskObject(name="House of Cards DVD case", target_zone="desk", obj_type="mjcf",
               path=f"{ASSETS}/dvd_case.xml", z_offset=0.01, can_tip_over=False),

    # === desk: .glb → Box/Cylinder 近似 ===
    DeskObject(name="red apple", target_zone="desk", obj_type="cylinder",
               path="red", size=(0.04, 0.04, 0.06), color=(0.9, 0.15, 0.15, 1.0),
               z_offset=0.04, can_tip_over=True),
    DeskObject(name="Starbucks coffee cup", target_zone="desk", obj_type="cylinder",
               path="white", size=(0.04, 0.04, 0.08), color=(0.95, 0.95, 0.9, 1.0),
               z_offset=0.06, can_tip_over=True),
]


@dataclass
class TargetZone:
    name: str
    mesh_path: str            # .glb 文件（固定不动，用 Mesh）
    base_position: list[float]
    random_range: float

TARGET_ZONES: list[TargetZone] = [
    TargetZone(name="pen_holder", mesh_path=f"{CUSTOM}/penbox.glb",
               base_position=[0.65, 0.18, 0.025], random_range=0.03),
]
