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
    lying: bool = False     # 横躺: 圆柱轴向转成 x (绕 y 90°), 夹爪沿 y 可夹住
    scale: float = 1.0      # MJCF/几何体缩放因子
    friction: float = None  # 物理摩擦系数 (None=场景默认), 细杆/易滑物调高防夹持滑脱


OBJECT_CATALOG: list[DeskObject] = [
    # === pen_holder: MJCF (.obj 文件) ===
    DeskObject(name="red scissors", target_zone="pen_holder", obj_type="mjcf",
               path=f"{ASSETS}/scissors.xml", z_offset=0.02, can_tip_over=False),
    # === pen_holder: stabilo 笔 → 细圆柱体 ===
    DeskObject(name="stabilo color pen", target_zone="pen_holder", obj_type="cylinder",
               path="blue", size=(0.01, 0.01, 0.10), color=(0.1, 0.3, 0.9, 1.0),
               z_offset=0.01, can_tip_over=False, lying=True, friction=2.0),
    DeskObject(name="stabilo color pen", target_zone="pen_holder", obj_type="cylinder",
               path="red", size=(0.01, 0.01, 0.10), color=(0.9, 0.1, 0.1, 1.0),
               z_offset=0.01, can_tip_over=False, lying=True, friction=2.0),
    DeskObject(name="stabilo color pen", target_zone="pen_holder", obj_type="cylinder",
               path="green", size=(0.01, 0.01, 0.10), color=(0.1, 0.8, 0.2, 1.0),
               z_offset=0.01, can_tip_over=False, lying=True, friction=2.0),

    # === desk: MJCF (.obj 文件) ===
    DeskObject(name="gum box", target_zone="desk", obj_type="mjcf",
               path=f"{ASSETS}/gum_box.xml", z_offset=0.04, can_tip_over=True),
    DeskObject(name="nutrition book", target_zone="desk", obj_type="mjcf",
               path=f"{ASSETS}/book.xml", z_offset=0.02, can_tip_over=False,
               scale=0.5),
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
    zone_type: str            # "mesh" (用 glb) | "box" (彩色垫板)
    mesh_path: str            # mesh 类型: .glb 文件; box 类型可为空
    base_position: list[float]
    random_range: float
    size: tuple = (0.04, 0.04, 0.04)   # box 类型尺寸
    color: tuple = (0.3, 0.6, 0.8, 1.0)  # box 类型颜色
    scale: float = 1.0        # mesh 类型缩放 (笔筒缩小用)
    mouth_local_z: float = None  # mesh 口沿在局部坐标的 z (不含插笔/装饰, 防止 AABB 顶面=笔尖污染放置点)

TARGET_ZONES: list[TargetZone] = [
    # 笔筒: 桌面右后, 缩到现实尺寸 (原始 glb 偏大)
    TargetZone(name="pen_holder", zone_type="mesh",
               mesh_path=f"{CUSTOM}/penbox.glb",
               base_position=[0.30, 0.20, 0.025], random_range=0.03,
               scale=0.02, mouth_local_z=0.21),   # 笔筒身口沿 z=0.21 (实测 glb, 非笔尖 0.34)
    # 托盘: 杂物收纳目标区 (彩色垫板, 桌面右前)
    TargetZone(name="tray", zone_type="box",
               mesh_path="",
               base_position=[0.30, -0.16, 0.0], random_range=0.04,
               size=(0.28, 0.20, 0.015), color=(0.85, 0.85, 0.75, 1.0)),
    # 书堆区: 书刊归位目标区 (彩色垫板, 桌面左后)
    TargetZone(name="book_zone", zone_type="box",
               mesh_path="",
               base_position=[-0.30, 0.16, 0.0], random_range=0.05,
               size=(0.30, 0.24, 0.015), color=(0.6, 0.5, 0.4, 1.0)),
]
