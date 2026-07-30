#!/usr/bin/env python3
"""
将场景 3D 模型包装为 MJCF XML 格式。

MJCF 文件放在 assets/ 下，通过 gs.morphs.MJCF 加载后支持 set_pos。
"""

import os

ASSETS_DIR = "/persistent/mine/assets"
os.makedirs(ASSETS_DIR, exist_ok=True)

# 每个物体: (mjcf 文件名, 原始 mesh 路径, scale)
objects = [
    ("scissors", "/persistent/mujoco_scanned_objects/models/Diamond_Visions_Scissors_Red/model.obj", 1.5),
    ("gum_box", "/persistent/mujoco_scanned_objects/models/Wrigley_Orbit_Mint_Variety_18_Count/model.obj", 1.5),
    ("book", "/persistent/mujoco_scanned_objects/models/Eat_to_Live_The_Amazing_NutrientRich_Program_for_Fast_and_Sustained_Weight_Loss_Revised_Edition_Book/model.obj", 1.5),
    ("nintendo_3ds", "/persistent/mujoco_scanned_objects/models/Paper_Mario_Sticker_Star_Nintendo_3DS_Game/model.obj", 1.5),
    ("dvd_case", "/persistent/mujoco_scanned_objects/models/House_of_Cards_The_Complete_First_Season_4_Discs_DVD/model.obj", 1.5),
    ("apple", "/persistent/apple.glb", 1.0),
    ("starbucks_cup", "/persistent/starbucks_cup.glb", 1.0),
    ("stabilo_pen", "/persistent/stablio_color_pen_high_quality.glb", 1.0),
    ("penbox", "/persistent/penbox.glb", 1.0),
]

for name, mesh_path, scale in objects:
    abs_mesh = os.path.abspath(mesh_path)
    ext = mesh_path.split(".")[-1]
    
    xml = f"""<mujoco model="{name}">
  <compiler meshdir="{os.path.dirname(abs_mesh)}" autolimits="true"/>
  <worldbody>
    <body name="{name}">
      <geom type="mesh" mesh="{name}_mesh" rgba="0.8 0.8 0.8 1"/>
      <freejoint/>
    </body>
  </worldbody>
  <asset>
    <mesh name="{name}_mesh" file="{os.path.basename(mesh_path)}" scale="{scale} {scale} {scale}"/>
  </asset>
</mujoco>
"""
    out_path = os.path.join(ASSETS_DIR, f"{name}.xml")
    with open(out_path, "w") as f:
        f.write(xml)
    print(f"✅ {name}.xml  ({mesh_path}, scale={scale})")

print(f"\n完成！{len(objects)} 个 MJCF 文件写入 {ASSETS_DIR}")
