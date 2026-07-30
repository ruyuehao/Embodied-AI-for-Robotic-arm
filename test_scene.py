#!/usr/bin/env python3
"""
书桌整理场景验证脚本。

用法:
    python test_scene.py              # 构建场景 + 显示（需显示器）
    python test_scene.py --headless   # 构建场景 + 保存截图
"""

import sys
import os
import argparse

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from scenes.desk_scene import DeskScene, SceneConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="无头模式，保存截图到文件")
    parser.add_argument("--cycles", type=int, default=3, help="随机化轮数")
    args = parser.parse_args()

    print("=" * 60)
    print("  书桌整理场景验证")
    print("=" * 60)

    config = SceneConfig()
    scene = DeskScene(config)

    print("\n1. 构建场景...")
    scene.build()
    print("   ✅ 场景构建完成")
    print(f"      桌面: {config.table_size}")
    print(f"      滑轨: {config.rail_length}m")
    print(f"      相机: {config.camera_resolution}")

    for cycle in range(args.cycles):
        print(f"\n2. 第 {cycle+1} 轮域随机化...")
        spawned = scene.reset()

        print(f"   生成了 {len(spawned)} 个物体:")
        for s in spawned:
            tip = " (可能翻倒)" if s.obj.can_tip_over else ""
            pos = s.position
            print(f"      {s.obj.name:15s} → {s.target_zone:12s}"
                  f"  @ ({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.3f})"
                  f"  颜色: RGBA({s.color[0]:.1f},{s.color[1]:.1f},{s.color[2]:.1f}){tip}")

        # 移动滑轨测试
        rail_positions = [0.2, 0.5, 0.8]
        for rx in rail_positions:
            scene.move_rail(rx)
            actual = scene.get_rail_position()
            print(f"   滑轨目标={rx:.1f}m → 实际={actual:.2f}m")

        # 获取图像
        img = scene.get_image()
        print(f"   相机图像 shape: {img.shape}, dtype: {img.dtype}")

        # 获取关节状态
        js = scene.get_joint_state()
        print(f"   关节位置: {js['joint_positions']}")
        print(f"   滑轨位置: {js['rail_position']:.2f}m")

        if args.headless:
            import cv2
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            out_path = f"/persistent/mine/scene_cycle_{cycle+1}.png"
            cv2.imwrite(out_path, img_bgr)
            print(f"   截图已保存: {out_path}")

    print(f"\n{'='*60}")
    print("  ✅ 场景验证完成")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
