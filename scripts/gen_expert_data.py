"""
SmolVLA 微调数据生成 — 杂乱桌面整理 (7-DOF Franka + 导轨)

专家轨迹: 方案 A (笛卡尔空间插值 + 链式 IK) + 方案 C (抓取验证, 只存成功轨迹)

每 episode:
  1. 域随机化 → 选目标物体
  2. 末端位置线性插值 (approach/descend/lift/move/place)，每点用 init_qpos 链式 IK 求解
  3. 执行轨迹, 缓存帧到内存
  4. 抓取验证: 物体是否被抬起 (z 变化) → 失败则丢弃
  5. 放置验证: 物体最终是否在笔筒附近 → 成功才写入 dataset

动作空间: 9D (7 arm + 1 rail + 1 gripper)
观测空间: 8D (7 arm joints + 1 rail pos) + camera1(top) + camera2(side)

用法:
  python scripts/gen_expert_data.py --n-episodes 500 --repo-id local/smolvla-desk-org
"""

from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scenes.desk_scene_7dof import DeskScene7DoF, SceneConfig7DoF
from scenes.objects import TARGET_ZONES

# ---- Franka 常量 ----
HOME_QPOS = np.array(
    [0, -0.3, 0, -2.2, 0, 2.0, 0.79, 0.04, 0.04], dtype=np.float32
)
GRASP_QUAT = np.array([0, 1, 0, 0], dtype=np.float32)  # 垂直向下
FINGER_OPEN = 0.04
FINGER_CLOSED = 0.005

# 轨迹时长分配
SETTLE = 5
APPROACH = 25
DESCEND = 15
GRASP_HOLD = 10
LIFT = 20
MOVE = 30
PLACE_DOWN = 15
RELEASE = 5

HOVER_ABOVE = 0.10   # 物体上方悬停高度
LIFT_Z = 0.30        # 抬起后高度
PLACE_ABOVE = 0.08   # 笔筒上方放置

# 方案 C 验证阈值
LIFT_CHECK_DELTA = 0.03    # 物体被抬起 ≥3cm 视为抓取成功
GRASP_Z_OFFSET = 0.015     # 抓取点 = 物体中心上方 1.5cm


def _numpy(t):
    if hasattr(t, "cpu"):
        return t.cpu().numpy()
    return np.array(t)


def _lerp(a, b, n):
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    return [a + (b - a) * (i + 1) / max(n, 1) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-episodes", type=int, default=500)
    ap.add_argument("--repo-id", default="local/smolvla-desk-org")
    ap.add_argument("--output-dir", default="./output")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--success-radius", type=float, default=0.12,
                    help="目标区成功判定半径 (m)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # ---- LeRobot dataset ----
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (8,),
            "names": [
                "arm_j1", "arm_j2", "arm_j3", "arm_j4",
                "arm_j5", "arm_j6", "arm_j7", "rail",
            ],
        },
        "action": {
            "dtype": "float32",
            "shape": (9,),
            "names": [
                "d_j1", "d_j2", "d_j3", "d_j4", "d_j5",
                "d_j6", "d_j7", "d_rail", "gripper",
            ],
        },
        "observation.images.camera1": {
            "dtype": "image", "shape": (3, 480, 640),
            "names": ["channel", "height", "width"],
        },
        "observation.images.camera2": {
            "dtype": "image", "shape": (3, 480, 640),
            "names": ["channel", "height", "width"],
        },
    }

    try:
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id, fps=args.fps, features=features,
            robot_type="franka_panda_7dof", use_videos=False,
        )
        print(f"[gen] dataset created: {args.repo_id}")
    except FileExistsError:
        dataset = LeRobotDataset(args.repo_id)
        print(f"[gen] appending to existing dataset ({len(dataset)} frames)")

    # ---- scene ----
    cfg = SceneConfig7DoF()
    scene = DeskScene7DoF(cfg)
    scene.build()

    robot = scene._robot
    end_effector = scene.get_end_effector()
    all_dof = list(range(9))
    hand_idx = end_effector.idx_local

    # ---- 方案 A: 链式 IK (init_qpos 保持平滑) ----
    def _ik(pos, quat=GRASP_QUAT, init_qpos=None):
        kwargs = dict(
            link=end_effector,
            pos=np.array(pos, dtype=np.float32),
            quat=np.array(quat, dtype=np.float32),
        )
        if init_qpos is not None:
            kwargs["init_qpos"] = np.array(init_qpos, dtype=np.float32)
        qpos = _numpy(robot.inverse_kinematics(**kwargs))
        if qpos.ndim > 1:
            qpos = qpos[0]
        return qpos[:7].astype(np.float32)

    def _fk_ee(qpos_full):
        """FK: 给定 9D qpos, 返回 hand link 世界坐标 (3,)."""
        links_pos, _ = robot.forward_kinematics(
            np.array(qpos_full, dtype=np.float32),
            links_idx_local=[hand_idx],
        )
        return np.squeeze(_numpy(links_pos))

    def _cartesian_traj(start_pos, end_pos, n, quat, init_q):
        """末端位置线性插值, 每点链式 IK 求解 → 关节轨迹列表."""
        start = np.array(start_pos, dtype=np.float64)
        end = np.array(end_pos, dtype=np.float64)
        traj = []
        q = init_q.copy()
        for i in range(1, n + 1):
            t = i / n
            pos = (1 - t) * start + t * end
            q = _ik(pos, quat, init_qpos=q)
            traj.append(q)
        return traj

    def _full_target(arm: np.ndarray, finger: float) -> np.ndarray:
        t = np.zeros(9, dtype=np.float32)
        t[:7] = arm
        t[7] = finger
        t[8] = finger
        return t

    def _state():
        js = scene.get_joint_state()
        return np.concatenate([js["joint_positions"], [js["rail_position"]]]).astype(np.float32)

    def _action(prev_full: np.ndarray, cur_full: np.ndarray,
                prev_rail: float, cur_rail: float) -> np.ndarray:
        return np.array([
            *(cur_full[:7] - prev_full[:7]),
            cur_rail - prev_rail,
            (cur_full[7] + cur_full[8]) / 2.0,  # gripper avg
        ], dtype=np.float32)

    # 中文物体名
    OBJ_CN = {
        "red scissors": "红色剪刀", "stabilo color pen": "笔",
        "gum box": "口香糖盒", "nutrition book": "书",
        "Nintendo 3DS game case": "游戏机", "House of Cards DVD case": "DVD盒子",
        "red apple": "苹果", "Starbucks coffee cup": "星巴克杯子",
    }

    # ---- main loop ----
    success_count = 0
    fail_grasp = 0
    fail_place = 0
    t_start = time.time()

    for ep in range(args.n_episodes):
        spawned = scene.reset()
        movable = [s for s in spawned if s.obj.name != "pen_holder"]
        if not movable:
            print(f"[gen] ep {ep}: skip (no objects)")
            continue

        target_obj = random.choice(movable)

        # 物体位置
        pos = target_obj.position
        pos = _numpy(pos).squeeze()
        ox, oy, oz = float(pos[0]), float(pos[1]), float(pos[2])

        # 目标区
        zone = TARGET_ZONES[0]
        tx = zone.base_position[0] + random.uniform(-zone.random_range, zone.random_range)
        ty = zone.base_position[1] + random.uniform(-zone.random_range, zone.random_range)
        tz = zone.base_position[2] + 0.12  # 笔筒上方

        # 导轨: 对准物体 x
        rail_center = ox
        scene.move_rail(rail_center)

        # 指令
        cn = OBJ_CN.get(target_obj.obj.name, target_obj.obj.name)
        task_text = f"将{cn}移动到笔筒"

        # ---- 方案 A: 笛卡尔空间轨迹 (末端走直线) ----
        q_home = HOME_QPOS[:7].copy()
        home_ee = _fk_ee(HOME_QPOS)

        grasp_pos = [ox, oy, oz + GRASP_Z_OFFSET]
        above_pos = [ox, oy, oz + HOVER_ABOVE]
        lift_pos = [ox, oy, LIFT_Z]
        above_tgt = [tx, ty, tz + PLACE_ABOVE]
        place_pos = [tx, ty, tz]

        traj_full = []   # (9D target, rail_pos)
        traj_rail = []

        # settle (home 保持)
        for _ in range(SETTLE):
            traj_full.append(_full_target(q_home, FINGER_OPEN))
            traj_rail.append(rail_center)

        # approach: home 末端 → 物体上方 (笛卡尔)
        for a in _cartesian_traj(home_ee, above_pos, APPROACH, GRASP_QUAT, q_home):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_center)

        # descend: 物体上方 → 抓取点 (笛卡尔, 慢)
        q_above = traj_full[-1][:7]
        for a in _cartesian_traj(above_pos, grasp_pos, DESCEND, GRASP_QUAT, q_above):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_center)

        # grasp: 闭合手指
        q_grasp = traj_full[-1][:7]
        for a in _lerp(q_grasp, q_grasp, GRASP_HOLD):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_center)

        # lift: 抓取点 → 抬起 (笛卡尔)
        q_g = traj_full[-1][:7]
        for a in _cartesian_traj(grasp_pos, lift_pos, LIFT, GRASP_QUAT, q_g):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_center)

        # move: 抬起位 → 笔筒上方 (笛卡尔)
        q_l = traj_full[-1][:7]
        for a in _cartesian_traj(lift_pos, above_tgt, MOVE, GRASP_QUAT, q_l):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_center)

        # place: 笔筒上方 → 放置点 (笛卡尔, 张开)
        q_a = traj_full[-1][:7]
        for a in _cartesian_traj(above_tgt, place_pos, PLACE_DOWN, GRASP_QUAT, q_a):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_center)

        # release (保持)
        q_p = traj_full[-1][:7]
        for a in _lerp(q_p, q_p, RELEASE):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_center)

        # ---- 执行 & 缓存 (方案 C: 验证后决定是否写入) ----
        frames_buf = []
        prev_full = HOME_QPOS.copy()
        prev_rail = rail_center
        obj_z_before_lift = oz

        for t_full, t_rail in zip(traj_full, traj_rail):
            state = _state()
            act = _action(prev_full, t_full, prev_rail, t_rail)
            img_top = scene.get_image("top")
            img_side = scene.get_image("side")

            scene.send_joint_target(t_full)
            scene.move_rail(t_rail)
            scene.step_physics()

            frames_buf.append({
                "observation.state": state,
                "action": act,
                "observation.images.camera1": img_top,
                "observation.images.camera2": img_side,
                "task": task_text,
            })

            prev_full = t_full
            prev_rail = t_rail

        # 最终物体位置
        try:
            fpos = _numpy(target_obj.genesis_entity.get_pos()).squeeze()
            obj_xyz_final = (float(fpos[0]), float(fpos[1]), float(fpos[2]))
        except Exception:
            obj_xyz_final = (ox, oy, oz)

        # 方案 C 验证 1: 物体被抬起 (抓取成功)
        grasp_ok = obj_xyz_final[2] - oz > LIFT_CHECK_DELTA
        # 方案 C 验证 2: 放置在笔筒附近
        dist = np.hypot(obj_xyz_final[0] - tx, obj_xyz_final[1] - ty)
        place_ok = dist < args.success_radius and obj_xyz_final[2] > tz - 0.05

        if not grasp_ok:
            fail_grasp += 1
            reason = "抓取失败"
        elif not place_ok:
            fail_place += 1
            reason = "放置失败"
        else:
            success_count += 1
            reason = "成功"
            # 验证通过 → 写入 dataset
            for fb in frames_buf:
                dataset.add_frame(fb)
            dataset.save_episode()

        print(
            f"[gen] ep {ep+1:4d}/{args.n_episodes}  "
            f"{target_obj.obj.name:20s} → "
            f"final=({obj_xyz_final[0]:.2f},{obj_xyz_final[1]:.2f},{obj_xyz_final[2]:.2f})  "
            f"dist={dist:.3f}  {reason}  "
            f"SR={success_count/(ep+1):.0%}  (grasp✗{fail_grasp} place✗{fail_place})"
        )

    if hasattr(dataset, "consolidate"):
        dataset.consolidate(run_compute_stats=True)

    elapsed = time.time() - t_start
    sr = success_count / max(args.n_episodes, 1)
    print(f"\n{'='*60}")
    print(f"[gen] Done. {args.n_episodes} eps, SR={sr:.0%}, {elapsed:.0f}s")
    print(f"[gen] 成功 {success_count} | 抓取失败 {fail_grasp} | 放置失败 {fail_place}")
    print(f"[gen] Dataset: {dataset.root}")


if __name__ == "__main__":
    main()
