"""
SmolVLA 微调数据生成 — 杂乱桌面整理 (7-DOF Franka + 导轨)

任务族 (原子指令, 覆盖桌面整理全部子操作):
  T1 文具收纳: 将{笔/剪刀}移动到笔筒
  T2 杂物收纳: 将{苹果/杯/口香糖盒}移动到托盘
  T3 书籍归位: 将{书/DVD/3DS}移动到书堆
  T4 泛化整理: 将{任意物体}移动到桌面区域

专家轨迹: 方案 A (笛卡尔空间插值 + 链式 IK) + 方案 C (抓取验证, 只存成功轨迹)

动作空间: 9D (7 arm + 1 rail + 1 gripper)
观测空间: 8D (7 arm joints + 1 rail pos) + camera1(top) + camera2(side)

用法:
  python scripts/gen_expert_data.py --task-family T1 --n-episodes 50 \
      --repo-id local/smolvla-desk-org-t1
  python scripts/gen_expert_data.py --task-family all --n-episodes 200 \
      --repo-id local/smolvla-desk-org
"""

from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scenes.desk_scene_7dof import DeskScene7DoF, SceneConfig7DoF
from scenes.objects import TARGET_ZONES, OBJECT_CATALOG

# ---- Franka 常量 ----
HOME_QPOS = np.array(
    [0, -0.3, 0, -2.2, 0, 2.0, 0.79, 0.04, 0.04], dtype=np.float32
)
GRASP_QUAT = np.array([0, 1, 0, 0], dtype=np.float32)  # 垂直向下
FINGER_OPEN = 0.04
FINGER_CLOSED = 0.0    # 官方 franka_cube: 闭合到 0

# 指尖相对 hand link 局部坐标系的偏移 (panda.xml: left_finger pos="0 0 0.0584")
# 仅用于计算抓取点, IK 本身不传 local_point (官方做法: hand 原点对准目标)
FINGER_TIP_OFFSET = 0.0584

# 轨迹时长分配 (dt=0.01s/帧, 每帧 5 物理步)
SETTLE = 10
APPROACH = 40
DESCEND = 25
GRASP_HOLD = 30      # 闭合后多 hold, 让物体被夹稳 (0.3s)
LIFT = 30
MOVE = 50
PLACE_DOWN = 25
RELEASE = 10

LIFT_Z = 0.30        # 抬起后高度
PLACE_ABOVE = 0.08   # 目标区上方放置余量

# 方案 C 验证阈值
LIFT_CHECK_DELTA = 0.03    # 物体被抬起 ≥3cm 视为抓取成功
# 官方做法: hand 原点 = 物体顶面 + 指尖偏移(0.0584) + 余量(0.01)
GRASP_TOP_OFFSET = FINGER_TIP_OFFSET + 0.01

# 扁平物 (水平尺寸 > 4cm, 需竖立夹窄边)
# 注意: 剪刀平放也是扁平物 (AABB 30cm×15cm), 同书/DVD/3DS 处理
FLAT_NAMES = {"nutrition book", "Nintendo 3DS game case", "House of Cards DVD case",
              "red scissors"}

# ---- 任务族定义 ----
# 每族: 目标物体 (名称集合), 目标区, 指令, 放置高度 (目标区上方)
TASK_FAMILIES = {
    "T1": {
        "objects": {"stabilo color pen", "red scissors"},
        "zone": "pen_holder",
        "task_tpl": "将{cn}移动到笔筒",
        "place_z_offset": 0.06,     # 笔筒 scale=0.5, 口高≈6cm
    },
    "T2": {
        "objects": {"red apple", "Starbucks coffee cup", "gum box"},
        "zone": "tray",
        "task_tpl": "将{cn}移动到托盘",
        "place_z_offset": 0.08,     # 托盘上方
    },
    "T3": {
        "objects": {"nutrition book", "Nintendo 3DS game case", "House of Cards DVD case"},
        "zone": "book_zone",
        "task_tpl": "将{cn}移动到书堆",
        "place_z_offset": 0.08,     # 书堆区上方
    },
    "T4": {
        "objects": set(o.name for o in OBJECT_CATALOG),
        "zone": "desk_zone",        # 特殊: 桌面随机目标点
        "task_tpl": "将{cn}移动到桌面区域",
        "place_z_offset": 0.05,
    },
}

# 中文物体名
OBJ_CN = {
    "red scissors": "红色剪刀", "stabilo color pen": "笔",
    "gum box": "口香糖盒", "nutrition book": "书",
    "Nintendo 3DS game case": "游戏机", "House of Cards DVD case": "DVD盒子",
    "red apple": "苹果", "Starbucks coffee cup": "星巴克杯子",
}


def _numpy(t):
    if hasattr(t, "cpu"):
        return t.cpu().numpy()
    return np.array(t)


def _lerp(a, b, n):
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    return [a + (b - a) * (i + 1) / max(n, 1) for i in range(n)]


def _get_zone_place_pos(zone_name: str, cfg) -> tuple[float, float, float]:
    """返回目标放置位置 (x, y, z)。desk_zone 用桌面随机点。"""
    if zone_name == "desk_zone":
        x = random.uniform(*cfg.spawn_range_x)
        y = random.uniform(*cfg.spawn_range_y)
        return x, y, cfg.table_position[2] + cfg.table_size[2] / 2
    zone = next(z for z in TARGET_ZONES if z.name == zone_name)
    x = zone.base_position[0] + random.uniform(-zone.random_range, zone.random_range)
    y = zone.base_position[1] + random.uniform(-zone.random_range, zone.random_range)
    # 目标面 = 垫板顶面 (box 半厚抬升) 或 mesh 基准
    base_z = zone.base_position[2] + (zone.size[2] / 2 if zone.zone_type == "box" else 0.0)
    return x, y, base_z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-family", choices=["T1", "T2", "T3", "T4", "all"],
                    default="all", help="任务族 (all = 4 族混合)")
    ap.add_argument("--n-episodes", type=int, default=500)
    ap.add_argument("--repo-id", default="local/smolvla-desk-org")
    ap.add_argument("--output-dir", default="./output")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--success-radius", type=float, default=0.12,
                    help="目标区成功判定半径 (m)")
    ap.add_argument("--n-obj-min", type=int, default=5)
    ap.add_argument("--n-obj-max", type=int, default=8)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    # ---- 任务族选择 ----
    families = list(TASK_FAMILIES) if args.task_family == "all" else [args.task_family]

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
    cfg.num_objects = (args.n_obj_min, args.n_obj_max)
    scene = DeskScene7DoF(cfg)
    scene.build()

    robot = scene._robot
    end_effector = scene.get_end_effector()
    all_dof = list(range(9))
    hand_idx = end_effector.idx_local

    # ---- 方案 A: 链式 IK (init_qpos 保持平滑) ----
    def _ik(pos, quat=GRASP_QUAT, init_qpos=None):
        # 官方做法: 不传 local_point, hand 原点对准 pos, 指尖自然下垂
        kwargs = dict(
            link=end_effector,
            pos=np.array(pos, dtype=np.float32),
            quat=np.array(quat, dtype=np.float32),
        )
        if init_qpos is not None:
            # Genesis 要求 init_qpos 维度 = n_qs(9D)，补全手指部分
            iq = np.zeros(9, dtype=np.float32)
            iq[:min(len(init_qpos), 7)] = init_qpos[:7]
            iq[7] = iq[8] = FINGER_OPEN
            kwargs["init_qpos"] = iq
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

    def _upright_flat_objects(spawned, max_tries=3):
        """扁平物竖立: 先抬升→旋转→落定→校验, 倒下自动重试."""
        gs = scene._gs
        table_top = cfg.table_position[2] + cfg.table_size[2] / 2

        for s in spawned:
            if s.obj.name not in FLAT_NAMES:
                continue
            e = s.genesis_entity
            ok = False
            for attempt in range(max_tries):
                # 1) 抬到空中 (避免旋转时中心偏移甩出桌面)
                p = _numpy(e.get_pos()).squeeze()
                lift_pos = [float(p[0]), float(p[1]), table_top + 0.25]
                e.set_pos(torch.tensor(lift_pos, dtype=torch.float32, device=gs.device).unsqueeze(0))
                # 2) 旋转: 先 z 随机朝向, 再绕 x 轴 ±90° 竖立
                rz = random.uniform(0, 2 * np.pi)
                angle = random.choice([-1.0, 1.0]) * (np.pi / 2)
                e.set_quat(gs.utils.geom.xyz_to_quat(
                    torch.tensor([angle, 0.0, rz], dtype=torch.float32, device=gs.device)).unsqueeze(0))
                # 3) 放回桌面 (物体底部贴桌), 落定
                e.set_pos(torch.tensor([float(p[0]), float(p[1]), table_top + 0.06],
                                        dtype=torch.float32, device=gs.device).unsqueeze(0))
                e.zero_all_dofs_velocity()
                # 4) 长落定 (60×2 步, 确认真正站稳)
                for _ in range(60):
                    scene.step_physics(n=2)
                # 5) 校验竖立
                aabb = e.get_AABB()
                lo = _numpy(aabb[0]).squeeze()
                hi = _numpy(aabb[1]).squeeze()
                h = float(hi[2] - lo[2])
                w = float(hi[0] - lo[0])
                d = float(hi[1] - lo[1])
                if h >= max(w, d) * 0.8:
                    ok = True
                    break
                print(f"    ⚠️ {s.obj.name} 竖立第{attempt+1}次倒下 (h={h:.2f} w={w:.2f} d={d:.2f}), 重试")
            if not ok:
                return False

        # 更新位置记录
        for s in spawned:
            pos = s.genesis_entity.get_pos()
            if hasattr(pos, "cpu"):
                pos = pos.cpu().numpy()
            s.position = np.squeeze(pos)
        return True

    def _grasp_point(s, ox, oy):
        """按物体几何返回抓取点 hand 目标 z."""
        aabb = s.genesis_entity.get_AABB()
        hi = _numpy(aabb[1]).squeeze()
        top_z = float(hi[2])
        if s.obj.name in FLAT_NAMES:
            # 竖立扁平物: hand 原点降到书上部内侧, 指尖夹窄边
            return top_z - 0.04
        return top_z + GRASP_TOP_OFFSET

    def _segment_hits_aabb(p1, p2, lo, hi, margin=0.03):
        """线段 p1→p2 是否穿过膨胀后的 AABB [lo-margin, hi+margin] (slab method)."""
        d = np.array(p2, dtype=np.float64) - np.array(p1, dtype=np.float64)
        tmin, tmax = 0.0, 1.0
        for i in range(3):
            if abs(d[i]) < 1e-9:
                if p1[i] < lo[i] - margin or p1[i] > hi[i] + margin:
                    return False
            else:
                t1 = (lo[i] - margin - p1[i]) / d[i]
                t2 = (hi[i] + margin - p1[i]) / d[i]
                if t1 > t2:
                    t1, t2 = t2, t1
                tmin = max(tmin, t1)
                tmax = min(tmax, t2)
                if tmin > tmax:
                    return False
        return True

    def _path_obstacles(spawned, exclude):
        """收集非目标物体的膨胀 AABB (作碰撞障碍)."""
        obs = []
        for s in spawned:
            if s is exclude:
                continue
            aabb = s.genesis_entity.get_AABB()
            lo = _numpy(aabb[0]).squeeze()
            hi = _numpy(aabb[1]).squeeze()
            obs.append((lo, hi, s.obj.name))
        return obs

    def _approach_needs_detour(home_ee, above_pos, obstacles):
        """home→above 直线段是否碰障碍; 也查 above→grasp 垂直段."""
        for lo, hi, name in obstacles:
            if _segment_hits_aabb(home_ee, above_pos, lo, hi):
                return True, f"approach 撞 {name}"
        return False, ""

    # ---- main loop ----
    stats = {f: {"ok": 0, "grasp_fail": 0, "place_fail": 0} for f in families}
    t_start = time.time()

    for ep in range(args.n_episodes):
        family = random.choice(families)
        fam = TASK_FAMILIES[family]
        st = stats[family]

        spawned = scene.reset()
        movable = [s for s in spawned if s.obj.name != "pen_holder"]
        if not movable:
            print(f"[gen] ep {ep}: skip (no objects)")
            continue

        # 选目标物体 (限任务族物体集合)
        candidates = [s for s in movable if s.obj.name in fam["objects"]]
        if not candidates:
            print(f"[gen] ep {ep}: no candidate for {family}, skip")
            continue
        target_obj = random.choice(candidates)

        # 扁平物: 竖立
        if family == "T3" or target_obj.obj.name in FLAT_NAMES:
            if not _upright_flat_objects(movable):
                print(f"[gen] ep {ep}: {family} 扁平物竖立失败(倒下), skip")
                continue

        # 物体位置
        pos = target_obj.position
        pos = _numpy(pos).squeeze()
        ox, oy, oz = float(pos[0]), float(pos[1]), float(pos[2])

        # 目标位置
        tx, ty, tz_base = _get_zone_place_pos(fam["zone"], cfg)
        tz = tz_base + fam["place_z_offset"]

        # 导轨: 对准物体 x
        rail_center = ox
        scene.move_rail(rail_center)

        # 指令
        cn = OBJ_CN.get(target_obj.obj.name, target_obj.obj.name)
        task_text = fam["task_tpl"].format(cn=cn)

        # ---- 方案 A: 笛卡尔空间轨迹 ----
        q_home = HOME_QPOS[:7].copy()
        home_ee = _fk_ee(HOME_QPOS)

        grasp_z = _grasp_point(target_obj, ox, oy)
        grasp_pos = [ox, oy, grasp_z]
        above_pos = [ox, oy, grasp_z + 0.15]
        lift_pos = [ox, oy, LIFT_Z]
        above_tgt = [tx, ty, tz + PLACE_ABOVE]
        place_pos = [tx, ty, tz]

        # 碰撞检测: home→above 是否碰其他物体 → 决定 approach 方式
        obstacles = _path_obstacles(movable, target_obj)
        need_detour, detour_reason = _approach_needs_detour(home_ee, above_pos, obstacles)

        traj_full = []
        traj_rail = []

        # settle
        for _ in range(SETTLE):
            traj_full.append(_full_target(q_home, FINGER_OPEN))
            traj_rail.append(rail_center)

        if need_detour:
            # 绕行: 先升到安全高度 → 水平移到上方 → 再降到 above (避免扫倒物体)
            SAFE_Z = max(grasp_z, LIFT_Z) + 0.25
            up_pos = [home_ee[0], home_ee[1], SAFE_Z]
            over_pos = [ox, oy, SAFE_Z]
            print(f"  [绕行] {detour_reason}, 走安全路径 (z={SAFE_Z:.2f})")
            for a in _cartesian_traj(home_ee, up_pos, APPROACH // 2, GRASP_QUAT, q_home):
                traj_full.append(_full_target(a, FINGER_OPEN))
                traj_rail.append(rail_center)
            q_up = traj_full[-1][:7]
            for a in _cartesian_traj(up_pos, over_pos, APPROACH, GRASP_QUAT, q_up):
                traj_full.append(_full_target(a, FINGER_OPEN))
                traj_rail.append(rail_center)
            q_over = traj_full[-1][:7]
            for a in _cartesian_traj(over_pos, above_pos, APPROACH // 2, GRASP_QUAT, q_over):
                traj_full.append(_full_target(a, FINGER_OPEN))
                traj_rail.append(rail_center)
        else:
            # 直线: 无碰撞, 高效路径
            for a in _cartesian_traj(home_ee, above_pos, APPROACH, GRASP_QUAT, q_home):
                traj_full.append(_full_target(a, FINGER_OPEN))
                traj_rail.append(rail_center)

        # descend
        q_above = traj_full[-1][:7]
        for a in _cartesian_traj(above_pos, grasp_pos, DESCEND, GRASP_QUAT, q_above):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_center)

        # grasp
        q_grasp = traj_full[-1][:7]
        for a in _lerp(q_grasp, q_grasp, GRASP_HOLD):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_center)

        # lift
        q_g = traj_full[-1][:7]
        for a in _cartesian_traj(grasp_pos, lift_pos, LIFT, GRASP_QUAT, q_g):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_center)

        # move
        q_l = traj_full[-1][:7]
        for a in _cartesian_traj(lift_pos, above_tgt, MOVE, GRASP_QUAT, q_l):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_center)

        # place
        q_a = traj_full[-1][:7]
        for a in _cartesian_traj(above_tgt, place_pos, PLACE_DOWN, GRASP_QUAT, q_a):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_center)

        # release
        q_p = traj_full[-1][:7]
        for a in _lerp(q_p, q_p, RELEASE):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_center)

        # ---- 执行 & 缓存 (方案 C) ----
        frames_buf = []
        prev_full = HOME_QPOS.copy()
        prev_rail = rail_center

        for t_full, t_rail in zip(traj_full, traj_rail):
            state = _state()
            act = _action(prev_full, t_full, prev_rail, t_rail)
            img_top = scene.get_image("top")
            img_side = scene.get_image("side")

            scene.send_joint_target(t_full)
            scene.move_rail(t_rail)
            scene.step_physics(n=5)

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

        # 方案 C 验证
        grasp_ok = obj_xyz_final[2] - oz > LIFT_CHECK_DELTA
        dist = np.hypot(obj_xyz_final[0] - tx, obj_xyz_final[1] - ty)
        place_ok = dist < args.success_radius and obj_xyz_final[2] > tz - 0.05

        if not grasp_ok:
            st["grasp_fail"] += 1
            reason = "抓取失败"
        elif not place_ok:
            st["place_fail"] += 1
            reason = "放置失败"
        else:
            st["ok"] += 1
            reason = "成功"
            for fb in frames_buf:
                dataset.add_frame(fb)
            dataset.save_episode()

        total = sum(st.values())
        print(
            f"[gen] ep {ep+1:4d}/{args.n_episodes}  {family}  "
            f"{target_obj.obj.name:20s} → "
            f"final=({obj_xyz_final[0]:.2f},{obj_xyz_final[1]:.2f},{obj_xyz_final[2]:.2f})  "
            f"dist={dist:.3f}  {reason}  "
            f"{family}:SR={st['ok']/max(total,1):.0%}(g{st['grasp_fail']} p{st['place_fail']})"
        )

    if hasattr(dataset, "consolidate"):
        dataset.consolidate(run_compute_stats=True)

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"[gen] Done. {args.n_episodes} eps, {elapsed:.0f}s")
    for f in families:
        st = stats[f]
        total = sum(st.values())
        print(f"  {f}: 成功 {st['ok']} | 抓取失败 {st['grasp_fail']} | 放置失败 {st['place_fail']} "
              f"| SR={st['ok']/max(total,1):.0%}")
    print(f"[gen] Dataset: {dataset.root}")


if __name__ == "__main__":
    main()
