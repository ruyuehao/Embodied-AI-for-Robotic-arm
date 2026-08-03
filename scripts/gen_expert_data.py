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
from scenes.rail_planner import RailPlanner

# ---- Franka 常量 ----
HOME_QPOS = np.array(
    [0, -0.3, 0, -2.2, 0, 2.0, 0.79, 0.04, 0.04], dtype=np.float32
)
# ★ grasp_quat 回退纯垂直 (倾15°方向会推 joint3 到极限, 纯垂直+分段approach 才稳)
GRASP_QUAT = np.array([0, 1, 0, 0], dtype=np.float32)  # 垂直向下
FINGER_OPEN = 0.04
FINGER_CLOSED = 0.0    # 官方 franka_cube: 闭合到 0

# 指尖相对 hand link 局部坐标系的偏移 (panda.xml: left_finger pos="0 0 0.0584")
# 仅用于计算抓取点, IK 本身不传 local_point (官方做法: hand 原点对准目标)
FINGER_TIP_OFFSET = 0.0584


def _quat_multiply(q1, q2):
    """wxyz 四元数乘法: q1 后再 q2 的旋转叠加 (world-frame 左乘)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float32)


def _numpy_quat(t):
    if hasattr(t, "cpu"):
        t = t.cpu()
    return np.asarray(t)


def _grasp_quat_for(entity):
    """OBB 夹持姿态: 垂直向下 + 绕 z 旋转使夹爪 y 开合对齐物体厚度方向.

    细长/扁平物体必须沿 OBB 厚度方向夹持 (AABB 无朝向信息, 只用于重叠检测).
    垂直抓取只能绕 z 旋转, 因此取"最短半轴中水平分量最大"的轴作为夹持方向.
    """
    import genesis as gs
    q = np.squeeze(_numpy_quat(entity.get_quat()))              # wxyz
    R = gs.utils.geom.quat_to_R(q)                              # 3x3, 列 = 局部轴世界方向
    half = np.asarray(entity.local_aabb_half, dtype=np.float64)  # (3,)
    axes_world = np.asarray(R, dtype=np.float64)                # 列向量
    order = np.argsort(half)                                    # 最短半轴在前
    # 在最短的两个轴里选水平投影最大者 (垂直夹持只能夹水平方向)
    cand = order[:2]
    best = max(cand, key=lambda i: np.hypot(axes_world[0, i], axes_world[1, i]))
    t = axes_world[:, best]                                     # 夹持方向 (世界, 水平)
    theta = np.arctan2(t[1], t[0]) - np.pi / 2.0                # 把 y 开合转到 t
    qz = np.array([np.cos(theta/2), 0.0, 0.0, np.sin(theta/2)], dtype=np.float32)
    return _quat_multiply(qz, GRASP_QUAT)

# 轨迹时长分配 (dt=0.01s/帧, 每帧 5 物理步)
SETTLE = 10
APPROACH = 40
DESCEND = 35   # descend 慢速 (25→35, 配合手指张开力, 防提前夹住推走物体)
GRASP_HOLD = 30      # 闭合后多 hold, 让物体被夹稳 (0.3s)
LIFT = 30
MOVE = 50
PLACE_DOWN = 25
RELEASE = 10

LIFT_Z = 0.45        # 抬起后高度 (原0.40+5cm)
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
        "objects": {"stabilo color pen"},
        "zone": "pen_holder",
        "task_tpl": "将{cn}移动到笔筒",
        "place_z_offset": 0.0,     # mesh 笔筒: _get_zone_place_pos 已加口上方 2cm, 直接插入
    },
    "T2": {
        "objects": {"red apple", "Starbucks coffee cup", "gum box"},
        "zone": "tray",
        "task_tpl": "将{cn}移动到托盘",
        "place_z_offset": 0.02,     # 托盘垫板上方 2cm 放下
    },
    "T3": {
        "objects": {"nutrition book", "Nintendo 3DS game case", "House of Cards DVD case"},
        "zone": "book_zone",
        "task_tpl": "将{cn}移动到书堆",
        "place_z_offset": 0.02,     # 书堆垫板上方 2cm 放下
    },
    "T4": {
        "objects": set(o.name for o in OBJECT_CATALOG),
        "zone": "desk_zone",        # 特殊: 桌面随机目标点
        "task_tpl": "将{cn}移动到桌面区域",
        "place_z_offset": 0.02,     # 桌面放下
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


def _get_zone_place_pos(zone_name: str, cfg, scene=None) -> tuple[float, float, float]:
    """返回目标放置位置 (x, y, z)。

    优先读取 scene 里目标区域随机化后的实际位置 (不硬编码, 与场景一致);
    desk_zone 用桌面随机点。
    """
    if zone_name == "desk_zone":
        x = random.uniform(*cfg.spawn_range_x)
        y = random.uniform(*cfg.spawn_range_y)
        return x, y, cfg.table_position[2] + cfg.table_size[2] / 2
    if scene is not None and zone_name in getattr(scene, "_zone_positions", {}):
        zp = scene._zone_positions[zone_name]
        mouth = scene._zone_mouth.get(zone_name)
        if mouth is not None and zone_name in getattr(scene, "_zone_entities", {}):
            # mesh 目标 (笔筒): 实体位置 = OBB 中心, 实测口面 z = OBB 顶面
            # +16cm 松开 (指尖离口面 ~10cm, 物体充分落入)
            import genesis as gs  # noqa: F401  (保持 import 风格一致)
            ze = scene._zone_entities[zone_name]
            epos = _numpy(ze.get_pos()).squeeze()
            return float(epos[0]), float(epos[1]), float(mouth) + 0.16
        # box 目标 (垫板): 顶面
        return float(zp[0]), float(zp[1]), float(mouth if mouth else zp[2])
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
    # 按任务族限制场景物体: T1 只 spawn 笔/剪刀, 避免无关物体干扰
    if args.task_family in TASK_FAMILIES:
        fam = TASK_FAMILIES[args.task_family]
        if fam["zone"] != "desk_zone":  # T4 泛化用全部物体
            cfg.object_whitelist = set(fam["objects"])
        else:
            cfg.object_whitelist = None
    else:  # all: 混合任务, 白名单 = 所有任务族的物体并集 (即全部)
        cfg.object_whitelist = None
    scene = DeskScene7DoF(cfg)
    scene.build()

    robot = scene._robot
    end_effector = scene.get_end_effector()
    all_dof = list(range(9))
    hand_idx = end_effector.idx_local

    # ---- 方案 A: 链式 IK (init_qpos 保持平滑) ----
    def _ik(pos, quat=GRASP_QUAT, init_qpos=None, rot_mask=None):
        # 官方做法: 不传 local_point, hand 原点对准 pos, 指尖自然下垂
        kwargs = dict(
            link=end_effector,
            pos=np.array(pos, dtype=np.float32),
        )
        if quat is not None:
            kwargs["quat"] = np.array(quat, dtype=np.float32)   # None = 位置-only (姿态自由)
        if rot_mask is not None:
            kwargs["rot_mask"] = rot_mask   # 官方 ik_franka: [False,False,True] 只约束 z 轴竖直
        if init_qpos is not None:
            # Genesis 要求 init_qpos 维度 = n_qs(9D)，补全手指部分
            iq = np.zeros(9, dtype=np.float32)
            iq[:min(len(init_qpos), 7)] = init_qpos[:7]
            iq[7] = iq[8] = FINGER_OPEN
            kwargs["init_qpos"] = iq
        qpos, err6 = robot.inverse_kinematics(**kwargs, return_error=True)
        qpos = _numpy(qpos)
        err6 = _numpy(err6)
        if qpos.ndim > 1:
            qpos = qpos[0]
        q7 = qpos[:7].astype(np.float32)
        err6 = np.squeeze(err6)
        pos_err = float(np.linalg.norm(err6[:3]))
        rot_err = float(np.linalg.norm(err6[3:]))
        # ★ 方案2: IK 收敛诊断 + 重试 (HOME init + 微扰)
        if pos_err > 0.02 or rot_err > 0.1:
            print(f"    [IK-ERR] 目标({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.3f}) "
                  f"pos_err={pos_err*100:.1f}cm rot_err={rot_err*57.3:.1f}° → 重试")
            best = (pos_err, rot_err, q7)
            iq_home = np.zeros(9, dtype=np.float32); iq_home[:7] = HOME_QPOS[:7]; iq_home[7] = iq_home[8] = FINGER_OPEN
            qh, eh = robot.inverse_kinematics(**{**kwargs, "init_qpos": iq_home}, return_error=True)
            qh, eh = _numpy(qh), _numpy(eh)
            pe = float(np.linalg.norm(np.squeeze(eh)[:3])); re = float(np.linalg.norm(np.squeeze(eh)[3:]))
            if pe + re < best[0] + best[1]:
                best = (pe, re, np.squeeze(qh)[:7].astype(np.float32))
            for _sgn in (+1, -1):
                iq_p = np.zeros(9, dtype=np.float32); iq_p[:7] = best[2]; iq_p[0] += _sgn * 0.1; iq_p[7] = iq_p[8] = FINGER_OPEN
                qp, ep = robot.inverse_kinematics(**{**kwargs, "init_qpos": iq_p}, return_error=True)
                qp, ep = _numpy(qp), _numpy(ep)
                pep = float(np.linalg.norm(np.squeeze(ep)[:3])); rep = float(np.linalg.norm(np.squeeze(ep)[3:]))
                if pep + rep < best[0] + best[1]:
                    best = (pep, rep, np.squeeze(qp)[:7].astype(np.float32))
            pos_err, rot_err, q7 = best
            if pos_err > 0.02 or rot_err > 0.1:
                print(f"    [IK-ERR] 重试后仍失败: pos_err={pos_err*100:.1f}cm rot_err={rot_err*57.3:.1f}°")
        # 方案B: 限位检查 — clamp 会导致手到不了目标 (z 卡住根因)
        _lo, _hi = _numpy(robot.get_dofs_limit()[0]).squeeze(), _numpy(robot.get_dofs_limit()[1]).squeeze()
        for _j in range(7):
            if q7[_j] <= _lo[_j] + 1e-3 or q7[_j] >= _hi[_j] - 1e-3:
                print(f"    [IK-CLAMP] 关节{_j} q={q7[_j]:.3f} 触及限位 [{_lo[_j]:.3f},{_hi[_j]:.3f}]")
        return q7

    def _fk_ee(qpos_full):
        """FK: 给定 9D qpos, 返回 (hand 世界坐标 (3,), hand 姿态 quat (4,))."""
        links_pos, links_quat = robot.forward_kinematics(
            np.array(qpos_full, dtype=np.float32),
            links_idx_local=[hand_idx],
        )
        return np.squeeze(_numpy(links_pos)), np.squeeze(_numpy(links_quat))

    def _cartesian_traj(start_pos, end_pos, n, quat, init_q, rot_mask=None):
        """末端位置线性插值, 每点链式 IK 求解 → 关节轨迹列表."""
        start = np.array(start_pos, dtype=np.float64)
        end = np.array(end_pos, dtype=np.float64)
        traj = []
        q = init_q.copy()
        for i in range(1, n + 1):
            t = i / n
            pos = (1 - t) * start + t * end
            q = _ik(pos, quat, init_qpos=q, rot_mask=rot_mask)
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

    def _grasp_point(s):
        """OBB 抓取规划: 返回 (抓取点 hand 目标 xyz, 夹持姿态 quat).

        - xy: OBB 中心 = entity.get_pos() (实体原点, 旋转后仍准确)
        - z: 指尖降到 OBB 顶面 (pos_z + |R[2]·half|) 下方 grasp_depth, 包住物体上部
        - quat: 垂直向下 + 绕 z 旋转对齐 OBB 厚度方向 (细长/扁平物必须沿厚度夹持)
        """
        import genesis as gs
        e = s.genesis_entity
        pos = _numpy(e.get_pos()).squeeze()
        q_e = np.squeeze(_numpy_quat(e.get_quat()))
        R_e = gs.utils.geom.quat_to_R(q_e)
        half_e = np.asarray(e.local_aabb_half, dtype=np.float64)
        proj_z = float(np.abs(np.dot(R_e[2], half_e)))   # OBB 沿世界 z 的半高
        cx = float(pos[0])
        cy = float(pos[1])
        top_z = float(pos[2]) + proj_z                   # OBB 顶面世界 z
        height = 2.0 * proj_z                            # 世界高度
        # 夹持深度: ★ 指尖夹物体上部~35% (横躺笔→0.0074, 防指尖插桌面; 粗物限 0.02)
        grasp_depth = min(0.02, max(0.005, height * 0.35))
        # 指尖 = 顶面下方 grasp_depth; hand 原点 = 指尖 + 手指长度
        cz = top_z - grasp_depth + FINGER_TIP_OFFSET
        q_grasp = _grasp_quat_for(e)
        return (cx, cy, cz), q_grasp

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

        # 物体位置 (AABB 中心 = 真实几何中心, 用于 xy 抓取)
        pos = target_obj.position
        pos = _numpy(pos).squeeze()
        oz = float(pos[2])  # 仅用 z 作抬升基准

        # 目标位置 (读取 scene 实际位置, 跟随域随机化)
        tx, ty, tz_base = _get_zone_place_pos(fam["zone"], cfg, scene=scene)
        tz = tz_base + fam["place_z_offset"]

        # ---- 方案 A: 笛卡尔空间轨迹 ----
        q_home = HOME_QPOS[:7].copy()
        home_ee, home_quat = _fk_ee(HOME_QPOS)

        # 抓取点: OBB 规划 (AABB 中心 xy + 顶面下深度 z + 厚度方向对齐姿态)
        (gx, gy, gz), grasp_quat = _grasp_point(target_obj)
        grasp_pos = [gx, gy, gz]
        above_pos = [gx, gy, gz + 0.15]
        lift_pos = [gx, gy, LIFT_Z]
        above_tgt = [tx, ty, tz + PLACE_ABOVE]
        place_pos = [tx, ty, tz]

        # ---- 独立滑轨 (RailPlanner): 不进入 IK. 段A 对准抓取点, 段B 对准放置点 ----
        rail = RailPlanner(scene)
        rail_grasp_x = rail.move_to_grasp(gx)      # 段A: base 对准物体 (立即移动, IK 在其后解算)
        rail_place_x = rail.world_to_travel(tx)    # 段B: 只算行程, 执行到段间才移动

        # 碰撞检测: home→above 是否碰其他物体 → 决定 approach 方式
        obstacles = _path_obstacles(movable, target_obj)
        need_detour, detour_reason = _approach_needs_detour(home_ee, above_pos, obstacles)

        traj_full = []
        traj_rail = []

        # settle
        for _ in range(SETTLE):
            traj_full.append(_full_target(q_home, FINGER_OPEN))
            traj_rail.append(rail_grasp_x)

        # ★ approach 四段式: 升(HOME姿态)→移(HOME姿态)→转姿态(安全高度)→降(grasp姿态)
        #   姿态转换在 SAFE_Z 高位做, 避免低处+垂直姿态撞关节极限 (修复 NaN 崩溃)
        def _slerp(q1, q2, t):
            q1 = q1 / np.linalg.norm(q1); q2 = q2 / np.linalg.norm(q2)
            d = np.clip(np.dot(q1, q2), -1.0, 1.0)
            if d < 0:
                q2 = -q2; d = -d
            if d > 0.9995:
                v = q1 + t * (q2 - q1)
                return v / np.linalg.norm(v)
            th = np.arccos(d)
            return (np.sin((1 - t) * th) * q1 + np.sin(t * th) * q2) / np.sin(th)
        SAFE_Z = max(home_ee[2], grasp_z) + 0.15   # ★ 必须高于 home z, 让 app_up 真正抬升
        up_pos = [home_ee[0], home_ee[1], SAFE_Z]
        over_pos = [gx, gy, SAFE_Z]
        if need_detour:
            print(f"  [绕行] {detour_reason}, 走安全路径 (z={SAFE_Z:.2f})")
        n_a = APPROACH
        n_up = n_a // 4; n_over = n_a // 4; n_pose = n_a // 4; n_down = n_a - 3 * n_up
        q_prev = q_home
        # 1) 垂直抬升 (位置-only, 姿态自由 — home_quat 锁姿态会超工作空间)
        for a in _cartesian_traj(home_ee, up_pos, n_up, None, q_prev):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_grasp_x)
        q_prev = traj_full[-1][:7]
        # 2) 水平平移 (位置-only, 姿态自由)
        for a in _cartesian_traj(up_pos, over_pos, n_over, None, q_prev):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_grasp_x)
        q_prev = traj_full[-1][:7]
        # 3) 安全高度转姿态: slerp 当前实际姿态→grasp_quat
        start_pose_quat = _fk_ee(q_prev)[1]
        for _i in range(1, n_pose + 1):
            qq = _slerp(start_pose_quat, grasp_quat, _i / n_pose)
            a = _ik(over_pos, qq, init_qpos=q_prev)
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_grasp_x)
            q_prev = a
        # 4) 垂直下降 (grasp_quat 已就位)
        for a in _cartesian_traj(over_pos, above_pos, n_down, grasp_quat, q_prev):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_grasp_x)

        # descend (方案A: 生成前重读最新 OBB 修正抓取点 — approach 悬停不碰物体, 位置应不变)
        (gx, gy, gz) = _grasp_point(target_obj)[0]
        grasp_pos = [gx, gy, gz]
        above_pos = [gx, gy, gz + 0.15]
        lift_pos = [gx, gy, LIFT_Z]
        q_above = traj_full[-1][:7]
        for a in _cartesian_traj(above_pos, grasp_pos, DESCEND, grasp_quat, q_above, rot_mask=[False, False, True]):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_grasp_x)

        # grasp
        q_grasp = traj_full[-1][:7]
        for a in _lerp(q_grasp, q_grasp, GRASP_HOLD):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_grasp_x)

        # lift
        q_g = traj_full[-1][:7]
        for a in _cartesian_traj(grasp_pos, lift_pos, LIFT, grasp_quat, q_g, rot_mask=[False, False, True]):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_grasp_x)

        # ===== step2: 在空中旋转笔 (过渡点) — 安全高度 lift_pos 处, 不碰任何物体 =====
        if fam["zone"] == "pen_holder":
            def _slerp(q1, q2, t):
                q1 = q1 / np.linalg.norm(q1); q2 = q2 / np.linalg.norm(q2)
                d = np.clip(np.dot(q1, q2), -1.0, 1.0)
                if d < 0:
                    q2 = -q2; d = -d
                if d > 0.9995:
                    v = q1 + t * (q2 - q1)
                    return v / np.linalg.norm(v)
                th = np.arccos(d)
                return (np.sin((1-t)*th) * q1 + np.sin(t*th) * q2) / np.sin(th)

            q_tilt = np.array([np.cos(np.pi/12), 0.0, np.sin(np.pi/12), 0.0], dtype=np.float32)
            place_quat = _quat_multiply(grasp_quat, q_tilt)   # 笔倾斜 30°
            ROTATE = 12
            q_rot = traj_full[-1][:7]
            for i in range(1, ROTATE + 1):
                qq = _slerp(grasp_quat, place_quat, i / ROTATE)
                a = _ik(lift_pos, qq, init_qpos=q_rot)   # 位置保持 lift_pos (空中)
                traj_full.append(_full_target(a, FINGER_CLOSED))
                traj_rail.append(rail_grasp_x)
                q_rot = a
            place_q = place_quat
        else:
            place_q = grasp_quat

        # ---- rail 切换段: 物体已提到安全高度, base 沿滑轨从抓取位平移到放置位前方 ----
        RAIL_STEPS = 40
        q_hold = traj_full[-1][:7]
        for _k in range(1, RAIL_STEPS + 1):
            _r = rail_grasp_x + (rail_place_x - rail_grasp_x) * _k / RAIL_STEPS
            traj_full.append(_full_target(q_hold, FINGER_CLOSED))
            traj_rail.append(_r)
        rail.move_to_place(tx)   # 段B IK 生成前: base 平移到放置位前方 (段B 关节角按此解算)

        # ===== step3: 接近目标区口 (多过渡点) — 垂直抬升 → 水平平移 → 垂直降至口上方 =====
        APPROACH_POS = [tx, ty, tz + PLACE_ABOVE + 0.07]   # place_pos 上方 15cm = 口面上方 31cm (接近口过渡点)
        # ★ 修复2: 段B 起点 = rail 平移后 hand 位置 (x=tx), 不再回抓取点 gx
        start_b = [tx, gy, lift_pos[2]]
        HIGH_Z = max(APPROACH_POS[2], lift_pos[2]) + 0.10
        up_pos = [tx, gy, HIGH_Z]
        over_pos = [tx, ty, HIGH_Z]
        _n1 = MOVE // 3; _n2 = MOVE // 3; _n3 = MOVE - _n1 - _n2
        q_m = traj_full[-1][:7]
        for a in _cartesian_traj(start_b, up_pos, _n1, place_q, q_m):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_place_x)
        q_m = traj_full[-1][:7]
        for a in _cartesian_traj(up_pos, over_pos, _n2, place_q, q_m):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_place_x)
        q_m = traj_full[-1][:7]
        for a in _cartesian_traj(over_pos, APPROACH_POS, _n3, place_q, q_m):
            traj_full.append(_full_target(a, FINGER_CLOSED))
            traj_rail.append(rail_place_x)

        # ===== step4: 下插合适放置, 松开 — 夹着下插到 place_pos, 再张开 =====
        at_arr = np.array(APPROACH_POS, dtype=np.float64)
        pt_arr = np.array(place_pos, dtype=np.float64)
        mid1 = at_arr + (pt_arr - at_arr) * 0.45
        mid2 = at_arr + (pt_arr - at_arr) * 0.75
        n1 = PLACE_DOWN // 3; n2 = PLACE_DOWN // 3; n3 = PLACE_DOWN - n1 - n2
        seg_start = at_arr
        for seg_end, seg_len in [(mid1, n1), (mid2, n2), (pt_arr, n3)]:
            q_a = traj_full[-1][:7]
            for a in _cartesian_traj(seg_start, seg_end, seg_len, place_q, q_a):
                traj_full.append(_full_target(a, FINGER_CLOSED))   # 夹着下插
                traj_rail.append(rail_place_x)
            seg_start = seg_end

        # release (松开)
        q_p = traj_full[-1][:7]
        for a in _lerp(q_p, q_p, RELEASE):
            traj_full.append(_full_target(a, FINGER_OPEN))
            traj_rail.append(rail_place_x)

        # ---- 执行 & 缓存 (方案 C) ----
        frames_buf = []
        prev_full = HOME_QPOS.copy()
        prev_rail = rail_grasp_x

        # 手指控制方案: 前段(settle/approach/descend)位置张开0.04;
        # grasp开始 → place结束前: 力控制夹紧(-20); place/release: 位置张开
        n_settle = SETTLE
        n_approach = SETTLE + APPROACH
        if need_detour:
            n_approach += APPROACH  # 绕行多一段
        n_descend = n_approach + DESCEND
        n_grasp_end = n_descend + GRASP_HOLD
        n_lift_end = n_grasp_end + LIFT
        # 帧序: lift → rotate(仅笔筒) → rail切换 → move(接近口) → place → release
        n_rotate_end = n_lift_end + (ROTATE if fam["zone"] == "pen_holder" else 0)
        n_place_end = n_rotate_end + RAIL_STEPS + MOVE + PLACE_DOWN

        for i, (t_full, t_rail) in enumerate(zip(traj_full, traj_rail)):
            state = _state()
            act = _action(prev_full, t_full, prev_rail, t_rail)
            img_top = scene.get_image("top")
            img_side = scene.get_image("side")

            # 手臂: 始终位置控制
            scene.send_arm_target(t_full[:7])
            # 手指: 分段控制 — descend后→place结束前夹紧 (含空中旋转/rail切换/下插), release 张开
            if n_descend <= i < n_place_end:
                scene.send_finger_pos(0.0)      # ★ 闭合到 0 (官方 franka_cube: 纯位置控制)
            else:
                scene.send_finger_pos(FINGER_OPEN)  # ★ 张开到 0.04 (官方做法, 纯位置控制, 不用力控制)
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
            obj_xyz_final = (gx, gy, oz)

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
