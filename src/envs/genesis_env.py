"""
GenesisEnv：Genesis 仿真环境的 LeRobot 适配层。

职责：
1. 包装 DeskScene，实现 LeRobot 的 Env 接口
2. 将 Genesis 状态映射为 Observation 格式
3. 将 SmolVLA Action 映射为 Genesis 控制指令
4. 在高频独立线程中运行物理仿真（500Hz-1kHz）
"""

import threading
import time
from typing import Optional, Callable
import numpy as np

from scenes.desk_scene import DeskScene, SceneConfig


class GenesisEnv:
    """
    Genesis 仿真环境适配器 — 委托 DeskScene 实现全部功能。

    关键设计：
    - 物理线程独立运行，不阻塞主控制线程
    - 通过回调注册连接 TriggerDetector
    - 提供零延迟的状态查询接口
    """

    def __init__(self, config: dict):
        """
        Args:
            config: robot_config.yaml 解析后的配置字典
        """
        self._config = config
        self._sim_dt = config.get("simulation", {}).get("dt", 0.002)

        # DeskScene（初始化后赋值）
        self._desk_scene: Optional[DeskScene] = None
        self._scene_config: Optional[SceneConfig] = None

        # 物理线程
        self._physics_thread: Optional[threading.Thread] = None
        self._running: bool = False

        # 接触回调列表
        self._contact_callbacks: list[Callable] = []

    # ---- 生命周期 ----

    def initialize(self, scene_config: Optional[SceneConfig] = None) -> None:
        """
        初始化 Genesis 场景（桌面整理 + Franka + 相机）。

        Args:
            scene_config: 可选，覆盖默认 SceneConfig
        """
        self._scene_config = scene_config or SceneConfig()
        self._desk_scene = DeskScene(self._scene_config)
        self._desk_scene.build()

    def start_physics_loop(self) -> None:
        """启动后台物理线程，以 dt 速率步进仿真。"""
        self._running = True
        self._physics_thread = threading.Thread(
            target=self._physics_loop, daemon=True
        )
        self._physics_thread.start()

    def stop_physics_loop(self) -> None:
        """停止物理线程。"""
        self._running = False
        if self._physics_thread:
            self._physics_thread.join(timeout=2.0)

    def _physics_loop(self) -> None:
        """物理仿真主循环（后台线程）。"""
        while self._running:
            self._desk_scene.step_physics()
            # TODO: 遍历 _contact_callbacks 分发碰撞事件
            time.sleep(self._sim_dt)

    # ---- 感知接口 ----

    def get_camera_image(self, cam: str = "side") -> np.ndarray:
        """
        获取相机 RGB 图像，缩放到 SmolVLA 所需尺寸。

        Args:
            cam: "side" 或 "top"
        Returns:
            uint8 RGB 图像 (256, 256, 3)
        """
        import cv2
        full = self._desk_scene.get_image(cam)  # (480, 640, 3)
        return cv2.resize(full, (256, 256), interpolation=cv2.INTER_AREA)

    def get_camera_image_full(self, cam: str = "side") -> np.ndarray:
        """获取原始分辨率图像 (480, 640, 3)。"""
        return self._desk_scene.get_image(cam)

    def get_entity_poses(self) -> dict[str, np.ndarray]:
        """
        批量获取场景中所有物体的位姿。

        Returns:
            {entity_name: (x, y, z) ndarray}
        """
        return self._desk_scene.get_entity_poses()

    def get_joint_state(self) -> dict:
        """
        获取机器人关节状态。

        Returns:
            {"joint_positions": (6,), "joint_velocities": (6,),
             "rail_position": float, "dt": float}
        """
        state = self._desk_scene.get_joint_state()
        state["dt"] = self._sim_dt
        return state

    # ---- 控制接口 ----

    def send_action(self, action: np.ndarray) -> None:
        """
        发送控制指令给 Genesis 机器人。

        Args:
            action: 关节位置增量 (6,) 或绝对位置
        """
        self._desk_scene.send_action(action)

    def move_rail(self, x: float) -> None:
        """移动线性滑轨到指定位置。"""
        self._desk_scene.move_rail(x)

    def get_rail_position(self) -> float:
        """获取滑轨当前位置。"""
        return self._desk_scene.get_rail_position()

    # ---- 回调注册 ----

    def register_contact_callback(
        self, callback: Callable[[str, str, np.ndarray], None]
    ) -> None:
        """
        注册物理碰撞回调。

        Args:
            callback: (body_a: str, body_b: str, force: np.ndarray) -> None
        """
        self._contact_callbacks.append(callback)

    # ---- LeRobot 兼容接口 ----

    def reset(self) -> dict:
        """
        LeRobot Env.reset() — 重置场景（域随机化物体摆放）。

        Returns:
            SmolVLA 标准 Observation dict
        """
        self._desk_scene.reset()
        return self._get_observation()

    def step(self, action: np.ndarray) -> tuple[dict, float, bool, dict]:
        """
        LeRobot Env.step() — 执行动作，步进物理，返回 (obs, reward, done, info)。

        注意：物理步进由后台线程负责，此方法仅发送动作并等待观测。
        """
        self.send_action(action)
        obs = self._get_observation()
        reward = 0.0       # TODO: 基于物体-目标区域距离计算
        done = False       # TODO: 所有物体就位判定
        info = {}
        return obs, reward, done, info

    def _get_observation(self) -> dict:
        """
        构建 SmolVLA base 标准 Observation。

        OBS_IMAGE_1 = top (俯视), OBS_IMAGE_3 = side (侧视)
        腕部相机缺失 — 不提供 camera2，不用假图填充
        """
        img_top = self.get_camera_image("top")
        img_side = self.get_camera_image("side")

        def _to_chw(img):
            return (np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0)

        return {
            "observation.state": self.get_joint_state()["joint_positions"],
            "observation.images.camera1": _to_chw(img_top),       # top
            "observation.images.camera3": _to_chw(img_side),      # side
            "task": "",
        }

    # ---- 属性 ----

    @property
    def dt(self) -> float:
        return self._sim_dt

    @property
    def desk_scene(self) -> Optional[DeskScene]:
        return self._desk_scene
