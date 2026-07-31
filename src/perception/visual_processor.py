"""
VisualProcessor：视觉预处理器。

职责：
1. 维护感知寄存器（环形缓冲区），存储最近 N 帧 RGB 图像
2. 针对 Qwen3-VL 输入要求进行预处理（Resize + Normalize）
3. 严格控制视觉 Token 数量以平衡推理速度与显存
"""

from collections import deque
from typing import Optional
import numpy as np


class RingBuffer:
    """
    环形缓冲区 — 存储最近 N 帧原始图像。

    用途：LLM 请求视觉快照时零延迟取图，
    无需等待相机刷新或调用 env.render()。
    """

    def __init__(self, capacity: int = 5):
        self._buffer: deque[np.ndarray] = deque(maxlen=capacity)

    def push(self, frame: np.ndarray) -> None:
        """存入新帧。"""
        self._buffer.append(frame.copy())

    def get_latest(self) -> Optional[np.ndarray]:
        """获取最新帧（索引 -1），耗时 <1ms。"""
        if len(self._buffer) == 0:
            return None
        return self._buffer[-1].copy()

    def get_frame(self, index: int) -> Optional[np.ndarray]:
        """按索引取帧。0 最旧，-1 最新。"""
        try:
            return self._buffer[index].copy()
        except IndexError:
            return None

    @property
    def size(self) -> int:
        return len(self._buffer)

    def clear(self) -> None:
        """清空缓冲区。"""
        self._buffer.clear()


class VisualProcessor:
    """
    Qwen3-VL 视觉预处理管线。

    处理流程：
    1. 从 RingBuffer 取原始图像
    2. Resize 到受控分辨率（限制视觉 Token 数量）
    3. Normalize（Qwen3-VL 预训练统计量）
    4. 转换为 Tensor
    """

    def __init__(
        self,
        min_pixels: int = 200704,      # 256 * 28 * 28
        max_pixels: int = 802816,      # 512 * 28 * 28
        mean: tuple = (0.5, 0.5, 0.5),          # Qwen3-VL 原生归一化
        std: tuple = (0.5, 0.5, 0.5),
        dtype: str = "float16",
    ):
        self._min_pixels = min_pixels
        self._max_pixels = max_pixels
        self._mean = np.array(mean, dtype=np.float32)
        self._std = np.array(std, dtype=np.float32)
        self._dtype = dtype

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        预处理单帧图像。

        Args:
            image: uint8 RGB 图像 (H, W, 3)

        Returns:
            预处理后的 Tensor-ready 数组
        """
        # 1. Resize — 控制 Token 数量
        h, w = image.shape[:2]
        pixels = h * w
        if pixels > self._max_pixels:
            image = self._resize_to_max(image)
        elif pixels < self._min_pixels:
            image = self._resize_to_min(image)

        # 2. 归一化到 [0, 1]
        image = image.astype(np.float32) / 255.0

        # 3. Normalize
        image = (image - self._mean) / self._std

        # 4. 转换 dtype
        if self._dtype == "float16":
            image = image.astype(np.float16)

        return image

    def _resize_to_max(self, image: np.ndarray) -> np.ndarray:
        """缩放使得总像素 ≤ max_pixels。"""
        import cv2
        h, w = image.shape[:2]
        scale = (self._max_pixels / (h * w)) ** 0.5
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    def _resize_to_min(self, image: np.ndarray) -> np.ndarray:
        """缩放使得总像素 ≥ min_pixels。"""
        import cv2
        h, w = image.shape[:2]
        scale = (self._min_pixels / (h * w)) ** 0.5
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def estimate_visual_tokens(image: np.ndarray) -> int:
        """
        估算给定图像产生的视觉 Token 数量。

        Qwen3-VL: num_visual_tokens ≈ pixels / (28*28)
        """
        h, w = image.shape[:2]
        return (h * w) // (28 * 28)
