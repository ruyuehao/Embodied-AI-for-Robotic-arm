"""
共享测试 fixtures 和配置。

为单元测试提供 mock 对象和通用工具，
避免依赖真实 GPU / Genesis / 模型。
"""

import pytest
import numpy as np


# ============================================================
# 通用 fixtures
# ============================================================

@pytest.fixture
def sample_image() -> np.ndarray:
    """标准 256x256x3 uint8 RGB 图像。"""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)


@pytest.fixture
def large_image() -> np.ndarray:
    """4K 图像 (2160×3840) — 用于测试 resize。"""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(2160, 3840, 3), dtype=np.uint8)


@pytest.fixture
def tiny_image() -> np.ndarray:
    """极小图像 (64×64) — 用于测试 min_pixels resize。"""
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)


@pytest.fixture
def safe_joint_state() -> dict:
    """安全范围内的关节状态。"""
    return {
        "joint_positions": np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "dt": 0.02,
    }


@pytest.fixture
def sample_observation() -> dict:
    """SmolVLA base 标准 observation dict。"""
    image = np.random.default_rng(42).integers(
        0, 256, size=(3, 256, 256), dtype=np.uint8
    ).astype(np.float32)
    return {
        "observation.state": np.zeros(6, dtype=np.float32),
        "observation.images.camera1": image.copy(),
        "observation.images.camera2": image.copy(),
        "observation.images.camera3": image.copy(),
        "task": "Pick up the red cube.\n",
    }
