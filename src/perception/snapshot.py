"""
SnapshotService — visual snapshot capture service.

Responsibilities:
  1. Capture images from the 3 cameras of the BimanualGenesisEnv scene (head_cam / left_wrist / right_wrist)
  2. Attach a viewpoint label to each image (to help the LLM understand each viewpoint)
  3. Maintain a RingBuffer so the LLM can fetch images with zero latency

Consistent with the training data: 3 cameras = head_cam (overhead) + left/right wrist (wrist details)
"""

from __future__ import annotations
from typing import Optional

import numpy as np

from src.perception.visual_processor import RingBuffer

# Viewpoint labels (passed to the LLM to help it understand each image)
CAMERA_LABELS: dict[str, str] = {
    "head_cam": "head view (overhead of the workspace, shows both arms and objects)",
    "left_wrist_cam": "left wrist view (close-up from the left arm's wrist)",
    "right_wrist_cam": "right wrist view (close-up from the right arm's wrist)",
}


class SnapshotService:
    """Visual snapshot service: captures the 3 camera images + viewpoint labels + RingBuffer cache."""

    def __init__(self, ring_buffer_capacity: int = 5):
        self._ring_buffer = RingBuffer(capacity=ring_buffer_capacity)
        self._env = None   # BimanualGenesisEnv

    def bind_env(self, env) -> None:
        """Bind the BimanualGenesisEnv (to fetch camera images)."""
        self._env = env

    # ---- Capture ----

    def capture(self) -> list[tuple[str, np.ndarray]]:
        """
        Capture the 3 camera images and cache them into the RingBuffer.

        Returns:
            [(viewpoint label, RGB image (H,W,3) uint8), ...] 3 images in total
        """
        if self._env is None:
            raise RuntimeError("SnapshotService is not bound to an env, call bind_env() first")

        scene = self._env.scene
        images: list[tuple[str, np.ndarray]] = []
        for cam_key, label in CAMERA_LABELS.items():
            img = scene.get_image(cam_key)
            images.append((label, img))
            self._ring_buffer.push(img)

        return images

    def get_latest_images(self) -> list[tuple[str, np.ndarray]]:
        """
        Fetch the 3 most recently captured images from the RingBuffer (zero latency, no re-rendering).

        Returns:
            [(viewpoint label, latest frame), ...]; returns a list of None when the RingBuffer is empty
        """
        out = []
        for cam_key, label in CAMERA_LABELS.items():
            frame = self._ring_buffer.get_latest()
            out.append((label, frame) if frame is not None else (label, None))
        return out

    # ---- RingBuffer passthrough ----

    @property
    def ring_buffer(self) -> RingBuffer:
        return self._ring_buffer

    @property
    def is_ready(self) -> bool:
        """Whether the RingBuffer has cached frames."""
        return self._ring_buffer.size > 0
