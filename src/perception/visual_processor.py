"""
VisualProcessor: visual preprocessor.

Responsibilities:
1. Maintain a perception register (ring buffer) storing the most recent N RGB image frames
2. Preprocess for Qwen3-VL input requirements (Resize + Normalize)
3. Strictly control the visual token count to balance inference speed and GPU memory
"""

from collections import deque
from typing import Optional
import numpy as np


class RingBuffer:
    """
    Ring buffer — stores the most recent N raw image frames.

    Purpose: zero-latency image fetching when the LLM requests a visual snapshot,
    without waiting for the camera to refresh or calling env.render().
    """

    def __init__(self, capacity: int = 5):
        self._buffer: deque[np.ndarray] = deque(maxlen=capacity)

    def push(self, frame: np.ndarray) -> None:
        """Store a new frame."""
        self._buffer.append(frame.copy())

    def get_latest(self) -> Optional[np.ndarray]:
        """Get the latest frame (index -1), takes <1ms."""
        if len(self._buffer) == 0:
            return None
        return self._buffer[-1].copy()

    def get_frame(self, index: int) -> Optional[np.ndarray]:
        """Get a frame by index. 0 is the oldest, -1 is the latest."""
        try:
            return self._buffer[index].copy()
        except IndexError:
            return None

    @property
    def size(self) -> int:
        return len(self._buffer)

    def clear(self) -> None:
        """Clear the buffer."""
        self._buffer.clear()


class VisualProcessor:
    """
    Qwen3-VL visual preprocessing pipeline.

    Processing flow:
    1. Fetch the raw image from the RingBuffer
    2. Resize to a controlled resolution (limits the visual token count)
    3. Normalize (Qwen3-VL pretrained statistics)
    4. Convert to Tensor
    """

    def __init__(
        self,
        min_pixels: int = 200704,      # 256 * 28 * 28
        max_pixels: int = 802816,      # 512 * 28 * 28
        mean: tuple = (0.5, 0.5, 0.5),          # Qwen3-VL native normalization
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
        Preprocess a single image frame.

        Args:
            image: uint8 RGB image (H, W, 3)

        Returns:
            Preprocessed Tensor-ready array
        """
        # 1. Resize - control the token count
        h, w = image.shape[:2]
        pixels = h * w
        if pixels > self._max_pixels:
            image = self._resize_to_max(image)
        elif pixels < self._min_pixels:
            image = self._resize_to_min(image)

        # 2. Normalize to [0, 1]
        image = image.astype(np.float32) / 255.0

        # 3. Normalize
        image = (image - self._mean) / self._std

        # 4. Convert dtype
        if self._dtype == "float16":
            image = image.astype(np.float16)

        return image

    def _resize_to_max(self, image: np.ndarray) -> np.ndarray:
        """Resize so the total pixel count is <= max_pixels."""
        import cv2
        h, w = image.shape[:2]
        scale = (self._max_pixels / (h * w)) ** 0.5
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    def _resize_to_min(self, image: np.ndarray) -> np.ndarray:
        """Resize so the total pixel count is >= min_pixels."""
        import cv2
        h, w = image.shape[:2]
        scale = (self._min_pixels / (h * w)) ** 0.5
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def estimate_visual_tokens(image: np.ndarray) -> int:
        """
        Estimate the number of visual tokens produced by the given image.

        Qwen3-VL: num_visual_tokens ≈ pixels / (28*28)
        """
        h, w = image.shape[:2]
        return (h * w) // (28 * 28)
