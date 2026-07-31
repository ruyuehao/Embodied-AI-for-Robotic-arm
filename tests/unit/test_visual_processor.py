"""
测试 VisualProcessor — 视觉预处理器 + RingBuffer。

验证：
- 图像归一化值域 (Case 1.4.1)
- 高分辨率 resize (Case 1.4.2)
- Token 数量估算 (Case 1.4.3)
- RingBuffer FIFO (Case 1.4.4)
"""

import pytest
import numpy as np
from src.perception.visual_processor import VisualProcessor, RingBuffer


class TestRingBuffer:
    """RingBuffer 测试 (Case 1.4.4)"""

    def test_push_and_get_latest(self):
        """push 后 get_latest 应返回最新帧。"""
        buf = RingBuffer(capacity=5)
        frame1 = np.ones((256, 256, 3), dtype=np.uint8)
        frame2 = np.full((256, 256, 3), 128, dtype=np.uint8)

        buf.push(frame1)
        buf.push(frame2)

        latest = buf.get_latest()
        assert latest is not None
        assert latest[0, 0, 0] == 128

    def test_fifo_overflow_drops_oldest(self):
        """超出容量时最早的帧应被丢弃。"""
        buf = RingBuffer(capacity=3)
        for i in range(5):
            buf.push(np.full((10, 10, 3), i, dtype=np.uint8))

        assert buf.size == 3
        # 最早保留的帧值应为 2（索引 2 是第三次 push，即最早保留的）
        assert buf.get_frame(0)[0, 0, 0] == 2
        # 最新的帧值应为 4
        assert buf.get_latest()[0, 0, 0] == 4

    def test_empty_buffer_returns_none(self):
        """空缓冲区 get_latest 返回 None。"""
        buf = RingBuffer(capacity=5)
        assert buf.get_latest() is None

    def test_clear_empties_buffer(self):
        """clear 后 size 应为 0。"""
        buf = RingBuffer(capacity=5)
        buf.push(np.zeros((10, 10, 3), dtype=np.uint8))
        buf.clear()
        assert buf.size == 0

    def test_get_latest_returns_copy_not_reference(
        self, sample_image: np.ndarray,
    ):
        """get_latest 应返回副本，修改不污染缓冲区。"""
        buf = RingBuffer(capacity=5)
        buf.push(sample_image)

        latest = buf.get_latest()
        latest[0, 0, :] = [255, 0, 0]

        # 缓冲区中的原始帧不变
        original = buf.get_latest()
        assert original[0, 0, 0] == sample_image[0, 0, 0]

    def test_negative_index_access(self):
        """支持负索引访问 (-1 等于最新)。"""
        buf = RingBuffer(capacity=5)
        for i in range(3):
            buf.push(np.full((10, 10, 3), i, dtype=np.uint8))

        assert buf.get_frame(-1)[0, 0, 0] == 2
        assert buf.get_frame(-2)[0, 0, 0] == 1


class TestVisualProcessor:
    """VisualProcessor 测试 (Case 1.4.1, 1.4.2, 1.4.3)"""

    @pytest.fixture
    def processor(self) -> VisualProcessor:
        return VisualProcessor(
            min_pixels=200704,  # 256 * 28 * 28
            max_pixels=802816,  # 512 * 28 * 28
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
            dtype="float16",
        )

    # ---- Case 1.4.1: 归一化值域 ----

    def test_normalize_maps_to_minus_one_to_one(
        self, processor: VisualProcessor, sample_image: np.ndarray,
    ):
        """uint8 [0,255] → 归一化后应在 [-1, 1] 范围内。"""
        result = processor.preprocess(sample_image)

        assert result.min() >= -1.0
        assert result.max() <= 1.0

    def test_black_image_normalized_to_minus_one(
        self, processor: VisualProcessor,
    ):
        """纯黑图像 (0,0,0) → 归一化后 ≈ -1。"""
        black = np.zeros((256, 256, 3), dtype=np.uint8)
        result = processor.preprocess(black)

        # (0/255 - 0.5) / 0.5 = -1.0
        assert result.min() == pytest.approx(-1.0, abs=0.01)

    def test_white_image_normalized_to_one(
        self, processor: VisualProcessor,
    ):
        """纯白图像 (255,255,255) → 归一化后 ≈ 1。"""
        white = np.full((256, 256, 3), 255, dtype=np.uint8)
        result = processor.preprocess(white)

        # (255/255 - 0.5) / 0.5 = 1.0
        assert result.max() == pytest.approx(1.0, abs=0.01)

    # ---- Case 1.4.2: 高分辨率 resize ----

    def test_large_image_resized_down(
        self, processor: VisualProcessor, large_image: np.ndarray,
    ):
        """4K 图像应被缩小到 max_pixels 以内。"""
        result = processor.preprocess(large_image)

        h, w = result.shape[:2]
        assert h * w <= 802816

    def test_small_image_resized_up(
        self, processor: VisualProcessor, tiny_image: np.ndarray,
    ):
        """极小图像应被放大到 min_pixels 以上。"""
        result = processor.preprocess(tiny_image)

        h, w = result.shape[:2]
        assert h * w >= 200704

    def test_normal_size_image_unchanged(
        self, processor: VisualProcessor, sample_image: np.ndarray,
    ):
        """正常尺寸图像 (256×256=65536 < min_pixels) 应被放大但保持比例。"""
        result = processor.preprocess(sample_image)

        h, w = result.shape[:2]
        assert h * w >= 200704

    # ---- Case 1.4.3: Token 估算 ----

    def test_estimate_visual_tokens_256x256(self):
        """256×256 图像 → 约 83 tokens。"""
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        tokens = VisualProcessor.estimate_visual_tokens(image)
        assert tokens == (256 * 256) // (28 * 28)  # ~83

    def test_estimate_visual_tokens_512x512(self):
        """512×512 图像 → 约 334 tokens。"""
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        tokens = VisualProcessor.estimate_visual_tokens(image)
        assert tokens == (512 * 512) // (28 * 28)  # ~334

    def test_output_dtype_is_correct(
        self, processor: VisualProcessor, sample_image: np.ndarray,
    ):
        """输出 dtype 应为 float16。"""
        result = processor.preprocess(sample_image)
        assert result.dtype == np.float16

    # ---- 错误路径 ----

    def test_ring_buffer_out_of_bounds_index_raises(self):
        """越界索引应显式报错，不返回 None 或静默。"""
        buf = RingBuffer(capacity=3)
        buf.push(np.zeros((10, 10, 3), dtype=np.uint8))
        # 索引 5 > capacity=3，应抛出 IndexError
        with pytest.raises(IndexError):
            buf.get_frame(5)

    def test_ring_buffer_negative_out_of_bounds_raises(self):
        """负索引越界也应显式报错。"""
        buf = RingBuffer(capacity=3)
        buf.push(np.zeros((10, 10, 3), dtype=np.uint8))
        with pytest.raises(IndexError):
            buf.get_frame(-5)  # 只有 1 帧，-5 越界

    def test_preprocess_grayscale_image_raises(self, processor: VisualProcessor):
        """输入灰度图（缺少通道维度）应显式报错。"""
        gray = np.zeros((256, 256), dtype=np.uint8)  # (H, W) 无通道
        with pytest.raises((ValueError, IndexError)):
            processor.preprocess(gray)

    def test_preprocess_batched_input_raises(self, processor: VisualProcessor):
        """输入 batch 维度（4D tensor）应显式报错。"""
        batch = np.zeros((4, 256, 256, 3), dtype=np.uint8)
        with pytest.raises((ValueError, IndexError)):
            processor.preprocess(batch)

    def test_ring_buffer_get_latest_returns_copy_not_reference_modify(
        self, sample_image: np.ndarray,
    ):
        """修改 get_latest() 返回值不应影响缓冲区（显式引用隔离验证）。"""
        buf = RingBuffer(capacity=5)
        buf.push(sample_image.copy())
        original_first_pixel = buf.get_latest()[0, 0, 0]

        # 修改取出的副本
        leaked = buf.get_latest()
        leaked[0, 0, :] = [255, 255, 255]

        # 缓冲区中原始值应不变
        current = buf.get_latest()
        assert current[0, 0, 0] == original_first_pixel
