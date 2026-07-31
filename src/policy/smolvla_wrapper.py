"""
SmolVLAWrapper：SmolVLA 策略封装。

封装 LeRobot 官方 SmolVLA (lerobot/smolvla_base, ~450M) 模型的加载与推理：
- 架构: Flow Matching VLA = SigLIP 视觉编码器 + SmolLM2 文本编码器 + Action Expert (cross-attention)
- 语言条件: 通过 observation.language.tokens 传入 tokenized 指令
- 输出: 50 步 action chunk, 取第一步 (6,) 关节动作
- 常驻 GPU，24 小时在线
- 高频闭环：接收 (image + state + instruction) → 输出 action vector
- 不负责：任务分解、长期规划、语义理解
"""

from typing import Optional
import numpy as np
import torch


class SmolVLAWrapper:
    """
    SmolVLA 策略封装。

    输入：RGB 图像 + tokenized 自然语言指令
    输出：动作向量（关节位置增量）
    """

    def __init__(
        self,
        model_path: str,
        control_frequency: float = 30.0,
    ):
        self._model_path = model_path
        self._control_frequency = control_frequency

        self._model = None           # SmolVLAPolicy 实例
        self._tokenizer = None       # SmolVLM2 tokenizer
        self._is_loaded: bool = False

        # 当前活跃的指令
        self._current_instruction: str = ""
        # 预 tokenize 的指令（缓存，避免每帧重复 tokenize）
        self._cached_tokens: Optional[dict] = None

        # 从模型 config 读取的维度
        self._action_dim: int = 6
        self._tokenizer_max_length: int = 48

    # ---- 生命周期 ----

    def load(self) -> None:
        """
        加载 SmolVLA 模型和对应 tokenizer 到 GPU。

        应在系统启动时调用一次，之后权重常驻显存。
        预计显存占用：~1.5-2GB。
        """
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from transformers import AutoTokenizer

        print("[SmolVLA] 加载 policy...")
        self._model = SmolVLAPolicy.from_pretrained(self._model_path)
        self._model.to("cuda")
        self._model.eval()

        cfg = self._model.config
        self._action_dim = cfg.output_features["action"].shape[0]
        self._tokenizer_max_length = getattr(cfg, "tokenizer_max_length", 48)

        # 2 相机 (top + side)，camera3 闲置占位
        cfg.empty_cameras = 1
        print(f"[SmolVLA] 加载完成, action_dim={self._action_dim}, "
              f"empty_cameras={cfg.empty_cameras}")

        # 加载 SmolVLM2 tokenizer（来自 vlm_model_name）
        vlm_name = getattr(cfg, "vlm_model_name", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        print(f"[SmolVLA] 加载 tokenizer: {vlm_name}")
        self._tokenizer = AutoTokenizer.from_pretrained(vlm_name)

        self._is_loaded = True

        mem = torch.cuda.memory_allocated() / (1024 ** 3)
        print(f"[SmolVLA] 加载完成，显存占用 ~{mem:.1f} GB, "
              f"action_dim={self._action_dim}")

    def unload(self) -> None:
        """卸载模型（仅系统关闭时调用）。"""
        self._model = None
        self._tokenizer = None
        self._cached_tokens = None
        self._is_loaded = False

    # ---- 指令注入 ----

    def set_instruction(self, instruction: str) -> None:
        """
        设置当前任务指令。LLM 每次输出新指令后调用。

        SmolVLA 要求指令以 \\n 结尾。
        """
        text = instruction.strip()
        if not text.endswith("\n"):
            text += "\n"
        self._current_instruction = text

        # 预热 tokenize（避免每帧 tokenize）
        if self._tokenizer is not None:
            self._cached_tokens = self._tokenize(text)
        else:
            self._cached_tokens = None

    # ---- 推理 ----

    def predict(self, observation: dict) -> np.ndarray:
        """
        单步推理：给定当前观测，输出动作向量。

        observation 格式（numpy）:
        {
            "observation.state": np.ndarray,           # (6,)
            "observation.images.camera1": np.ndarray,  # (3, 256, 256) float32
            "observation.images.camera2": np.ndarray,  # (3, 256, 256) float32
            "observation.images.camera3": np.ndarray,  # (3, 256, 256) float32
            "task": str,                                # 自然语言指令（备用）
        }

        Returns:
            action: (6,) numpy — 从 50 步 chunk 中取第一步
        """
        if not self._is_loaded or self._model is None:
            raise RuntimeError("SmolVLA 模型未加载，请先调用 load()")

        # 1. 构建 batch 维度 observation（全部移到 cuda）
        obs_batch = {
            "observation.state": torch.from_numpy(
                observation["observation.state"]
            ).float().unsqueeze(0).to("cuda"),
        }

        # 动态处理相机输入（允许缺失某些视角，不做假图填充）
        for cam_key in ["camera1", "camera2", "camera3"]:
            key = f"observation.images.{cam_key}"
            if key in observation:
                obs_batch[key] = torch.from_numpy(
                    observation[key]
                ).unsqueeze(0).to("cuda")

        # 2. 注入 language tokens
        tokens = self._cached_tokens
        if tokens is None:
            # fallback: 现场 tokenize
            tokens = self._tokenize(self._current_instruction or "do nothing\n")
        obs_batch["observation.language.tokens"] = tokens["input_ids"].to("cuda")
        obs_batch["observation.language.attention_mask"] = tokens["attention_mask"].to(
            dtype=torch.bool, device="cuda"
        )

        # 3. 推理
        with torch.no_grad():
            action_chunk = self._model.select_action(obs_batch)

        # 4. 取第一步，转 numpy
        action = action_chunk[0, 0].cpu().numpy()
        return action

    # ---- helpers ----

    def _tokenize(self, text: str) -> dict:
        """Tokenize 指令文本，返回 {"input_ids", "attention_mask"} tensors。"""
        return self._tokenizer(
            text,
            max_length=self._tokenizer_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

    # ---- 属性 ----

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def current_instruction(self) -> str:
        return self._current_instruction

    @property
    def control_period(self) -> float:
        """控制周期 (s)。"""
        return 1.0 / self._control_frequency

    @property
    def action_dim(self) -> int:
        return self._action_dim
