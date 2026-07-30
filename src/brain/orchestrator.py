"""
LLMOrchestrator：LLM 编排器。

管理 Qwen3-VL-4B 的生命周期：
- 热备激活（权重常驻 GPU，按需分配 KV Cache）
- 纯文本推理
- 视觉推理（图像 + 文本拼接输入）
- Standby 状态（释放 KV Cache，保留权重）
"""

from typing import Optional
import torch
import numpy as np
from PIL import Image


class LLMOrchestrator:
    """
    Qwen3-VL-4B 编排器。

    核心设计原则：
    - 模型权重常驻 GPU，永不卸载
    - 推理前清空旧 KV Cache，推理后释放
    - 视觉推理时拼接图像 Token + 文本上下文
    """

    def __init__(
        self,
        model_path: str,
        load_in_4bit: bool = True,
        device_map: str = "auto",
        max_new_tokens: int = 256,
        temperature: float = 0.3,
    ):
        self._model_path = model_path
        self._load_in_4bit = load_in_4bit
        self._device_map = device_map
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature

        self._model = None           # Qwen3VLForConditionalGeneration
        self._processor = None       # AutoProcessor
        self._is_loaded: bool = False
        self._use_4bit: bool = False

        # 先检测 bitsandbytes
        self._bnb_avail = False
        try:
            import bitsandbytes  # noqa: F401
            self._bnb_avail = True
        except ImportError:
            pass

    # ---- 生命周期 ----

    def load(self) -> None:
        """
        加载模型到 GPU（系统启动时调用一次）。

        优先 bitsandbytes NF4 量化 (~4-5GB)，
        不可用时回退 bfloat16 (~8GB)。
        """
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        import torch

        if self._load_in_4bit and self._bnb_avail:
            print("[LLM] 使用 bitsandbytes NF4 量化加载...")
            load_kwargs = {
                "load_in_4bit": True,
                "torch_dtype": torch.bfloat16,
                "device_map": self._device_map,
            }
            self._use_4bit = True
        else:
            print("[LLM] bitsandbytes 不可用，使用 bfloat16 加载...")
            load_kwargs = {
                "torch_dtype": torch.bfloat16,
                "device_map": self._device_map,
            }
            self._use_4bit = False

        print("[LLM] 加载 processor...")
        self._processor = AutoProcessor.from_pretrained(
            self._model_path, trust_remote_code=True
        )

        print("[LLM] 加载模型...")
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            self._model_path,
            **load_kwargs,
        )

        self._is_loaded = True
        mem = torch.cuda.memory_allocated() / (1024 ** 3)
        params = sum(p.numel() for p in self._model.parameters()) / 1e9
        print(f"[LLM] 加载完成: {params:.2f}B 参数, 显存 ~{mem:.1f} GB")

    def unload(self) -> None:
        """卸载模型（系统关闭时调用）。"""
        self._model = None
        self._processor = None
        self._is_loaded = False
        torch.cuda.empty_cache()

    # ---- 推理接口 ----

    def infer_text(
        self, system_prompt: str, user_content: str
    ) -> str:
        """
        纯文本推理（无需视觉输入）。

        Args:
            system_prompt: 系统提示词
            user_content: 用户消息内容

        Returns:
            LLM 输出的自然语言指令字符串。
        """
        if not self._is_loaded:
            raise RuntimeError("LLM 未加载，请先调用 load()")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(text=text, return_tensors="pt").to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                temperature=self._temperature,
                do_sample=self._temperature > 0,
            )

        response = self._processor.decode(outputs[0], skip_special_tokens=True)
        if "assistant" in response:
            response = response.split("assistant")[-1].strip()

        # 清理
        del outputs, inputs
        torch.cuda.empty_cache()

        return response

    def infer_with_image(
        self, image: np.ndarray, system_prompt: str, context: str
    ) -> str:
        """
        视觉推理（图像 + 文本拼接）。

        Args:
            image: RGB 图像 numpy (H, W, 3) uint8
            system_prompt: 系统提示词
            context: 文本上下文（为什么需要看图、工作记忆等）

        Returns:
            LLM 输出的修正指令字符串。
        """
        if not self._is_loaded:
            raise RuntimeError("LLM 未加载，请先调用 load()")

        # numpy → PIL
        pil_image = Image.fromarray(image)

        messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_image},
                    {"type": "text", "text": context},
                ],
            },
        ]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._processor(
            text=text, images=[pil_image], return_tensors="pt"
        ).to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                temperature=self._temperature,
                do_sample=self._temperature > 0,
            )

        response = self._processor.decode(outputs[0], skip_special_tokens=True)
        if "assistant" in response:
            response = response.split("assistant")[-1].strip()

        # 清理
        del outputs, inputs, pil_image
        torch.cuda.empty_cache()

        return response

    # ---- 热备管理 ----

    def activate_context(self) -> None:
        """
        激活推理上下文 — 从 Standby 唤醒。

        清空上次推理的 GPU 残留（KV Cache 等），准备新一轮推理。
        """
        if self._model is not None:
            # 清空 KV Cache 的最简单方式：调用 empty_cache
            torch.cuda.empty_cache()

    def standby(self) -> None:
        """
        进入热备状态。

        释放 KV Cache，保留模型权重在 GPU。
        """
        torch.cuda.empty_cache()

    # ---- 属性 ----

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def model(self):
        return self._model

    @property
    def processor(self):
        return self._processor
