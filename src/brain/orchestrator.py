"""
LLMOrchestrator: LLM orchestrator.

Manages the lifecycle of Qwen3-VL-4B:
- Hot-standby activation (weights stay resident on GPU, KV Cache allocated on demand)
- Text-only inference
- Visual inference (image + text concatenated input)
- Standby state (releases KV Cache, keeps weights)
"""

from typing import Optional
import torch
import numpy as np
from PIL import Image


class LLMOrchestrator:
    """
    Qwen3-VL-4B orchestrator.

    Core design principles:
    - Model weights stay resident on GPU and are never unloaded
    - Clear old KV Cache before inference and release it after inference
    - Concatenate image tokens + text context for visual inference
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

        # First detect bitsandbytes
        self._bnb_avail = False
        try:
            import bitsandbytes  # noqa: F401
            self._bnb_avail = True
        except ImportError:
            pass

    # ---- Lifecycle ----

    def load(self) -> None:
        """
        Load the model to GPU (called once at system startup).

        Prefers bitsandbytes NF4 quantization (~4-5GB),
        falls back to bfloat16 (~8GB) when unavailable.
        """
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        import torch

        if self._load_in_4bit and self._bnb_avail:
            print("[LLM] Loading with bitsandbytes NF4 quantization...")
            load_kwargs = {
                "load_in_4bit": True,
                "torch_dtype": torch.bfloat16,
                "device_map": self._device_map,
            }
            self._use_4bit = True
        else:
            print("[LLM] bitsandbytes unavailable, loading with bfloat16...")
            load_kwargs = {
                "torch_dtype": torch.bfloat16,
                "device_map": self._device_map,
            }
            self._use_4bit = False

        print("[LLM] Loading processor...")
        self._processor = AutoProcessor.from_pretrained(
            self._model_path, trust_remote_code=True
        )

        print("[LLM] Loading model...")
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(
            self._model_path,
            **load_kwargs,
        )

        self._is_loaded = True
        mem = torch.cuda.memory_allocated() / (1024 ** 3)
        params = sum(p.numel() for p in self._model.parameters()) / 1e9
        print(f"[LLM] Loaded: {params:.2f}B parameters, GPU memory ~{mem:.1f} GB")

    def unload(self) -> None:
        """Unload the model (called at system shutdown)."""
        self._model = None
        self._processor = None
        self._is_loaded = False
        torch.cuda.empty_cache()

    # ---- Inference interface ----

    def infer_text(
        self, system_prompt: str, user_content: str
    ) -> str:
        """
        Text-only inference (no visual input needed).

        Args:
            system_prompt: the system prompt
            user_content: the user message content

        Returns:
            The natural-language instruction string output by the LLM.
        """
        if not self._is_loaded:
            raise RuntimeError("LLM not loaded, please call load() first")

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

        # Cleanup
        del outputs, inputs
        torch.cuda.empty_cache()

        return response

    def infer_with_image(
        self, image: np.ndarray, system_prompt: str, context: str
    ) -> str:
        """
        Visual inference (image + text concatenation).

        Args:
            image: RGB image numpy (H, W, 3) uint8
            system_prompt: the system prompt
            context: text context (why the image is needed, working memory, etc.)

        Returns:
            The corrected instruction string output by the LLM.
        """
        if not self._is_loaded:
            raise RuntimeError("LLM not loaded, please call load() first")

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

        # Cleanup
        del outputs, inputs, pil_image
        torch.cuda.empty_cache()

        return response

    # ---- Dual-arm task inference ----

    def infer_bimanual_task(self, user_command: str, working_memory: list[str] | None = None) -> dict:
        """
        Dual-arm task decision inference (output aligned with the training set task format).

        Args:
            user_command: the user's instruction (Chinese/English)
            working_memory: list of working-memory events (optional)

        Returns:
            {
                "instruction": str,          # normalized dual-arm division-of-labor instruction (ends with \\n)
                "raw": str,                  # raw LLM output
                "task_index": int | None,    # index of the matched known task (None if no match)
                "task_name": str | None,     # name of the matched task
                "need_vision": bool,         # whether a visual snapshot was requested
            }
        """
        if not self._is_loaded:
            raise RuntimeError("LLM not loaded, please call load() first")

        from .prompts import (
            SYSTEM_PROMPT_BIMANUAL,
            build_text_prompt,
            extract_instruction,
            normalize_instruction,
            find_matching_task,
        )

        user_content = build_text_prompt(user_command, working_memory or [])
        raw = self.infer_text(SYSTEM_PROMPT_BIMANUAL, user_content)

        need_vision = "<NEED_VISION>" in raw
        instruction = extract_instruction(raw)
        normalized = normalize_instruction(instruction) if not need_vision else ""
        task_index, task_name = find_matching_task(instruction)

        return {
            "instruction": normalized,
            "raw": raw,
            "task_index": task_index,
            "task_name": task_name,
            "need_vision": need_vision,
        }

    # ---- Multi-image visual inference (visual snapshot) ----

    def infer_with_images(
        self,
        images: list[tuple[str, np.ndarray]],
        system_prompt: str,
        context: str,
    ) -> str:
        """
        Multi-image visual inference (for visual snapshots).

        Args:
            images: [(view label, RGB image numpy (H,W,3) uint8), ...]
                    e.g. [("head view (overhead)", head_img), ("left wrist view", lw_img), ("right wrist view", rw_img)]
            system_prompt: the system prompt
            context: text context (why the image is needed, working memory, etc.)

        Returns:
            The corrected instruction string output by the LLM.
        """
        if not self._is_loaded:
            raise RuntimeError("LLM not loaded, please call load() first")

        # Build the user content with multiple images + view labels
        content: list[dict] = []
        for label, img in images:
            pil_image = Image.fromarray(img)
            content.append({"type": "image", "image": pil_image})
            content.append({"type": "text", "text": f"[{label}]"})
        content.append({"type": "text", "text": context})

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        pil_images = [Image.fromarray(img) for _, img in images]
        inputs = self._processor(
            text=text, images=pil_images, return_tensors="pt"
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

        del outputs, inputs, pil_images
        torch.cuda.empty_cache()

        return response

    # ---- Dual-arm visual decision (snapshot → view → instruction) ----

    def infer_bimanual_visual(
        self,
        images: list[tuple[str, np.ndarray]],
        context: str,
        working_memory: list[str] | None = None,
    ) -> dict:
        """
        Dual-arm visual snapshot decision: 3 camera images → view them → dual-arm instruction.

        Args:
            images: [(view label, RGB image), ...], e.g. [("head view", head), ("left wrist view", lw), ("right wrist view", rw)]
            context: the reason the snapshot was triggered
            working_memory: list of working-memory events (optional)

        Returns:
            Same dict as infer_bimanual_task (instruction/raw/task_index/task_name/need_vision)
        """
        from .prompts import (
            SYSTEM_PROMPT_BIMANUAL,
            build_visual_prompt,
            extract_instruction,
            normalize_instruction,
            find_matching_task,
        )

        user_content = build_visual_prompt(context, working_memory or [])
        raw = self.infer_with_images(images, SYSTEM_PROMPT_BIMANUAL, user_content)

        need_vision = "<NEED_VISION>" in raw
        instruction = extract_instruction(raw)
        normalized = normalize_instruction(instruction) if not need_vision else ""
        task_index, task_name = find_matching_task(instruction)

        return {
            "instruction": normalized,
            "raw": raw,
            "task_index": task_index,
            "task_name": task_name,
            "need_vision": need_vision,
        }

    # ---- Hot-standby management ----

    def activate_context(self) -> None:
        """
        Activate the inference context — wake up from Standby.

        Clears residual GPU data from the previous inference (KV Cache, etc.) to prepare for the next round.
        """
        if self._model is not None:
            # Simplest way to clear the KV Cache: call empty_cache
            torch.cuda.empty_cache()

    def standby(self) -> None:
        """
        Enter the hot-standby state.

        Releases the KV Cache while keeping the model weights on GPU.
        """
        torch.cuda.empty_cache()

    # ---- Properties ----

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @property
    def model(self):
        return self._model

    @property
    def processor(self):
        return self._processor
