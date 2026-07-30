#!/usr/bin/env python3
"""
LLM 视觉推理验证：场景图像 → Qwen3-VL-4B → 整理规划。

用法:
    python test_llm_vision.py              # 跑一轮
    python test_llm_vision.py --rounds 3   # 跑多轮
"""

import sys, os, argparse
sys.path.insert(0, "/persistent/mine")

import numpy as np
import torch
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

LLM_PATH = "/persistent/mine/models/llm/Qwen--Qwen3-VL-4B-Instruct"

SYSTEM_PROMPT = """You are a robotic arm controller. Your task is to tidy up a cluttered desk.

On the desk there are objects that need to be placed in their correct zones:
- Mugs and tumblers → coaster (top-right area)
- Pens, scissors → pen holder (top-left area)
- Books, staplers, glasses cases, sticky notes → shelf (bottom-center area)

The robot arm is on a rail that can move along the x-axis (0.0m = left, 1.0m = right).

Rules:
1. Look at the image. Identify every object, its color, and whether it's upright or tipped over.
2. Plan the sequence. If objects are stacked, handle the top one first.
3. Output format (MUST follow exactly):
   Rail: <position in meters, 0.0 to 1.0>
   Step 1: <natural language instruction>
   Step 2: <natural language instruction>
   ...
4. Each instruction must name the object and its target zone.
5. Handle objects near current rail position first, then move rail for farther objects."""


def load_llm():
    """加载 Qwen3-VL-4B 到 GPU。"""
    print("正在加载 Qwen3-VL-4B (bfloat16)...")
    processor = AutoProcessor.from_pretrained(LLM_PATH, trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        LLM_PATH, torch_dtype=torch.bfloat16, device_map="auto",
    )
    mem = torch.cuda.memory_allocated() / 1e9
    print(f"✅ 加载完成，显存: {mem:.1f} GB")
    return model, processor


def build_prompt(spawned_objects: list) -> str:
    """构建包含物体清单的 prompt。"""
    lines = [f"- {s.obj.name} → {s.target_zone}" for s in spawned_objects]
    obj_text = "\n".join(lines)
    return obj_text


def infer_plan(model, processor, image: np.ndarray, obj_text: str) -> str:
    """LLM 视觉推理，返回整理规划。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": f"Objects on the desk:\n{obj_text}\n\nAnalyze the image and output your tidying plan:"},
        ]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(
        text=[text], images=[image],
        return_tensors="pt", padding=True,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.3, do_sample=False)

    response = processor.decode(outputs[0], skip_special_tokens=True)
    if "assistant" in response:
        response = response.split("assistant")[-1].strip()

    del outputs, inputs
    torch.cuda.empty_cache()
    return response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1, help="推理轮数")
    args = parser.parse_args()

    # 构建场景
    from scenes.desk_scene import DeskScene, SceneConfig
    import genesis as gs
    try:
        gs.destroy()
    except Exception:
        pass

    config = SceneConfig()
    scene = DeskScene(config)
    scene.build()

    # 加载 LLM
    model, processor = load_llm()

    for r in range(args.rounds):
        spawned = scene.reset()
        obj_text = build_prompt(spawned)
        image = scene.get_image()

        print(f"\n{'='*60}")
        print(f"  第 {r+1}/{args.rounds} 轮")
        print(f"{'='*60}")
        print(f"物体 ({len(spawned)} 个):")
        for s in spawned:
            print(f"  {s.obj.name:15s} → {s.target_zone}")

        print(f"\n正在推理...")
        plan = infer_plan(model, processor, image, obj_text)

        print(f"\n{'─'*60}")
        print(plan)
        print(f"{'─'*60}")


if __name__ == "__main__":
    main()
