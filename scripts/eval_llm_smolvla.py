"""
LLM → SmolVLA closed-loop bimanual integration test.

Pipeline: user instruction → Qwen3-VL-4B (decision) → bimanual instruction (aligned with the training set format)
         → SmolVLA (fine-tuned 14-DoF) → BimanualGenesisEnv → dual-arm execution

Usage:
  python scripts/eval_llm_smolvla.py --user-command "pass the red book to the right arm and put it on the bookshelf" --n-steps 50
"""

from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.brain.orchestrator import LLMOrchestrator
from src.brain.prompts import normalize_instruction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-command", default="pass the red book to the right arm, then put it on the bookshelf")
    ap.add_argument("--llm-path", default=str(PROJECT_ROOT / "models/llm/Qwen--Qwen3-VL-4B-Instruct"))
    ap.add_argument("--policy-path", default=str(PROJECT_ROOT / "checkpoints/smolvla_bimanual/final"))
    ap.add_argument("--n-steps", type=int, default=50)
    args = ap.parse_args()

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from src.envs.bimanual_genesis_env import BimanualGenesisEnv
    from scenes.bimanual_scene import BimanualSceneConfig

    device = torch.device("cuda")

    # ── 1. LLM decision ──
    print(f"=== user instruction: {args.user_command} ===")
    llm = LLMOrchestrator(model_path=args.llm_path, load_in_4bit=False,
                          max_new_tokens=128, temperature=0.0)
    llm.load()
    decision = llm.infer_bimanual_task(args.user_command)
    instruction = decision["instruction"] if not decision["need_vision"] else "do nothing\n"
    print(f"LLM decision: {instruction.strip()}")
    print(f"  matched task: {decision['task_index']} {decision['task_name']}")

    # ── 2. SmolVLA loading ──
    print(f"\n=== loading SmolVLA: {args.policy_path} ===")
    policy = SmolVLAPolicy.from_pretrained(args.policy_path).to(device).eval()
    cfg = policy.config
    preprocess, postprocess = make_pre_post_processors(
        cfg, args.policy_path,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )

    # ── 3. Environment ──
    left = np.array([-0.225, 0.329, -0.307, -0.065, 0.047, 0.049, 0.035, -0.035])
    right = np.array([0.175, 0.329, -0.307, -0.065, 0.047, 0.049, 0.035, -0.035])
    scene_cfg = BimanualSceneConfig(seed=42, left_home=left, right_home=right,
                                    book_pos=(0.65, 0.15, 0.75), bookend_pos=(0.9, -0.4, 0.75))
    env = BimanualGenesisEnv(scene_cfg)
    env.initialize()
    env._task = instruction.strip()   # inject the LLM instruction as the task
    obs = env.reset()
    print(f"Env ready, task={env.task[:50]}...")

    # ── 4. Closed-loop execution ──
    print(f"\n=== closed-loop execution, {args.n_steps} steps ===")
    video_frames = []
    for step in range(args.n_steps):
        batch = preprocess(obs)
        with torch.inference_mode():
            pred = policy.select_action(batch)
        action_14d = np.asarray(postprocess(pred)).reshape(-1)[:14]
        obs, _, _, info = env.step(action_14d)
        if step % 10 == 0:
            s = np.round(obs["observation.state"][:6], 3)
            print(f"  step {step:3d} | state[:6]={s} | action[:6]={np.round(action_14d[:6],3)}")
        if step % 5 == 0:
            from PIL import Image
            video_frames.append(Image.fromarray(env.scene.get_image("head_cam")))

    # Save video
    if video_frames:
        out = PROJECT_ROOT / "checkpoints" / "smolvla_bimanual" / "llm_smolvla_closed_loop.gif"
        out.parent.mkdir(parents=True, exist_ok=True)
        video_frames[0].save(out, save_all=True, append_images=video_frames[1:],
                             duration=100, loop=0)
        print(f"  video saved: {out}")

    llm.unload()
    print("\n✅ LLM → SmolVLA closed-loop integration test complete")


if __name__ == "__main__":
    main()
