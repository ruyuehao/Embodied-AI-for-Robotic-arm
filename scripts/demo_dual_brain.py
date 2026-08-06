"""
Dual-Brain Demo — complex instruction → LLM image understanding & decomposition → SmolVLA execution (competition submission demo)

Pipeline:
  user complex instruction (e.g. "help me put the red book on the desk onto the bookshelf")
    → visual snapshot (3 images: head overview + left wrist + right wrist, with viewpoint labels)
    → Qwen3-VL-4B inspects the scene → decomposes into atomic instructions (aligned with the training set task format)
    → atomic instruction injected into SmolVLA (fine-tuned 14-DoF)
    → SafetyFilter check + action clamping
    → dual-arm execution (piper left/right)
    → task determination + rendered video + metrics (incl. ROCm GPU status sampling)

Review criteria alignment:
  - Robot capability (30): closed-loop dual-arm task execution + phase/success rate
  - AMD ROCm adoption (20): training + inference entirely on AMD Radeon GPU, rocm-smi GPU status sampling
  - Innovation (20): dual-brain architecture (LLM image decomposition + VLA execution + safety layer)
  - Application value (20): bimanual cooperative manipulation (complex natural language → atomic actions)
  - Open-source contribution (10): lerobot/genesis adaptation

Usage:
  python scripts/demo_dual_brain.py \
      --user-command "pass the red book on the desk to the right arm, then put it on the bookshelf" \
      --n-steps 200
"""

from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user-command", default="pass the red book on the desk to the right arm, then put it on the bookshelf")
    ap.add_argument("--task", default="handover_book")
    ap.add_argument("--llm-path", default=str(PROJECT_ROOT / "models/llm/Qwen--Qwen3-VL-4B-Instruct"))
    ap.add_argument("--policy-path", default=str(PROJECT_ROOT / "checkpoints/smolvla_bimanual_v2/final"))
    ap.add_argument("--n-steps", type=int, default=200)
    ap.add_argument("--save-video", action="store_true", default=True)
    args = ap.parse_args()

    from src.brain.orchestrator import LLMOrchestrator
    from src.envs.bimanual_genesis_env import BimanualGenesisEnv
    from src.core.safety_filter import SafetyFilter
    from src.perception.snapshot import SnapshotService
    from scenes.bimanual_scene import BimanualSceneConfig

    device = torch.device("cuda")
    t_start = time.time()
    summary = {
        "user_command": args.user_command,
        "task": args.task,
        "policy": str(args.policy_path),
        "device": str(device),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        "flow": "complex command -> visual snapshot (3 cams) -> LLM decompose -> SmolVLA -> dual-arm execution",
    }

    # ═══ 0. Create the scene first (for snapshot capture + reused during execution) ═══
    left = np.array([-0.225, 0.329, -0.307, -0.065, 0.047, 0.049, 0.035, -0.035])
    right = np.array([0.175, 0.329, -0.307, -0.065, 0.047, 0.049, 0.035, -0.035])
    scene_cfg = BimanualSceneConfig(seed=42, task=args.task, left_home=left, right_home=right)
    env = BimanualGenesisEnv(scene_cfg, max_joint_step=0.12)
    safety = SafetyFilter(min_arm_distance=0.10, control_dt=0.1)
    env.set_safety_filter(safety)
    snap = SnapshotService()
    snap.bind_env(env)
    env.initialize()
    env.reset()
    print(f"═══ user complex instruction: {args.user_command} ═══")

    # ═══ 1. Visual snapshot: 3 camera images + viewpoint labels ═══
    t_snap = time.time()
    images = snap.capture()
    summary["snapshot_s"] = round(time.time() - t_snap, 2)
    print(f"\nvisual snapshot ({summary['snapshot_s']}s): 3 images")
    for label, img in images:
        print(f"  [{label[:35]}...] {img.shape}")

    # ═══ 2. Decision layer: LLM inspects the image for the complex instruction → decomposes into atomic instructions ═══
    llm = LLMOrchestrator(model_path=args.llm_path, load_in_4bit=False,
                          max_new_tokens=128, temperature=0.0)
    t_llm_load = time.time()
    llm.load()
    summary["llm_load_s"] = round(time.time() - t_llm_load, 2)
    summary["llm_vram_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)

    t_llm = time.time()
    decision = llm.infer_bimanual_visual(
        images,
        f"User wants: {args.user_command}. Inspect the scene and decompose it into ONE atomic dual-arm instruction.",
        [],
    )
    summary["llm_infer_s"] = round(time.time() - t_llm, 2)
    instruction = decision["instruction"]
    print(f"\nLLM image decomposition ({summary['llm_infer_s']}s): {instruction.strip()}")
    print(f"  matched task: {decision['task_index']} {decision['task_name']}  need_vision={decision['need_vision']}")
    summary["llm_instruction"] = instruction.strip()
    summary["llm_task_match"] = decision["task_name"]

    # ═══ 3. Execution layer: SmolVLA (v2 final) ═══
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    t_vla_load = time.time()
    policy = SmolVLAPolicy.from_pretrained(args.policy_path).to(device).eval()
    cfg_p = policy.config
    preprocess, postprocess = make_pre_post_processors(
        cfg_p, args.policy_path,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    summary["vla_load_s"] = round(time.time() - t_vla_load, 2)
    summary["vla_total_vram_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    print(f"\nSmolVLA loaded (action={cfg_p.output_features['action'].shape[0]}-D)")

    env._task = instruction.strip()   # inject the atomic instruction decomposed by the LLM
    obs = env.reset()
    print("scene + safety layer + snapshot ready\n")

    # ═══ 4. Closed-loop execution + ROCm GPU status sampling ═══
    print(f"═══ dual-arm closed-loop execution, {args.n_steps} steps ═══")
    pred_actions, safety_blocks, task_phases = [], [], []
    video_frames = []
    gpu_samples = []
    t_loop = time.time()

    def _sample_gpu():
        import subprocess
        try:
            mem = subprocess.run(["rocm-smi", "--showmeminfo", "vram"], capture_output=True, text=True, timeout=5)
            use = subprocess.run(["rocm-smi", "--showuse"], capture_output=True, text=True, timeout=5)
            temp = subprocess.run(["rocm-smi", "--showtemp"], capture_output=True, text=True, timeout=5)
            power = subprocess.run(["rocm-smi", "--showpower"], capture_output=True, text=True, timeout=5)
            def _grep(out, key):
                for line in out.stdout.splitlines():
                    if key in line and "=====" not in line:
                        return line.split(":")[-1].strip()
                return None
            return {
                "vram_used_gb": _grep(mem, "VRAM Total Used Memory"),
                "gpu_use_pct": _grep(use, "GPU use"),
                "temp_c": _grep(temp, "Temperature"),
                "power_w": _grep(power, "Average Graphics Package Power"),
            }
        except Exception as e:
            return {"error": str(e)[:50]}

    for step in range(args.n_steps):
        if step % 40 == 0:
            gpu_samples.append({"step": step, **_sample_gpu()})
        batch = preprocess(obs)
        with torch.inference_mode():
            pred = policy.select_action(batch)
        action_14d = np.asarray(postprocess(pred)).reshape(-1)[:14]
        obs, rew, done, info = env.step(action_14d)
        pred_actions.append(action_14d)
        safety_blocks.append(info.get("safety_blocked", False))
        task_phases.append(info.get("task", {}).get("phase", "idle"))

        if args.save_video and step % 4 == 0:
            from PIL import Image
            video_frames.append(Image.fromarray(env.scene.get_image("head_cam")))

        if step % 40 == 0 or done:
            ph = info.get("task", {}).get("phase", "?")
            sb = " ⚠safety blocked" if info.get("safety_blocked") else ""
            print(f"  step {step:4d} | phase={ph} | state[:4]={np.round(obs['observation.state'][:4],2)}{sb}")

        if done:
            print(f"  ✅ task completed at step {step} (reward={rew})")
            summary["task_done_step"] = step
            break

    elapsed_loop = time.time() - t_loop
    summary["loop_s"] = round(elapsed_loop, 2)
    summary["steps_run"] = len(pred_actions)
    summary["step_time_s"] = round(elapsed_loop / max(1, len(pred_actions)), 4)
    summary["n_safety_blocks"] = int(sum(safety_blocks))
    from collections import Counter
    summary["phases"] = dict(Counter(task_phases))
    summary["gpu_samples"] = gpu_samples

    # ═══ 5. Save video + metrics ═══
    out_dir = PROJECT_ROOT / "demo_output"
    out_dir.mkdir(parents=True, exist_ok=True)
    if video_frames:
        vid = out_dir / "dual_brain_demo.gif"
        video_frames[0].save(vid, save_all=True, append_images=video_frames[1:],
                             duration=120, loop=0)
        summary["video"] = str(vid)

    summary["total_s"] = round(time.time() - t_start, 2)
    (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    np.savez(out_dir / "demo_actions.npz", pred_actions=np.array(pred_actions))
    print(f"\n═══ Demo done ═══")
    print(f"  video: {summary.get('video')}")
    print(f"  metrics: {out_dir / 'demo_summary.json'}")
    print(f"  total time: {summary['total_s']}s, per step: {summary['step_time_s']}s")
    print(f"  safety blocks: {summary['n_safety_blocks']} times")
    print(f"  task phase distribution: {summary['phases']}")
    print(f"  GPU: {summary['gpu']} ({summary['vram_gb']}GB) ROCm")
    print("  ROCm GPU status sampling (rocm-smi):")
    for s in gpu_samples:
        print(f"    step {s.get('step'):4d} | VRAM={s.get('vram_used_gb')} | "
              f"utilization={s.get('gpu_use_pct')} | temperature={s.get('temp_c')} | power={s.get('power_w')}")

    llm.unload()


if __name__ == "__main__":
    main()
