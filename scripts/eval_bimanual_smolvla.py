"""
SmolVLA closed-loop bimanual inference — handover_book scene

Pipeline:
  1. Load the fine-tuned SmolVLA (checkpoints/smolvla_bimanual/final, 14-DoF)
  2. Initialize BimanualGenesisEnv (dual-arm piper + book/bookend + 3 cameras)
  3. Closed loop: observation (14-D state + 3 images) → preprocessor → select_action → postprocessor
                 → 14-D action → env.step → record trajectory → render video
  4. Compare: model actions vs dataset GT actions (per-frame comparison evaluation)

Usage:
  python scripts/eval_bimanual_smolvla.py --n-steps 300 [--save-video]
"""

from __future__ import annotations
import argparse, sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-path", default=str(PROJECT_ROOT / "checkpoints/smolvla_bimanual/final"))
    ap.add_argument("--n-steps", type=int, default=300)
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--gt-parquet", default=str(PROJECT_ROOT / "datasets/handover_book/data/chunk-000/file-000.parquet"))
    args = ap.parse_args()

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from src.envs.bimanual_genesis_env import BimanualGenesisEnv
    from scenes.bimanual_scene import BimanualSceneConfig

    device = torch.device("cuda")
    print(f"=== loading SmolVLA: {args.policy_path} ===")
    policy = SmolVLAPolicy.from_pretrained(args.policy_path).to(device).eval()
    cfg = policy.config
    print(f"  action_dim={cfg.output_features['action'].shape[0]}, "
          f"state_dim={cfg.input_features['observation.state'].shape[0]}, "
          f"cameras={list(cfg.image_features.keys())}")

    preprocess, postprocess = make_pre_post_processors(
        cfg, args.policy_path,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )

    # Dataset GT actions (per-frame comparison)
    gt_actions = None
    if Path(args.gt_parquet).exists():
        import pyarrow.parquet as pq
        gt_actions = pq.read_table(args.gt_parquet).to_pandas()["action"].to_numpy()
        print(f"  GT actions: {len(gt_actions)} frames")

    # Scene initial pose = handover_book frame 0
    left = np.array([-0.225, 0.329, -0.307, -0.065, 0.047, 0.049, 0.035, -0.035])
    right = np.array([0.175, 0.329, -0.307, -0.065, 0.047, 0.049, 0.035, -0.035])
    scene_cfg = BimanualSceneConfig(seed=42, left_home=left, right_home=right,
                                    book_pos=(0.65, 0.15, 0.75), bookend_pos=(0.9, -0.4, 0.75))
    env = BimanualGenesisEnv(scene_cfg)
    env.initialize()
    obs = env.reset()
    print("  Env ready, observation:", obs["observation.state"].shape)

    # ---- Closed-loop inference ----
    print(f"\n=== closed-loop inference, {args.n_steps} steps ===")
    pred_actions = []
    gt_used = []
    from PIL import Image
    video_frames = []

    for step in range(args.n_steps):
        # observation → batch → select_action → 14-D action
        batch = preprocess(obs)
        with torch.inference_mode():
            pred = policy.select_action(batch)
        action_14d = postprocess(pred)
        action_14d = np.asarray(action_14d).reshape(-1)[:14]
        pred_actions.append(action_14d)

        if gt_actions is not None and step < len(gt_actions):
            gt_used.append(np.asarray(gt_actions[step]).reshape(-1)[:14])

        # Execute
        obs, _, _, _ = env.step(action_14d)

        if args.save_video and step % 5 == 0:
            img = env.scene.get_image("head_cam")
            video_frames.append(Image.fromarray(img))

        if step % 50 == 0 or step == args.n_steps - 1:
            s = np.round(obs["observation.state"][:6], 3)
            a = np.round(action_14d[:6], 3)
            g = np.round(gt_used[-1][:6], 3) if gt_used else None
            print(f"  step {step:4d} | state[:6]={s} | pred[:6]={a}"
                  + (f" | gt[:6]={g}" if g is not None else ""))

    # ---- Evaluation ----
    print("\n=== evaluation ===")
    if gt_used and len(gt_used) == len(pred_actions):
        pa = np.array(pred_actions)
        ga = np.array(gt_used)
        # Per-dimension MAE
        mae = np.abs(pa - ga).mean(axis=0)
        print(f"  predicted vs GT mean MAE (14-D): {np.round(mae, 4)}")
        print(f"  left arm 6-joint MAE: {np.round(mae[:6].mean(), 4)}  right arm 6-joint MAE: {np.round(mae[7:13].mean(), 4)}")
        print(f"  gripper MAE: left={mae[6]:.4f} right={mae[13]:.4f}")
        # Joint angle error (radians → degrees)
        print(f"  mean joint angle error: {np.rad2deg(mae[:6].mean()):.2f}° (left) / {np.rad2deg(mae[7:13].mean()):.2f}° (right)")
    else:
        print("  no GT comparison")

    # Save video
    if args.save_video and video_frames:
        out = PROJECT_ROOT / "checkpoints" / "smolvla_bimanual" / "closed_loop.gif"
        out.parent.mkdir(parents=True, exist_ok=True)
        video_frames[0].save(out, save_all=True, append_images=video_frames[1:],
                             duration=100, loop=0)
        print(f"  video saved: {out}")

    np.savez(PROJECT_ROOT / "checkpoints" / "smolvla_bimanual" / "closed_loop_actions.npz",
             pred_actions=np.array(pred_actions),
             gt_actions=np.array(gt_used) if gt_used else None)
    print("  action trajectory saved: closed_loop_actions.npz")


if __name__ == "__main__":
    main()
