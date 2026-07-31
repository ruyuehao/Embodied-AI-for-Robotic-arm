"""
SmolVLA 微调 — 杂乱桌面整理

加载 gen_expert_data.py 生成的 LeRobot dataset，fine-tune lerobot/smolvla_base。

Recipe:
  - BF16 AMP
  - 冻结 vision encoder, 只训 expert + state_proj
  - batch=4, steps=2000, AdamW

用法:
  python scripts/train_smolvla.py --dataset-id local/smolvla-desk-org --n-steps 2000
"""

from __future__ import annotations
import argparse, json, random, time
from pathlib import Path

import numpy as np
import torch


def _delta_timestamps(indices, fps):
    if indices is None:
        return [0.0]
    return [i / fps for i in indices]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default="local/smolvla-desk-org")
    ap.add_argument("--pretrained", default="lerobot/smolvla_base")
    ap.add_argument("--n-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)  # VRAM 保守
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--output-dir", default="./checkpoints")
    ap.add_argument("--run-name", default="smolvla_desk")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device: {device}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU[{i}]: {p.name}  VRAM: {p.total_memory/1e9:.1f} GB")

    # ---- imports 兼容新旧 LeRobot ----
    try:
        from lerobot.configs.types import FeatureType
        from lerobot.common.datasets.lerobot_dataset import (
            LeRobotDataset, LeRobotDatasetMetadata)
        from lerobot.common.datasets.utils import dataset_to_policy_features
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
    except ImportError:
        from lerobot.configs.types import FeatureType
        from lerobot.datasets.lerobot_dataset import (
            LeRobotDataset, LeRobotDatasetMetadata)
        from lerobot.datasets.utils import dataset_to_policy_features
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors

    # ---- dataset ----
    print(f"\n[train] loading: {args.dataset_id}")
    meta = LeRobotDatasetMetadata(args.dataset_id)
    print(f"  frames: {meta.total_frames}, episodes: {meta.total_episodes}, fps: {meta.fps}")

    features = dataset_to_policy_features(meta.features)
    output_features = {k: ft for k, ft in features.items()
                       if ft.type is FeatureType.ACTION}
    input_features = {k: ft for k, ft in features.items()
                      if k not in output_features}
    print(f"  input:  {list(input_features.keys())}")
    print(f"  output: {list(output_features.keys())}")

    # ---- policy ----
    print(f"\n[train] loading SmolVLA from {args.pretrained}")
    cfg = SmolVLAConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=50,
        n_action_steps=50,
        freeze_vision_encoder=True,
        train_expert_only=True,
        train_state_proj=True,
    )

    try:
        policy = SmolVLAPolicy.from_pretrained(args.pretrained, config=cfg, strict=False)
    except Exception:
        print("[train] fallback: loading safetensors")
        from safetensors.torch import load_file
        policy = SmolVLAPolicy(config=cfg)
        st = load_file(str(Path(args.pretrained) / "model.safetensors"))
        policy.load_state_dict(st, strict=False)

    policy.train()
    policy.to(device)

    total = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    print(f"  total: {total/1e6:.0f}M, trainable: {trainable/1e6:.1f}M, "
          f"frozen: {(total-trainable)/1e6:.0f}M")

    amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp else None
    if amp:
        print(f"[train] AMP: {amp_dtype}")

    preprocessor, postprocessor = make_pre_post_processors(
        cfg, dataset_stats=meta.stats)

    # ---- dataloader ----
    fps = meta.fps
    delta_timestamps = {
        "action": _delta_timestamps(cfg.action_delta_indices, fps),
    }
    for k in cfg.image_features:
        delta_timestamps[k] = _delta_timestamps(cfg.observation_delta_indices, fps)
    delta_timestamps["observation.state"] = _delta_timestamps(
        cfg.observation_delta_indices, fps)

    dataset = LeRobotDataset(args.dataset_id, delta_timestamps=delta_timestamps)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    print(f"\n[train] {len(dataset)} samples, batch={args.batch_size}, "
          f"workers={args.num_workers}")

    # ---- optimizer ----
    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    lr = args.lr or cfg.optimizer_lr
    opt = torch.optim.AdamW(trainable_params, lr=lr,
                            betas=cfg.optimizer_betas, eps=cfg.optimizer_eps,
                            weight_decay=cfg.optimizer_weight_decay)
    print(f"[train] AdamW lr={lr}")

    # ---- training loop ----
    save_dir = Path(args.output_dir) / args.run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    metrics = []
    step = 0
    epoch = 0
    t0 = time.time()

    print(f"\n[train] {args.n_steps} steps...")
    while step < args.n_steps:
        epoch += 1
        for batch in loader:
            if step >= args.n_steps:
                break

            ts = time.time()
            batch = preprocessor(batch)

            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp):
                loss, info = policy.forward(batch)

            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(
                trainable_params, cfg.optimizer_grad_clip_norm)
            opt.step()
            opt.zero_grad()
            dt = time.time() - ts

            rec = {
                "step": step, "epoch": epoch,
                "loss": float(loss.item()),
                "grad_norm": float(gnorm.item()) if hasattr(gnorm, "item") else float(gnorm),
                "lr": float(opt.param_groups[0]["lr"]),
                "step_time_s": float(dt),
            }
            metrics.append(rec)

            if step % args.log_every == 0 or step == args.n_steps - 1:
                elapsed = time.time() - t0
                print(f"  step {step:5d}/{args.n_steps} | loss {rec['loss']:.4f} | "
                      f"gnorm {rec['grad_norm']:.4f} | {dt:.2f}s | {elapsed:.0f}s")

            if args.save_every > 0 and step > 0 and step % args.save_every == 0:
                ckpt = save_dir / f"checkpoint_{step:06d}"
                policy.save_pretrained(ckpt)
                print(f"  [ckpt] {ckpt}")

            step += 1

    # ---- save final ----
    elapsed = time.time() - t0
    print(f"\n[train] done: {step} steps, {epoch} epochs, {elapsed:.0f}s")

    final = save_dir / "final"
    policy.save_pretrained(final)
    preprocessor.save_pretrained(final)
    postprocessor.save_pretrained(final)
    print(f"  model: {final}")

    summary = {
        "dataset_id": args.dataset_id, "pretrained": args.pretrained,
        "n_steps": step, "batch_size": args.batch_size,
        "lr": float(lr), "amp": amp,
        "total_time_s": float(elapsed),
        "final_loss": metrics[-1]["loss"] if metrics else None,
        "trainable_params": trainable,
        "total_params": total,
        "device": str(device),
    }
    (save_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    (save_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  metrics: {save_dir}")


if __name__ == "__main__":
    main()
