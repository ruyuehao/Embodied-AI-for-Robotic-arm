"""
SmolVLA bimanual (14-DoF) fine-tuning — FluxBisimData

Adapted from train_smolvla.py:
  - Dataset: local/fluxbisim (5 FluxBisimData tasks merged, ALOHA 14-DoF)
  - Starting point: mine/models/vla (local SmolVLA weights, incl. VLM; state/action projections are both 32-D, naturally compatible with 14-D)
  - input/output features are inferred automatically from the dataset meta (state=14, action=14, 3 images)

Usage:
  python scripts/train_smolvla_bimanual.py --n-steps 2000 --run-name smolvla_bimanual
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
    ap.add_argument("--dataset-id", default="local/fluxbisim")
    ap.add_argument("--dataset-root", type=Path, default=None,
                    help="merged dataset root directory (default HF_LEROBOT_HOME/local/fluxbisim)")
    ap.add_argument("--pretrained", default="models/vla",
                    help="starting point weight directory (default mine/models/vla, local)")
    ap.add_argument("--n-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)  # conservative VRAM (ROCm 24GB)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--output-dir", default="./checkpoints")
    ap.add_argument("--run-name", default="smolvla_bimanual")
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
            mem = getattr(p, "total_memory", getattr(p, "total_mem", 0))
            print(f"  GPU[{i}]: {p.name}  VRAM: {mem/1e9:.1f} GB")

    # ---- imports compatible with old/new LeRobot ----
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
    kw = {} if args.dataset_root is None else {"root": str(args.dataset_root)}
    meta = LeRobotDatasetMetadata(args.dataset_id, **kw)
    print(f"  frames: {meta.total_frames}, episodes: {meta.total_episodes}, fps: {meta.fps}")

    features = dataset_to_policy_features(meta.features)
    output_features = {k: ft for k, ft in features.items()
                       if ft.type is FeatureType.ACTION}
    input_features = {k: ft for k, ft in features.items()
                      if k not in output_features}
    print(f"  input:  {list(input_features.keys())}")
    print(f"  output: {list(output_features.keys())}")

    state_dim = next((ft.shape[0] for k, ft in input_features.items()
                      if ft.type is FeatureType.STATE), 0)
    action_dim = next((ft.shape[0] for ft in output_features.values()), 0)
    n_cameras = sum(1 for ft in input_features.values() if ft.type is FeatureType.VISUAL)
    print(f"  state_dim={state_dim}, action_dim={action_dim}, cameras={n_cameras}")
    assert action_dim == 14, f"expected 14-D action, got {action_dim}! check the dataset"
    assert state_dim == 14, f"expected 14-D state, got {state_dim}! check the dataset"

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
        empty_cameras=0,
    )

    try:
        policy = SmolVLAPolicy.from_pretrained(args.pretrained, config=cfg, strict=False)
    except Exception as e:
        print(f"[train] from_pretrained failed ({e}); fallback: loading safetensors")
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

    dataset = LeRobotDataset(args.dataset_id, delta_timestamps=delta_timestamps, **kw)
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
    mem_peak = 0.0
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

            # ---- GPU memory monitoring (ROCm/CUDA compatible) ----
            gpu_mem = {}
            if torch.cuda.is_available():
                mem_alloc = torch.cuda.memory_allocated() / 1e9
                mem_reserved = torch.cuda.memory_reserved() / 1e9
                mem_max = torch.cuda.max_memory_allocated() / 1e9
                mem_peak = max(mem_peak, mem_alloc)
                gpu_mem = {
                    "gpu_alloc_gb": round(mem_alloc, 2),
                    "gpu_reserved_gb": round(mem_reserved, 2),
                    "gpu_max_gb": round(mem_max, 2),
                }

            rec = {
                "step": step, "epoch": epoch,
                "loss": float(loss.item()),
                "grad_norm": float(gnorm.item()) if hasattr(gnorm, "item") else float(gnorm),
                "lr": float(opt.param_groups[0]["lr"]),
                "step_time_s": float(dt),
                **gpu_mem,
            }
            metrics.append(rec)

            if step % args.log_every == 0 or step == args.n_steps - 1:
                elapsed = time.time() - t0
                pct = 100.0 * (step + 1) / args.n_steps
                sps = (step + 1) / elapsed          # steps per second
                eta = (args.n_steps - step - 1) / sps if sps > 0 else 0.0
                mem_str = " | ".join(f"{k}={v}" for k, v in gpu_mem.items())
                print(f"  step {step:5d}/{args.n_steps} ({pct:5.1f}%) | "
                      f"loss {rec['loss']:.4f} | gnorm {rec['grad_norm']:.4f} | "
                      f"{sps:.2f} step/s | ETA {eta/60:.0f}min | {elapsed:.0f}s"
                      + (f" | {mem_str}" if mem_str else ""), flush=True)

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
        "action_dim": action_dim, "state_dim": state_dim, "cameras": n_cameras,
        "total_time_s": float(elapsed),
        "final_loss": metrics[-1]["loss"] if metrics else None,
        "gpu_peak_alloc_gb": round(mem_peak, 2),
        "trainable_params": trainable,
        "total_params": total,
        "device": str(device),
    }
    (save_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    (save_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"  metrics: {save_dir}")


if __name__ == "__main__":
    main()
