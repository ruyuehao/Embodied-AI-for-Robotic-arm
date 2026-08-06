#!/usr/bin/env python3
"""
FluxBisimData preparation script — convert the 5 task datasets from LeRobot v2.1 to v3.0 and merge into a single dataset.

Usage:
  python scripts/prepare_fluxbisim_data.py                 # convert + merge + verify
  python scripts/prepare_fluxbisim_data.py --skip-convert  # merge only (already converted)
  python scripts/prepare_fluxbisim_data.py --skip-aggregate --verify  # verify only

Pipeline:
  1. Run v2.1 → v3.0 conversion for each of mine/datasets/<task> (in place; the old version is kept in <task>_old)
  2. Use aggregate_datasets to merge the 5 tasks → HF_LEROBOT_HOME/local/fluxbisim (or --aggr-root)
  3. Verify: load the merged dataset metadata and confirm task count / total frames / action dimension

Notes:
  - The conversion script creates a <task>_old directory (raw v2.1 backup); it can be deleted after confirmation
  - Videos are concatenated with stream-copy, no re-encoding (fast)
  - The merged output defaults to ~/.cache/huggingface/lerobot/local/fluxbisim;
    the training script train_smolvla_bimanual.py can read it with --dataset-id local/fluxbisim
"""

from __future__ import annotations
import argparse, logging, shutil
from pathlib import Path

DATASETS_ROOT = Path(__file__).resolve().parent.parent / "datasets"
TASKS = ["close_box", "pick_place_banana", "handover_book", "pull_push_drawer", "screw_pitcher_lid"]


def verify_dataset(repo_id: str, root: Path | None) -> None:
    """Load and print dataset metadata (self-check after convert/merge)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    try:
        kw = {} if root is None else {"root": str(root)}
        meta = LeRobotDatasetMetadata(repo_id, **kw)
        state_shape = None
        action_shape = None
        n_cams = 0
        for key, ft in meta.features.items():
            if "state" == key or key == "observation.state":
                state_shape = ft["shape"]
            elif key == "action":
                action_shape = ft["shape"]
            elif ft.get("dtype") == "video":
                n_cams += 1
        print(f"  ✅ {repo_id}: episodes={meta.total_episodes}, frames={meta.total_frames}, "
              f"fps={meta.fps}, robot_type={meta.robot_type}, "
              f"state={state_shape}, action={action_shape}, cameras={n_cams}, "
              f"tasks={len(meta.tasks) if meta.tasks is not None else 0}")
    except Exception as e:
        print(f"  ❌ {repo_id}: verification failed — {e}")
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-root", type=Path, default=DATASETS_ROOT)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--aggr-repo-id", default="local/fluxbisim")
    ap.add_argument("--aggr-root", type=Path, default=None,
                    help="merged output root directory (default HF_LEROBOT_HOME/local/fluxbisim)")
    ap.add_argument("--skip-convert", action="store_true")
    ap.add_argument("--skip-aggregate", action="store_true")
    ap.add_argument("--verify", action="store_true", help="verify the dataset after convert/merge")
    ap.add_argument("--delete-old", action="store_true", help="delete *_old backups after conversion")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from lerobot.datasets.v30.convert_dataset_v21_to_v30 import convert_dataset
    from lerobot.datasets.aggregate import aggregate_datasets

    v30_roots: list[Path] = []
    if not args.skip_convert:
        for task in args.tasks:
            task_dir = args.datasets_root / task
            if not task_dir.exists():
                print(f"⚠ skipping non-existent task directory: {task_dir}")
                continue
            print(f"\n=== converting {task} (v2.1 → v3.0) ===")
            convert_dataset(
                repo_id=task,
                root=str(args.datasets_root),
                push_to_hub=False,
                force_conversion=True,
            )
            old_dir = args.datasets_root / f"{task}_old"
            if args.delete_old and old_dir.exists():
                shutil.rmtree(old_dir)
                print(f"  deleted old backup: {old_dir}")
            v30_roots.append(args.datasets_root / task)
            if args.verify:
                verify_dataset(f"local/{task}", args.datasets_root / task)
    else:
        for task in args.tasks:
            d = args.datasets_root / task
            if d.exists():
                v30_roots.append(d)

    if args.skip_aggregate or not v30_roots:
        if args.verify and v30_roots:
            for d in v30_roots:
                verify_dataset(f"local/{d.name}", d)
        print("Skipping merge.")
        return

    print(f"\n=== merging {len(v30_roots)} tasks → {args.aggr_repo_id} ===")
    repo_ids = [f"local/{p.name}" for p in v30_roots]
    aggregate_datasets(
        repo_ids=repo_ids,
        aggr_repo_id=args.aggr_repo_id,
        roots=v30_roots,
        aggr_root=args.aggr_root,
    )
    print("Merge complete.")

    if args.verify:
        print(f"\n=== verifying merged result ===")
        verify_dataset(args.aggr_repo_id, args.aggr_root)


if __name__ == "__main__":
    main()
