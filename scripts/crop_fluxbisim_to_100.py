#!/usr/bin/env python3
"""
Crop the FluxBisimData raw v2.1 dataset in place: per task 400 episodes → first N episodes (default 100).

Purpose: /persistent has only 12G left, and the original 5×400 episodes take 69G.
         Cropping to 5×100 episodes ≈ 19G frees ~50G, enough to support the v2.1→v3.0
         conversion (transiently 2× a single task).

★ Alignment guarantee (prevent leaving inconsistent data):
  Pre-delete check: the episode_index sets of episodes.jsonl / episodes_stats.jsonl /
                    data parquet / videos (each camera mp4) must be exactly identical (all 0..399).
                    If any set differs → refuse to run, never delete blindly.
  Post-delete check: the index sets of all five file types must all == retained set {0..N-1},
                     and episodes.jsonl row/frame counts, stats row count, parquet count,
                     and per-camera mp4 count must all == N. Any mismatch → exit with error (not silent).
  Files are deleted task by task in "parquet → video" order; meta is rewritten after file deletion.

Deleted content (per task):
  - data/chunk-000/episode_100..399.parquet
  - videos/chunk-000/{head,left,right}_cam/episode_100..399.mp4

Config updated in sync (meta/):
  - episodes.jsonl         → keep only episode_index 0..99 (row order unchanged)
  - episodes_stats.jsonl   → keep only episode_index 0..99
  - info.json              → total_episodes=100, total_frames=sum(first 100), total_videos=300,
                             splits={"train":"0:80","val":"80:100"}
  - tasks.jsonl            → unchanged
"""

from __future__ import annotations
import argparse, json, sys
from pathlib import Path

DATASETS_ROOT = Path(__file__).resolve().parent.parent / "datasets"
TASKS = ["close_box", "pick_place_banana", "handover_book", "pull_push_drawer", "screw_pitcher_lid"]


def load_jsonlines(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def scan_parquet_indices(data_dir: Path) -> set[int]:
    if not data_dir.exists():
        return set()
    idxs = set()
    for pf in data_dir.glob("episode_*.parquet"):
        idxs.add(int(pf.stem.split("_")[-1]))
    return idxs


def scan_video_indices(videos_dir: Path) -> dict[str, set[int]]:
    """Return {camera name: {episode_index set}}; return an empty dict if the videos directory is missing."""
    if not videos_dir.exists():
        return {}
    out = {}
    for cam in sorted(p.name for p in videos_dir.iterdir() if p.is_dir()):
        idxs = set()
        for vf in (videos_dir / cam).glob("episode_*.mp4"):
            idxs.add(int(vf.stem.split("_")[-1]))
        out[cam] = idxs
    return out


def collect_index_sets(task_dir: Path, ep_path: Path, stats_path: Path) -> dict[str, set[int]]:
    """Collect episode_index sets from the five sources for alignment checking."""
    data_dir = task_dir / "data" / "chunk-000"
    videos_dir = task_dir / "videos" / "chunk-000"
    eps = load_jsonlines(ep_path)
    stats = load_jsonlines(stats_path)
    sets = {
        "episodes.jsonl": {int(ep["episode_index"]) for ep in eps},
        "episodes_stats.jsonl": {int(st["episode_index"]) for st in stats},
        "data_parquet": scan_parquet_indices(data_dir),
    }
    sets.update({f"video/{cam}": idxs for cam, idxs in scan_video_indices(videos_dir).items()})
    return sets


def crop_task(task: str, n: int, datasets_root: Path, dry_run: bool = False) -> dict:
    src = datasets_root / task
    meta_dir = src / "meta"
    info_path = meta_dir / "info.json"
    ep_path = meta_dir / "episodes.jsonl"
    stats_path = meta_dir / "episodes_stats.jsonl"

    if not src.exists():
        raise FileNotFoundError(f"task directory does not exist: {src}")
    if not info_path.exists():
        raise FileNotFoundError(f"missing {info_path}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    episodes = load_jsonlines(ep_path)
    stats = load_jsonlines(stats_path)

    total = len(episodes)
    if total <= n:
        print(f"  {task}: already ≤ {n} episodes ({total}), skipping")
        return {"task": task, "skipped": True}

    # ═══ Pre-delete check: the five index sets must be exactly identical ═══
    sets = collect_index_sets(src, ep_path, stats_path)
    ref = None
    problems = []
    for name, idxs in sets.items():
        if ref is None:
            ref = idxs
        elif idxs != ref:
            problems.append(f"{name} index set differs from reference ({len(idxs)} vs {len(ref)})")
    if ref is None or len(ref) != total:
        problems.append(f"no index set scanned (ref={ref is None}, total={total})")
    if len(episodes) != len(stats):
        problems.append(f"line count mismatch: episodes.jsonl({len(episodes)}) vs episodes_stats.jsonl({len(stats)})")
    if problems:
        print(f"\n  ❌ {task}: pre-check failed, refusing to delete — {'; '.join(problems)}")
        sys.exit(1)
    if ref != set(range(total)):
        print(f"\n  ❌ {task}: index set is not contiguous 0..{total-1} (actual first/last few: {sorted(ref)[:3]}...{sorted(ref)[-3:]}), refusing to delete")
        sys.exit(1)

    keep = episodes[:n]
    keep_stats = stats[:n]
    keep_indices = {int(ep["episode_index"]) for ep in keep}
    total_frames = sum(int(ep["length"]) for ep in keep)

    # ---- Files to delete (only those whose index is outside the kept set) ----
    to_delete: list[Path] = []
    data_dir = src / "data" / "chunk-000"
    videos_dir = src / "videos" / "chunk-000"
    if data_dir.exists():
        for pf in sorted(data_dir.glob("episode_*.parquet")):
            if int(pf.stem.split("_")[-1]) not in keep_indices:
                to_delete.append(pf)
    if videos_dir.exists():
        for cam in sorted(p.name for p in videos_dir.iterdir() if p.is_dir()):
            for vf in sorted((videos_dir / cam).glob("episode_*.mp4")):
                if int(vf.stem.split("_")[-1]) not in keep_indices:
                    to_delete.append(vf)

    n_parquet = sum(1 for p in to_delete if p.suffix == ".parquet")
    n_videos = len(to_delete) - n_parquet
    print(f"\n=== {task}: {total} episodes → {n} episodes (keep 0..{n-1}) ===")
    print(f"  pre-check passed: parquet/{', '.join(sorted(k for k in sets if k != 'episodes.jsonl' and k != 'episodes_stats.jsonl'))} indices consistent")
    print(f"  to delete: {len(to_delete)} files (parquet={n_parquet}, videos={n_videos})")
    print(f"  kept: {len(keep)} episodes / {total_frames} frames")
    print(f"  splits: {info.get('splits')} → {{\"train\": \"0:{int(n*0.8)}\", \"val\": \"{int(n*0.8)}:{n}\"}}")

    if dry_run:
        return {"task": task, "to_delete": len(to_delete), "keep": n, "frames": total_frames}

    # ---- Perform deletion ----
    for p in to_delete:
        p.unlink()

    # ---- Rewrite meta ----
    with open(ep_path, "w", encoding="utf-8") as f:
        for ep in keep:
            f.write(json.dumps(ep) + "\n")
    with open(stats_path, "w", encoding="utf-8") as f:
        for st in keep_stats:
            f.write(json.dumps(st) + "\n")

    n_cams = sum(1 for ft in info["features"].values() if ft.get("dtype") == "video")
    info["total_episodes"] = n
    info["total_frames"] = total_frames
    info["total_videos"] = n * n_cams
    info["splits"] = {"train": f"0:{int(n*0.8)}", "val": f"{int(n*0.8)}:{n}"}
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ═══ Post-delete check: all five index sets must equal the retained set ═══
    sets_after = collect_index_sets(src, ep_path, stats_path)
    expect = set(range(n))
    problems = []
    for name, idxs in sets_after.items():
        if idxs != expect:
            problems.append(f"{name} index set != 0..{n-1} (missing {sorted(expect - idxs)[:5]}, extra {sorted(idxs - expect)[:5]})")
    # Recheck row order and frame count
    eps_after = load_jsonlines(ep_path)
    stats_after = load_jsonlines(stats_path)
    if len(eps_after) != n:
        problems.append(f"episodes.jsonl row count {len(eps_after)} != {n}")
    if len(stats_after) != n:
        problems.append(f"episodes_stats.jsonl row count {len(stats_after)} != {n}")
    if any(int(ep["episode_index"]) != i for i, ep in enumerate(eps_after)):
        problems.append("episodes.jsonl row order is not strictly increasing 0..N-1")
    if any(int(st["episode_index"]) != i for i, st in enumerate(stats_after)):
        problems.append("episodes_stats.jsonl row order is not strictly increasing 0..N-1")
    frames_after = sum(int(ep["length"]) for ep in eps_after)
    if frames_after != total_frames:
        problems.append(f"total frames {frames_after} != {total_frames}")
    if problems:
        print(f"  ❌ {task}: post-delete check failed — {'; '.join(problems)}")
        sys.exit(1)
    n_parquet_after = len(scan_parquet_indices(data_dir))
    n_vid_after = {cam: len(v) for cam, v in scan_video_indices(videos_dir).items()}
    print(f"  ✅ checks passed: episodes={len(eps_after)}, stats={len(stats_after)}, "
          f"parquet={n_parquet_after}, videos={n_vid_after}, frames={frames_after}")

    return {"task": task, "to_delete": len(to_delete), "keep": n, "frames": total_frames}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets-root", type=Path, default=DATASETS_ROOT)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    print("=" * 60)
    print(f"Cropping raw v2.1 dataset → {args.n} episodes per task (with pre/post alignment checks)")
    print("=" * 60)
    summary = []
    for task in args.tasks:
        summary.append(crop_task(task, args.n, args.datasets_root, dry_run=args.dry_run))

    print("\n" + "=" * 60)
    if args.dry_run:
        print("DRY-RUN finished, no files deleted. Remove --dry-run to run for real once confirmed.")
    else:
        total_del = sum(s.get("to_delete", 0) for s in summary)
        print(f"Done: deleted {total_del} files, kept {args.n} episodes for each of the 5 tasks, all alignment checks passed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
