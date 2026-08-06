# DualBrain Robotics — Bimanual Manipulation with SmolVLA + Qwen3-VL on AMD Radeon (ROCm)

**Track 3: Robot simulation on AMD Radeon GPU**

A dual-arm robotic manipulation system where a **Qwen3-VL-4B decision brain** decomposes
complex natural-language commands into atomic instructions (aligned with the FluxBisimData
training set), and a **fine-tuned SmolVLA (14-DoF bimanual) execution brain** performs the
closed-loop control on a dual-AgileX-Piper arm in the **Genesis** simulator — all running on
an **AMD Radeon GPU via ROCm**.

---

## 1. System Overview

```
User complex command
  → Visual snapshot (3 cameras: head + left/right wrist, with view labels)
  → Qwen3-VL-4B (decision brain, bfloat16 on AMD GPU)
       └─ decompose into ONE atomic dual-arm instruction
            (English, left/right arm labeled, aligned with training-set task format)
  → SmolVLA (14-DoF bimanual VLA, fine-tuned on FluxBisimData)
       └─ closed-loop 14-DoF actions
  → SafetyFilter (velocity/limits/workspace/singularity/dual-arm interference/cross-zone)
       └─ action limiting (max joint step 0.12 rad → 1.2 rad/s @ 10 Hz)
  → Genesis dual-arm execution (2× AgileX Piper, kinematic locking)
  → Task evaluation (xy 2D + z 1D, per official FluxBisim Checker)
```

Key innovation: **dual-brain architecture** — the LLM handles semantics and task
decomposition (with a visual snapshot when needed), while the VLA handles high-frequency
visuomotor control. The LLM output format & complexity are strictly aligned with the
training set's task texts (single sentence, 16-24 words, 1-3 sub-actions, left/right labels),
verified token-identical to the training data.

## 2. AMD Radeon GPU / ROCm Adaptation

All **training and inference run on AMD Radeon GPU via ROCm**:

| Stage | Runtime | GPU Evidence |
|---|---|---|
| SmolVLA fine-tuning | `torch 2.9.1+rocm7.2.1`, PyTorch ROCm wheels | loss 1.62→0.021, GPU VRAM 1.88-11.7 GB |
| Qwen3-VL-4B inference | `transformers` on ROCm (bfloat16, no bitsandbytes needed) | VRAM ~8.9 GB |
| Genesis physics + render | `genesis-world` on `gs.gpu` backend (AMD GPU) | ROCm backend |
| Closed-loop inference | rocm-smi sampled during demo | VRAM 17.9-18.9 GB, GPU util 2-54%, power 47-66 W |

ROCm notes:
- Used prebuilt ROCm PyTorch wheels (`pip install torch --index-url ...rocm...`), `torch.cuda.is_available()==True` on AMD GPU
- `bitsandbytes` (NF4) is NOT available on ROCm → fell back to bfloat16 for Qwen3-VL-4B
- `torch.cuda.get_device_properties().total_memory` (ROCm) used instead of CUDA-only `total_mem`
- Live GPU status sampled via `rocm-smi --showmeminfo vram --showuse --showpower`

## 3. Environment

- Python 3.12.3 (venv `/persistent/rdna`)
- `torch 2.9.1+rocm7.2.1`
- `genesis-world 1.2.3` (+ `genesis-world[usd]` for USD assets)
- `lerobot 0.4.4`
- `transformers 4.57.6`, `pyarrow`, `av`, `torchcodec`
- GPU: AMD Radeon (51.5 GB VRAM), ROCm 7.2.1

## 4. Datasets

- **FluxBisimData** (`limxdynamics/FluxBisimData`, LeRobot v2.1 → converted to v3.0)
- 5 dual-arm atomic tasks × 100 episodes (close_box, pick_place_banana, handover_book,
  pull_push_drawer, screw_pitcher_lid) — 500 episodes / 568,900 frames, 14-DoF actions
  (ALOHA: 6 joints + 1 gripper per arm), 3 cameras (head/left/right), 30 fps
- Merged dataset: `local/fluxbisim`, train/val split 80/20 per task
- **Official USD assets** (`limxdynamics/FluxBisimAssets`) used for scene objects
  (book, bookend, box, nut, banana, plate, apple, pitcher, lid)

## 5. Reproduction Steps

```bash
cd /persistent/mine

# 1. (optional) dataset prep — already done; scripts for reference:
#    python scripts/prepare_fluxbisim_data.py   # v2.1 → v3.0 + merge
#    python scripts/crop_fluxbisim_to_100.py    # 5×400 → 5×100

# 2. Fine-tune SmolVLA on AMD GPU (~1 h, 8000 steps, batch 16, num_workers 8)
/persistent/rdna/bin/python scripts/train_smolvla_bimanual.py \
  --n-steps 8000 --batch-size 16 --num-workers 8 \
  --log-every 200 --save-every 1000 \
  --run-name smolvla_bimanual_v2 --output-dir checkpoints
# → checkpoints/smolvla_bimanual_v2/final/  (14-DoF, 3-camera)

# 3. Run dual-brain demo (complex command → visual snapshot → LLM decompose → SmolVLA)
/persistent/rdna/bin/python scripts/demo_dual_brain.py \
  --user-command "pass the red book on the desk to the right arm, then put it on the bookshelf" \
  --n-steps 200
# → demo_output/dual_brain_demo.gif, demo_output/demo_summary.json (incl. rocm-smi GPU samples)
```

## 6. Demo Results (AMD Radeon GPU)

| Metric | Value |
|---|---|
| LLM (Qwen3-VL-4B) decision time | 2.71 s (visual snapshot) |
| SmolVLA action dim | 14 |
| Closed-loop steps | 200 (phase: idle→grasping) |
| Step time (closed loop) | 0.056 s |
| GPU VRAM (inference) | 17.9-18.9 GB (rocm-smi) |
| GPU utilization | 2-54 % |
| GPU power | 47-66 W |
| SafetyFilter blocks | 23 (singularity/velocity protection, expected) |

Validation MAE (open-loop, val split): 0.473 rad = 27.1° (v2, batch16×8000 steps vs 29.3° v1).
Closed-loop scene MAE: USD scene 9.1° vs geometry 9.3°.

## 7. Key Files

```
mine/
├── scenes/bimanual_scene.py          # dual-arm scene (5 tasks, official USD objects)
├── scenes/piper/piper_clean.xml      # AgileX Piper dual-arm model
├── src/brain/orchestrator.py         # Qwen3-VL-4B decision brain (+visual)
├── src/brain/prompts.py              # LLM prompt aligned with training task format
├── src/envs/bimanual_genesis_env.py  # 14-DoF env: action unpack, handover, task eval
├── src/core/safety_filter.py         # dual-arm safety (interference, limits, ...)
├── src/perception/snapshot.py        # 3-camera visual snapshot
├── scripts/train_smolvla_bimanual.py # ROCm fine-tuning (GPU mem monitor)
├── scripts/demo_dual_brain.py        # ★ dual-brain demo (submission entry)
└── demo_output/                      # video + summary + actions
```

## 8. Innovations & Value

- **Dual-brain architecture**: LLM semantic decomposition + VLA high-freq control, with
  visual snapshot for non-Markov perception — applicable to industrial dual-arm assembly,
  handover, and manipulation tasks.
- **14-DoF bimanual SmolVLA**: trained from scratch on FluxBisimData (ALOHA-style),
  verified token-compatible instructions with the training set.
- **Safety-aware closed loop**: action limiting + dual-arm interference check before execution.
- **Full ROCm pipeline**: training & inference on AMD Radeon GPU, with live rocm-smi evidence.
