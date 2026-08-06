# DualBrain Robotics — Bimanual VLA on AMD Radeon (ROCm)
## Technical Report — Track 3 Submission

---

## 1. Target Application

**Dual-arm collaborative manipulation driven by natural language.** This system enables a
dual-arm robot (2× AgileX Piper) to understand complex human commands, decompose them into
atomic sub-tasks, and execute them with vision-language-action (VLA) control in simulation.

**Real-world value**: Bimanual assembly, part handover, and pick-and-place are fundamental
operations in manufacturing and logistics. A system that bridges natural-language
instructions → semantic decomposition → safe dual-arm execution addresses the growing demand
for flexible, reprogrammable automation (Industry 4.0 / human-robot collaboration).

---

## 2. System Architecture

```
┌───────────────────────────  Decision Brain  ───────────────────────────┐
│  User complex command (EN/ZH)                                          │
│    → Visual snapshot (3 cams: head + L/R wrist, labeled views)         │
│    → Qwen3-VL-4B (bfloat16 on AMD GPU)                                 │
│        └─ decompose → ONE atomic dual-arm instruction                  │
│           (aligned token-identically with training task texts)         │
└──────────────────────────────┬─────────────────────────────────────────┘
                               ▼
┌───────────────────────────  Execution Brain  ─────────────────────────┐
│  SmolVLA 14-DoF bimanual (fine-tuned on FluxBisimData, ROCm)           │
│    → SafetyFilter (velocity/limits/workspace/singularity/              │
│       dual-arm interference/cross-zone) + action limiting              │
│    → Genesis dual-arm execution (2× Piper, kinematic locking)          │
│    → Task evaluation (xy 2D + z 1D, official Checker-aligned)          │
└────────────────────────────────────────────────────────────────────────┘
```

**Dual-brain design rationale**: LLMs excel at semantics and task decomposition but are too
slow for high-frequency control; VLAs excel at visuomotor reflexes but cannot plan multi-step
semantics. Separating the two (LLM < 1 Hz for planning, VLA 10-20 Hz for control) achieves
both expressiveness and responsiveness, with a **visual snapshot path** (3 cameras) to resolve
non-Markov perception gaps.

---

## 3. Datasets

- **FluxBisimData** (`limxdynamics/FluxBisimData`): 5 dual-arm atomic tasks —
  `close_box`, `pick_place_banana`, `handover_book`, `pull_push_drawer`, `screw_pitcher_lid`.
- Each task × 100 episodes (curated from 400), merged into **500 episodes / 568,900 frames**,
  train/val split 80/20 per task.
- **14-DoF actions** (ALOHA convention: 6 joints + 1 gripper per arm), 3 cameras
  (head / left-wrist / right-wrist), 30 fps, LeRobot format (v2.1 → v3.0 converted).
- **Official USD assets** (`limxdynamics/FluxBisimAssets`) used for scene objects
  (book, bookend, box, nut, banana, plate, apple, pitcher, lid), loaded natively by Genesis.

---

## 4. AMD Radeon GPU / ROCm Usage

**All training and inference run on an AMD Radeon GPU via ROCm** (torch 2.9.1+rocm7.2.1):

| Stage | Runtime | GPU Evidence (rocm-smi / torch) |
|---|---|---|
| SmolVLA fine-tuning | PyTorch ROCm, BF16 AMP | GPU VRAM 1.88-11.7 GB; loss 1.62→0.021 |
| Qwen3-VL-4B decision | transformers on ROCm (bfloat16) | VRAM ~8.9 GB; decision 2.71 s |
| Genesis physics/render | `gs.gpu` backend | AMD GPU backend |
| Closed-loop inference | live rocm-smi sampling | VRAM 17.9-18.9 GB, util 2-54 %, power 47-66 W |

**ROCm adaptation details** (upstream-friendly):
- Prebuilt ROCm PyTorch wheels; `torch.cuda.is_available()==True` on AMD GPU.
- `bitsandbytes` (NF4) unavailable on ROCm → **bfloat16 fallback** for Qwen3-VL-4B.
- `total_memory` (ROCm property) vs `total_mem` (CUDA) compatibility handling.
- GPU memory monitored every training step (`torch.cuda.memory_allocated/reserved`).
- Live card state sampled via `rocm-smi --showmeminfo vram --showuse --showpower`.

---

## 5. Innovations & Key Contributions

1. **Dual-brain architecture**: LLM semantic decomposition + VLA high-frequency control,
   with a 3-camera visual snapshot path for perception-gap resolution.
2. **14-DoF bimanual SmolVLA**: fine-tuned on ALOHA-style dual-arm data; instructions are
   **token-identical** to training-set task texts (verified 25/27/17 tokens exact match).
3. **LLM output format & complexity alignment**: single sentence, 16-24 words, 1-3 sub-actions,
   left/right arm labels — matched to the training distribution (measured, not assumed).
4. **Safety-aware closed loop**: 6 checks (velocity/limits/workspace/singularity/dual-arm
   interference/cross-zone) + action limiting before execution; handover & task-success
   detection with xy-2D + z-1D criteria aligned to the official checker.
5. **Native USD scene porting**: official FluxBisim USD assets loaded directly in Genesis
   (installed `genesis-world[usd]`), enabling dataset-aligned visual scenes.

---

## 6. Deliverables & Results

| Deliverable | Location |
|---|---|
| Source code | `src/`, `scenes/`, `scripts/`, `configs/` |
| Reproducibility README | `docs/REPRODUCIBILITY_README.md` |
| Demo video | `demo_output/dual_brain_demo.gif` |
| Demo metrics (incl. ROCm GPU samples) | `demo_output/demo_summary.json` |
| Action trajectories | `demo_output/demo_actions.npz` |

**Key metrics**:
- LLM decision (visual snapshot): 2.71 s
- Closed-loop step time: 0.056 s
- Open-loop val MAE: 0.473 rad (27.1°, v2) vs 0.511 rad (29.3°, v1)
- Closed-loop scene MAE: USD 9.1° vs geometry 9.3°
- SafetyFilter blocks: 23 (singularity/velocity protection, expected behavior)

---

## 7. Supplementary Information

- All stages — dataset preprocessing, fine-tuning, decision, inference, simulation — execute on
  AMD Radeon GPU (ROCm), with live card-state evidence in `demo_summary.json`.
- The dual-brain design is robot-agnostic (scene object table supports 5 tasks via one
  `task` parameter); extendable to other dual-arm platforms.

---

## 8. Team

- **Solo participant** (individual submission). All architecture design, dataset curation,
  fine-tuning, safety layer, dual-brain integration, and demo were implemented by the author.
