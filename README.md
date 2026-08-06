# DualBrain Robotics — Bimanual Manipulation on AMD Radeon (ROCm)

**Track 3: Robot simulation on AMD Radeon GPU**

A dual-arm robotic manipulation system where a **Qwen3-VL-4B decision brain** reads a
3-camera visual snapshot and decomposes complex natural-language commands into atomic
dual-arm instructions (token-aligned with the FluxBisimData training set), and a
**fine-tuned SmolVLA (14-DoF bimanual) execution brain** performs safe closed-loop control
of 2× AgileX Piper arms in **Genesis** — all on an **AMD Radeon GPU via ROCm**.

---

## Submission Contents

```
public/
├── docs/
│   ├── TECHNICAL_REPORT.md            # (1) Technical report (EN)
│   ├── REPRODUCIBILITY_README.md      # (3) Step-by-step reproduction
│   └── SUPPLEMENTARY_ROCm_EVIDENCE.md # (5) ROCm GPU evidence & performance
├── demo_output/
│   ├── dual_brain_demo.gif            # (4) Demo video (head-cam execution)
│   ├── demo_summary.json              # metrics + rocm-smi GPU samples
│   └── demo_actions.npz               # action trajectory
├── src/                               # (2) source code (brain/core/envs/perception/policy)
├── scenes/                            # dual-arm scene + Piper model
├── scripts/                           # training / eval / demo scripts
└── configs/                           # YAML configs
```

## Quick Start

```bash
# 1. env (see docs/REPRODUCIBILITY_README.md for full setup)
source rdna/bin/activate            # torch 2.9.1+rocm7.2.1, genesis-world 1.2.3, lerobot 0.4.4

# 2. fine-tune SmolVLA on AMD GPU (~1 h)
python scripts/train_smolvla_bimanual.py --n-steps 8000 --batch-size 16 \
  --run-name smolvla_bimanual_v2 --output-dir checkpoints

# 3. run dual-brain demo
python scripts/demo_dual_brain.py \
  --user-command "pass the red book on the desk to the right arm, then put it on the bookshelf" --n-steps 200
```

## Highlights

- **Dual-brain**: LLM semantics (visual snapshot) + VLA 14-DoF control
- **Full ROCm**: training & inference on AMD Radeon, live rocm-smi evidence
- **Safety**: 6-check filter + action limiting + dual-arm interference detection
- **Dataset-aligned**: official FluxBisimData tasks + USD assets in Genesis

Solo submission. See `docs/TECHNICAL_REPORT.md` for architecture, ROCm usage, and results.
