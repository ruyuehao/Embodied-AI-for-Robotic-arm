# DualBrain Robotics — Reproducibility README (Bimanual VLA on AMD Radeon, ROCm)

This document allows evaluators to reproduce the submitted results step by step.
All steps run on an **AMD Radeon GPU** (ROCm backend).

---

## 1. Environment Setup

### 1.1 Hardware / OS
- AMD Radeon GPU (submitted on 51.5 GB VRAM), Linux
- ROCm 7.2.1 driver stack

### 1.2 Python Environment
```bash
python3 -m venv rdna
source rdna/bin/activate
pip install --upgrade pip
```

### 1.3 Core Dependencies
```bash
# PyTorch (ROCm wheels — AMD official index)
pip install torch==2.9.1+rocm7.2.1 --index-url https://download.pytorch.org/whl/rocm7.2.1

# Simulation + robotics
pip install "genesis-world[usd]" lerobot==0.4.4

# Data / video / models
pip install pyarrow pandas av torchcodec huggingface_hub transformers pillow
```

> ROCm note: `bitsandbytes` is **not** required — the LLM uses bfloat16 on ROCm.

### 1.4 Verify GPU
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# expect: 2.9.1+rocm7.2.1 True AMD Radeon Graphics
```

---

## 2. Datasets

### 2.1 Download data
```bash
# FluxBisimData (LeRobot v2.1) → per-task 100 episodes
# Already mirrored under mine/datasets/<task> (5 tasks × 100 eps, v3.0 converted)
```

### 2.2 Convert + merge (if starting from raw v2.1)
```bash
python scripts/prepare_fluxbisim_data.py          # v2.1 → v3.0 + merge to local/fluxbisim
# optional: python scripts/crop_fluxbisim_to_100.py  # 5×400 → 5×100 (with alignment checks)
```

### 2.3 Official USD assets
```bash
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download('limxdynamics/FluxBisimAssets', repo_type='dataset',
    allow_patterns=['handover_book/**','close_box/**',
        'pick_place_fruit/apple/**','pick_place_fruit/banana/**','pick_place_fruit/plate/**',
        'pull_push_drawer/**','screw_pitcher_lid/**'],
    local_dir='assets/fluxbisim')
EOF
```

---

## 3. Fine-tune SmolVLA (AMD GPU, ~1 h)

```bash
# From a pretrained SmolVLA weight directory (e.g. a 6-DoF base / lerobot/smolvla_base)
python scripts/train_smolvla_bimanual.py \
  --n-steps 8000 --batch-size 16 --num-workers 8 \
  --log-every 200 --save-every 1000 \
  --run-name smolvla_bimanual_v2 --output-dir checkpoints
```

Output: `checkpoints/smolvla_bimanual_v2/final/` (14-DoF, 3-camera config).
Training prints loss/gnorm/GPU memory every `--log-every` steps.

---

## 4. Run the Dual-Brain Demo

```bash
python scripts/demo_dual_brain.py \
  --user-command "pass the red book on the desk to the right arm, then put it on the bookshelf" \
  --n-steps 200
```

Pipeline executed:
1. Visual snapshot: 3 cameras (head + left/right wrist) with view labels.
2. Qwen3-VL-4B reads images + complex command → decomposes into one atomic instruction
   (`pick up the red book with the left arm and pass it to the right arm, then put it on the bookshelf`).
3. SmolVLA (14-DoF) drives both arms in closed loop; SafetyFilter checks every action;
   action limiting (0.12 rad/step) prevents velocity violations.
4. Task phase tracking (idle → grasping → handover → placing → done).

Outputs (in `demo_output/`):
- `dual_brain_demo.gif` — head-camera video of execution
- `demo_summary.json` — metrics incl. **rocm-smi GPU samples** (VRAM / util / power)
- `demo_actions.npz` — predicted action trajectory

---

## 5. Reproduce Evaluation Numbers

### 5.1 Open-loop val MAE (dataset images)
```bash
python scripts/eval_bimanual_smolvla.py --policy-path checkpoints/smolvla_bimanual_v2/final --n-steps 200
```
Expected: MAE ≈ 0.47 rad (27°) on the validation split (vs v1 29.3°).

### 5.2 Closed-loop scene MAE (Genesis USD scene)
Run the MAE comparison harness with `use_usd=True` (see `scripts/mae_single.py`):
USD scene ≈ 9.1°, geometry scene ≈ 9.3°.

---

## 6. Dependency Specification (summary)

| Package | Version |
|---|---|
| python | 3.12.3 |
| torch | 2.9.1+rocm7.2.1 |
| genesis-world | 1.2.3 (+[usd]) |
| lerobot | 0.4.4 |
| transformers | 4.57.6 |
| pyarrow / pandas / av / torchcodec | latest stable |
| huggingface_hub | latest |

---

## 7. Notes

- GPU card state during inference is captured live via `rocm-smi` inside the demo
  (see `demo_summary.json → gpu_samples`), demonstrating ROCm execution.
- If the exact 51.5 GB card is unavailable, reduce `--batch-size` for training; inference
  VRAM need is ~10-19 GB.
