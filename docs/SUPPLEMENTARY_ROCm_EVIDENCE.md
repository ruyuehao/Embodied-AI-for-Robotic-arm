# Supplementary Material — ROCm Execution Evidence & Performance

## 1. ROCm Card State During Closed-Loop Inference

Live-sampled via `rocm-smi` every 40 steps during the dual-brain demo
(200-step closed loop, handover_book, on AMD Radeon 51.5 GB):

| step | VRAM used (GB) | GPU utilization (%) | Package power (W) |
|---|---|---|---|
| 0    | 18.9 | 2  | 47 |
| 40   | 17.9 | 47 | 59 |
| 80   | 17.9 | 53 | 58 |
| 120  | 17.9 | 54 | 63 |
| 160  | 17.9 | 52 | 66 |

GPU utilization rises from 2 % (idle/load) to ~50 % during active inference,
confirming the closed-loop is executing on the AMD GPU (ROCm).

## 2. Stage-wise GPU Memory (torch, on AMD GPU)

| Stage | VRAM (GB) |
|---|---|
| Qwen3-VL-4B decision (bfloat16) | ~8.9 |
| + SmolVLA 14-DoF (inference) | ~10.2 (total) |
| Genesis scene + render | within 51.5 GB budget |

## 3. Timing

| Metric | Value |
|---|---|
| Visual snapshot (3 cams) | 0.01 s |
| LLM decision (image + complex command) | 2.71 s |
| Closed-loop step | 0.056 s (~18 Hz effective) |
| Total demo (model load + 200 steps) | 167.8 s |

## 4. Model Accuracy

| Model | Training | Open-loop val MAE | Closed-loop scene MAE |
|---|---|---|---|
| v1 | 3000 steps / batch 8 | 0.511 rad (29.3°) | — |
| v2 | 8000 steps / batch 16 | 0.473 rad (27.1°) | USD 9.1° / geom 9.3° |

## 5. Safety Layer Behavior

- 6 checks: joint velocity, joint limits, workspace, near-singularity (3 % margin),
  dual-arm interference (< 0.10 m), cross-side zone.
- Action limiting: 0.12 rad/step → max 1.2 rad/s @ 10 Hz control, preventing velocity violations.
- During demo: 23 safety blocks (near-singularity / velocity protection when the model pushes
  toward joint limits) — the safety layer operates as designed.

## 6. ROCm Compatibility Notes (upstream-relevant)

- `bitsandbytes` NF4 unavailable on ROCm → Qwen3-VL-4B loaded with bfloat16.
- `torch.cuda.get_device_properties().total_memory` (ROCm) vs `total_mem` (CUDA) handled.
- `torch.cuda.memory_allocated / reserved / max_memory_allocated` used for GPU mem monitor.
- Genesis runs on `gs.gpu` (AMD GPU backend).

## 7. Training Log (live AMD GPU memory, 8000 steps)

Full SmolVLA bimanual fine-tuning log on AMD Radeon (ROCm), including live
`gpu_alloc_gb / gpu_reserved_gb / gpu_max_gb` sampled every 200 steps via torch on ROCm:

**See `TRAINING_LOG_ROCM.md`** (8000 steps, batch 16, loss 1.39 → 0.009-0.014, ~0.47 s/step).

Key GPU evidence from training:
- `gpu_alloc_gb` stable at 1.97 GB (activations + weights, BF16 AMP)
- `gpu_reserved_gb` 5.74 → 6.16 GB
- `gpu_max_gb` 5.51 → 6.01 GB
- 8000 steps completed in ~4260 s (71 min) on AMD Radeon

This is direct evidence that **training executes on the AMD Radeon GPU via ROCm**.
