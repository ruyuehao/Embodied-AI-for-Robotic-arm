# SmolVLA Bimanual Fine-tuning Log — AMD Radeon (ROCm) Training Evidence

**Runtime:** torch 2.9.1+rocm7.2.1, batch 16, 8000 steps, GPU: AMD Radeon Graphics (51.5 GB)
**Live GPU memory sampled every 200 steps via torch on ROCm** (gpu_alloc / reserved / max).

## Key Phase Samples

| step | loss | grad_norm | step_time | elapsed | gpu_alloc | gpu_reserved | gpu_max |
|---|---|---|---|---|---|---|---|
| 0 | 1.3868 | 4.62 | 3.65s | 7s | 1.97 GB | 5.74 GB | 5.51 GB |
| 1000 | 0.0357 | 0.52 | 0.47s | 542s | 1.97 GB | 6.16 GB | 6.01 GB |
| 2000 | 0.0291 | 0.66 | 0.47s | 1075s | 1.97 GB | 6.16 GB | 6.01 GB |
| 3000 | 0.0230 | 0.45 | 0.47s | 1608s | 1.97 GB | 6.16 GB | 6.01 GB |
| 4000 | 0.0204 | 0.46 | 0.47s | 2141s | 1.97 GB | 6.16 GB | 6.01 GB |
| 5000 | 0.0169 | 0.50 | 0.47s | 2674s | 1.97 GB | 6.16 GB | 6.01 GB |
| 6000 | 0.0166 | 0.39 | 0.47s | 3204s | 1.97 GB | 6.16 GB | 6.01 GB |
| 7000 | 0.0093 | 0.38 | 0.47s | 3733s | 1.97 GB | 6.16 GB | 6.01 GB |
| 7999 | 0.0141 | 0.42 | 0.47s | 4260s | 1.97 GB | 6.16 GB | 6.01 GB |

## Summary Statistics

- **Loss convergence:** 1.3868 → 0.0093 (min), final 0.0141; mean (after step 0) 0.024
- **Grad norm:** 4.62 → 0.42 (stable training)
- **Throughput:** ~0.47 s/step (8000 steps in 71 min)
- **AMD GPU memory (ROCm):**
  - `gpu_alloc_gb`: stable 1.97 GB (BF16 AMP weights + activations)
  - `gpu_reserved_gb`: 5.74 → 6.16 GB
  - `gpu_max_gb`: 5.51 → 6.01 GB
- **Checkpoints:** every 1000 steps → `checkpoints/smolvla_bimanual_v2/checkpoint_XXXXXX`

## Evidence

This log is direct proof that **SmolVLA fine-tuning runs on the AMD Radeon GPU via ROCm**
(live `torch.cuda.memory_allocated/reserved` sampled on the AMD device every 200 steps).
