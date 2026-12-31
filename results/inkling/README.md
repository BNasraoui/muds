# Inkling 2 Mini (26.4B Looped MoE) on GTX 1070 8 GiB

Scripts, calibration harness, and Pascal CUDA patches for running Thinking Machines Lab's **Inkling 2 Mini** (24 physical layers looping `L06–17` 3× → 48 effective layers, 8/128 SiTU experts) + its 3-layer **DSpark** drafter on a single 8 GiB GTX 1070 (`sm_61`) and i7-7700K.

## Measured Results (18 tasks: `dev`, held-out `joined`, held-out `x16`, greedy `effort=0`)

| Configuration | Size | Free VRAM | Decode tok/s (`dev` / `joined` / `x16`) | Visible tok/s (`dev` / `joined` / `x16`) | Auto Checks |
| --- | ---: | ---: | --- | --- | ---: |
| 15.4 GiB Teacher + DSpark Q8_0 (9 core GPU, 15 CPU) | 15.4 GiB | ~500 MiB | 9.77 / 9.25 / 10.40 | 4.09 / 7.39 / 8.31 | **10/10** |
| `core576_edge384` (AR baseline) | 7.26 GiB | ~480 MiB | 30.53 / 30.13 / 30.20 | 22.38 / 25.80 / 26.46 | 7/10 |
| `core576_edge384_q5attn` + DSpark Q8_0 (`n_max=2`) | 7.03 GiB | 335 MiB | **43.04 / 39.04 / 42.74** | **28.44 / 31.62 / 35.87** | 7/10 |
| `q3k_imat_v1` + DSpark Q8_0 (`n_max=2`) | 7.18 GiB | ~200 MiB | 38.64 / 34.07 / 36.46 | 25.29 / 27.45 / 28.55 | **8/10** (`inkling-cal`) |

## Key Findings

1. **Pascal (`sm_61`) CUDA + DSpark speedups (`pascal_dspark.patch`)**:
   - Replaced the slow software `ldexpf()` fallback in `ggml_cuda_ue4m3_to_fp32` with an exact 4-instruction bitwise FP32 conversion.
   - Rewrote `loop_ctrl_down_f32` and `loop_ctrl_up_f32` in `inkling2.cu` (`W=8` loop control: `8.27 → 5.24 ms`).
   - Kept `NVFP4` MoE on `mul_mat_vec_q_moe` up to `W=8` and enabled Pascal `MMQ` for dense `Q4_K`/`Q6_K`.
   - Skipped unused anchor-slot (`slot 0`) LM-head logits in `dspark.cpp` and enabled GPU device-buffer target features (`-b 512`), with fixed `n_max=2` (`W=3`) avoiding 10,664-node CPU graph rebuilds.
2. **Dense attention & output precision**:
   - Quantizing dense attention to `Q5_0` and `output.weight` to `Q6_K` freed **337 MiB** VRAM with **zero** quality loss (verified by splicing full `Q8_0` attention/output back from the teacher), making room for native **DSpark Q8_0** (481 MiB).
3. **Looped-transformer anatomy (splice ablations)**:
   - Restoring unpruned entry (`L00–05`) fixed `arithmetic` (`395`); restoring unpruned exit (`L18–23`) fixed `bakery` (`71`) and `pages` (`535`), while the pruned 3× looped core (`L06–17`) already passed all checks.
   - Static 50% compression (pruning or 3-bit requantization of the 4.5-bit teacher) currently caps at **8/10**; the 100% lossless teacher hits **10/10** immediately but is bottlenecked by CPU offload (`9–10 tok/s`).

## Files

- `pascal_dspark.patch` — Clean diff against `out/llama-inkling` containing all verified Pascal CUDA and DSpark speedups.
- `inkling_cal.cpp` — Calibration (`calibrate`, `dump`, `imatrix`) and greedy evaluation harness (`eval`).
- `inkling_child.py` — Builds calibrated VRAM-resident child GGUFs (3-pass balanced selection, per-layer widths, imatrix quantization, ridge-regularized least-squares `W_down` folding).
- `bench_dspark.py` — End-to-end 18-task server benchmark with isolated 256 MiB / 2s code execution checks.
- `inkling_prof.cu` — Standalone microbenchmark for Pascal `NVFP4` and loop-control kernels.
