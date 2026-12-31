# Results & Experiments

Organized by model family:

- [inkling/](inkling/README.md) — **Inkling 2 Mini** (26.4B looped MoE + Pascal CUDA / DSpark patch, calibration & child builder, 18-task benchmarks).
- [qwen3-moe/](qwen3-moe/README.md) — **Qwen3-30B-A3B** (MoE split-placement CUDA/Blood engine, VRAM-resident child, Q4 DFlash drafter, sibling-tree verifier).
  - `kernels/` — CUDA/C++ kernels, headers, and Blood dispatch
  - `scripts/` — Python runners and build scripts
  - `cases/` — Evaluation prompt suites
  - `tests/` — Unit tests
- [qwen3-dense/](qwen3-dense/docs/accelerated.md) — **Qwen3-8B** (Blood + CUDA accelerated engine, Flash/DFlash serving, calibration, projection screening).
  - `docs/` — Reports, charts, and quality audit
  - `kernels/` — CUDA/C++ kernels and benchmarks
  - `scripts/` — Python scripts, probes, and build scripts
  - `cases/` — Prompt suites
  - `tests/` — Unit tests
