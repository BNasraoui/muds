# MUDS — Single-GPU Pascal Inference in Blood and CUDA

MUDS runs dense and mixture-of-experts language models on a single **8 GiB GTX 1070 (`sm_61`)** and 4-core i7-7700K.

## Measured Results (GTX 1070 8 GiB)

| Model | Configuration | Decode tok/s | Visible tok/s | Quality / Parity | Details |
| --- | --- | ---: | ---: | --- | --- |
| **Qwen3-8B (`Q5_0`)** | Multi-path verification (HumanEval 164) | — | **103.04** (110.12 prefix) | 100% bit-exact (12,048/12,048 IDs, 131/164 pass) | [qwen3-dense](results/qwen3-dense/docs/accelerated.md) |
| **Qwen3-30B-A3B (MoE)** | Joined split-placement (lossless) | — | **39.53** | 100% bit-exact greedy parity | [qwen3-moe](results/qwen3-moe/README.md) |
| **Inkling 2 Mini (26.4B Looped MoE)** | 7.03 GiB VRAM-resident + 8-bit DSpark | **42.74–43.04** | **28.44–35.87** | 7/10 auto checks (335 MiB free VRAM) | [inkling](results/inkling/README.md) |
| **Inkling 2 Mini (26.4B Looped MoE)** | 7.18 GiB imatrix `Q3_K` + 8-bit DSpark | **36.46–38.64** | **25.29–28.55** | 8/10 auto checks (`inkling-cal`) | [inkling](results/inkling/README.md) |
| **Inkling 2 Mini (26.4B Looped MoE)** | Full 15.4 GiB teacher + 8-bit DSpark (9 core GPU) | 9.25–10.40 | 4.09–8.31 | **10/10** teacher parity | [inkling](results/inkling/README.md) |

## Repository Layout

```text
.
├── ask / ask-moe / weights.sh        # Interactive CLI wrappers and weight downloader
├── gpu/                              # Pascal CUDA + Blood GPU runtime
├── gpu-probe/                        # Standalone NVRTC DP4A + CUDA Graph probe
├── docs/                             # Offline interactive docs (docs/index.html)
├── evidence/                         # Frozen benchmark logs, SHA256 sums, and traces
└── results/
    ├── inkling/                      # Inkling 2 Mini looped MoE + Pascal DSpark patch & benchmarks
    ├── qwen3-moe/                    # Qwen3-30B-A3B (kernels/, scripts/, cases/, tests/)
    └── qwen3-dense/                  # Qwen3-8B accelerated & serving (docs/, kernels/, scripts/, cases/, tests/)
```

## Quick Start

### Interactive GPU CLI (Qwen3 Dense & 30B MoE)

```sh
./ask "Explain what a GPU does in one sentence."
SIZE=4B ./ask --warm
SIZE=8B SPEC=auto ./ask "Write a three-minute song about laundry."
./ask-moe "Explain how mixture-of-experts routing works."
```

### Inkling 2 Mini + DSpark Benchmark

See [results/inkling/README.md](results/inkling/README.md) for applying `pascal_dspark.patch`, building calibrated 8 GiB children with `inkling_child.py`, and running the 18-task benchmark (`bench_dspark.py`).

### Unit Tests

```sh
python3 -m unittest discover -s results/qwen3-moe/tests -p 'test_*.py'
python3 -m unittest discover -s results/qwen3-dense/tests -p 'test_*.py'
```

## Documentation & Evidence

- [Results index](results/README.md)
- [Inkling 2 Mini looped MoE + Pascal DSpark](results/inkling/README.md)
- [Qwen3-30B-A3B MoE pilot](results/qwen3-moe/README.md) — hybrid llama.cpp with optional [Blood dispatch and CUDA expert prefetch](evidence/moe-dispatch-v1/)
- [Qwen3-8B accelerated engine & multi-path verification](results/qwen3-dense/docs/accelerated.md)
- [2K context, adaptive verification, and SGLang comparison](results/qwen3-dense/docs/serving.md)
- [Quality audit and handoff](results/qwen3-dense/docs/quality-audit/HANDOFF.md)
- [GPU setup and interactive usage](gpu/README.md)
- [Evidence and offline verification](evidence/README.md)
- [Interactive offline docs](docs/index.html) ([text index](docs/README.md))

## Blood CPU Prototype (`Qwen3-0.6B`)

The root C++/Blood prototype (`forward.blood`, `main.cpp`, `projection.hpp`) runs the 28-layer Qwen3-0.6B Q8_0 model on CPU using AVX2/FMA + OpenMP via Blood's C ABI without calling `llama_decode`.

```sh
./build.sh
./weights.sh
model=out/Qwen3-0.6B-Q8_0.gguf
./out/qwen "$model" generate 'The capital of France is' 12
python3 check.py "$model"
taskset -c 0-3 python3 bench.py "$model" 4
```
