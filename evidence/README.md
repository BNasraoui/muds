# Replaying the Micro measurements

These are snapshots, separate from the working files in `out/`. Run from
the repository root with Python 3.12. No GPU or model download is needed
to compare the recorded outputs or recompute the speedup.

```sh
python3 results/check_requests.py evidence/siblings-v1 --flash --compact
python3 results/verify_speedup.py evidence/siblings-v1 evidence/baseline
python3 results/quality-audit/probe.py evidence/quality-audit/quality-audit-v1.json
python3 results/serving.py check evidence/serving-v1
python3 results/serving.py check evidence/proposer-v1/transfer --proposer --trial transfer
python3 results/calibrate.py check --folder evidence/calibration-v1  # needs NumPy
```

The first command regenerates the throughput chart. To re-execute the
official tests, append `out/HumanEval.jsonl.gz` to that command. The
[quality handoff](../results/quality-audit/HANDOFF.md) gives the pinned
download, sandbox requirements and procedures for generating new results.
Its ZIP instructions refer to the standalone handoff package.

## What is here

- `baseline/`: independent greedy reference, original fresh and prefix
  requests, reports, and independently computed prefix lengths.
- `wide-v1/`, `flash-v1/`, `tree-v1/`, `policy-v1/`, `simt-v1/`,
  `panel-v1/`, `panels-v2/`, `siblings-v1/`: successive full-suite runs.
  The last includes the original self-contained [proof ZIP](siblings-v1/proof.zip)
  and a manifest to check the installed binaries with
  `sha256sum -c evidence/siblings-v1/runtime.sha256`.
- `pilots/`: tuning samples, excluded from full-suite timings.
- `adaptive-pilot/` and `serving-v1/`: four-prompt tuning sweep and
  [independent 2K serving experiment](../results/serving.md).
- `adaptive-2k-v1/`: both full HumanEval runs on that experimental
  server. Its runtime manifest is in `serving-v1/runtime.sha256`.
- [General-purpose generation](general-v1/): 2K attention and multi-choice
  verification, including the draft selection pilot and paired fresh trials.
- [Proposal scheduling](proposer-v1/): draft-rank diagnostics, alternate
  checkpoints, shared target tiles and a new 16-prompt transfer test.
- [Q5 target calibration](calibration-v1/): three draft output-scale fits
  and the validation screen that kept the original draft.
- [30B MoE feasibility](moe-v1/): hybrid CPU and GPU placements in
  llama.cpp, separate from the native dense Micro measurements.
- [30B split execution](moe-split-v1/): concurrent AVX2 and Pascal
  CUDA expert projections with whole-request and bitwise checks.
- [30B adaptive dispatch](moe-dispatch-v1/): a Blood CPU scheduler,
  grouped decode launches and prompt-driven weight prefetch.
- [30B down projections](moe-down-v1/): CPU tiling, fixed GPU weights
  and prompt-selected residency for the last matrix of each expert.
- [30B CPU gate/up execution](moe-cpu-v1/): AVX2 unpack reuse and
  exact-zero measurements for quantized expert activations.
- [30B four-token reuse](moe-quad-v1/): same-expert AVX2 groups
  of four versus pairs, with identical decode policy.
- [30B neuron drafting](moe-neuron-v1/): prompt-calibrated channel
  masks with full-width verification and KV rollback.
- [30B execution autotuner](moe-tune-v1/): hardware profile, bounded
  CPU/GPU scheduling search, paired validation and deployment policy.
- [30B CUDA selection](moe-cuda-v1/): GPU tail profiling, synchronization
  and single-ID readback with a CPU greedy audit.
- [30B GPU gate/up](moe-gate-v1/): specialized Pascal fused expert
  projections with a same-input bitwise CUDA comparison.
- [30B GPU down](moe-tail-v1/): half-warp Q4_K execution on the last
  22 layers, with exact greedy and projection checks.
- [30B slot refresh](moe-reuse-v1/): a causal replacement policy that
  raised cache hits but missed the promotion threshold.
- [30B dense projections](moe-dense-v1/): one-warp GPU queries and
  keys, a rejected vocabulary variant, and the 60 tok/s budget.
- [30B CPU down sharing](moe-q4-v1/): AVX2 grouping of routed
  prompt activations and a matched transfer test.
- [30B scoring width](moe-width-v1/): prompt-only cost and greedy
  disagreements across seven verification widths.
- [30B routed reduction](moe-merge-v1/): combine all eight expert
  results on the host before returning one vector to CUDA.
- [30B pinned handoff](moe-bridge-v1/): enqueue router inputs and
  merged outputs directly on the producer and consumer streams.
- [30B graph replay](moe-graph-v1/): exact GPU segment outputs but
  no decode saving on Pascal.
- [30B expert placement](moe-residency-v1/): causal simulations
  checked against actual host work on 24 earlier requests.
- [30B elastic slots](moe-elastic-v1/): time the reduction in host
  work against the cost of moving weights during decode.
- [30B shared Q3 inputs](moe-cta-v1/): CUDA block-level input reuse;
  exact outputs, mixed results across transfer orders.
- [30B bulk uploads](moe-bulk-v1/): one packed transfer per step
  followed by CUDA scatter into the same elastic cache slots.
- [30B staged attention and vocabulary](moe-stage-v1/): 32.81 → 34.92
  visible tok/s on fresh requests, with identical greedy outputs.
- [30B offset-binary prompt groups](moe-offset-v1/): 31.84 → 32.76
  visible tok/s on a different six-prompt set.
- [30B 48-layer placements](moe-partition-v1/): verified fused router
  trace, held-out memory estimates and cold expert kernel screens.
- [30B managed expert pages](moe-map-v1/): both CPU-preference
  placements increased external time in both orders.
- [30B eight-row GPU expert sharing](moe-warp-v1/): 33.57 → 33.82
  visible tok/s, below the promotion threshold.
- [30B grouped attention screen](moe-attention-v1/): exact partials,
  slower than the stock Pascal tile.
- [30B explicit host pages](moe-pages-v1/): short answers matched,
  but the boundary audit failed. No promotion.
- [30B page routing repair](moe-pages-v2/): checked all 717 boundary
  launches. Fresh confirmation saved only 0.92% of external time.
- [30B three-position AVX2 tails](moe-trio-v1/): exact answers,
  no development or transfer win.
- [30B activation correction](moe-bias-v1/): 30.84 → 31.74 visible
  tok/s with identical greedy outputs on a separate six-prompt set.
- [30B page rebalance](moe-rebalance-v1/): more down hits, slower
  in both development orders.
- [Task mask overlap](moe-fisher-v1/): reconstruct the published
  Qwen3-4B matrix and compare with a separate 30B storage budget.
- [30B attention input reuse](moe-qkv-v1/): 96 fewer packs per decode
  step, reverse-order loss on transfer.
- [Hybrid cache planes](moe-planes-v1/): standalone CUDA timings and
  exact comparison with the hybrid Q3_K projection.
- [PCIe under load](moe-pcie-v1/): Gen3 ×4 → ×16 after reseating;
  uploads rose from 3.06 to 12.91 GB/s.
- [30B ×16 timeline](moe-x16-v1/): replay of the [×4 profile](moe-offset-timeline-v1/)
  with the same server and all six greedy answers intact.
- [30B ×16 elastic placement](moe-x16-elastic-v1/): 33.14 → 35.56
  visible tok/s on new prompts with exact greedy agreement.
- [Half-width 16B diagnostic](moe-child-v1/): 43.75 visible tok/s,
  rejected because five of six answers changed.
- [Full-model working set](moe-working-set-v1/): measured route reuse
  and simulated demand for expert weights across all 48 layers.
- [Transposed hybrid layout](moe-planes-dev-v1/): in-place installation
  passed exact checks but did not improve external time.
- [Multi-position KV audit](moe-width-kv-v1/): state diverges before
  the first expert at widths 8 and above. Includes perfect-draft costs.
- [Projection isolation](moe-width-slice-v1/): single-position attention
  and router products restore the tested rows through layer 26 at widths 8–64.
- [GPU expert and vocabulary isolation](moe-width-expert-v1/): widths
  4–64 matched all tested choices and saved rows, but took at least 18.28 ms/input.
- [Grouped projections](moe-width-samples-v1/): 1,297 instead of 19,648
  submissions at width 64; the fastest state match still took 18.08 ms/input.
- [Whole-expert screen](moe-whole-v1/): keep the activation and its
  quantization on the GPU, with four CPU workers processing misses.
- [Joined placement](moe-joined-v1/): 35.74 → 39.53 visible tok/s
  on six fresh ×16 requests with complete greedy agreement.
- [Asynchronous prompt uploads](moe-wave-dev-v1/): nine picks saved
  decode time but lost both orders after paying for the prompt.
- [Joined decode profile](moe-joined-profile-v1/): 7.15 ms in hybrid
  expert graphs and 9.46 ms in the GPU continuation on development.
- [Stock CUDA llama.cpp](stock-v1/): GTX 1070 fresh HumanEval comparison
  with early Micro and Micro with DFlash, including the Blood card.
- [SGLang on an L4](sglang-l4-v1/): separate BF16 greedy and DFlash runs,
  including the failed equivalence checks and official verdicts.
- `quality-audit/`: additional non-code comparisons and scorer controls.
- [Non-code pilot](noncode-pilot-v1/README.md): separate whole-request
  timings with and without multi-path verification.
- `measurements/`, `attention/`, `gpu-probe/`: projection experiments,
  model comparisons, kernel timings and the measured `stdlib.ids` list.

## Local files and clean builds

Git excludes `out/`, including weights, build tools, executables, cached
downloads and large numerical traces. The original prepared checkout also
keeps a local copy of the HumanEval archive there. See the
[GPU build instructions](../gpu/README.md) and the
[acceleration notes](../results/accelerated.md) for clean builds.

On the prepared machine, `~/micro` and `~/qwen-blood` point to the same
checkout. To use the preserved toolchain from its root in a new shell:

```sh
export CUDA_HOME="$PWD/out/local/gtx-toolkit"
export NVCC="$CUDA_HOME/bin/nvcc"
export PATH="$PWD/out/local/blood:$CUDA_HOME/bin:$PWD/out/local/qwen-tools/bin:$PATH"
export PYTHONPATH="$PWD/out/local/qwen-tools${PYTHONPATH:+:$PYTHONPATH}"
export LLAMA_CUDA_BUILD="$PWD/out/gtx-build"
export LD_LIBRARY_PATH="$PWD/out/cuda/nvidia/cuda_nvrtc/lib:$CUDA_HOME/lib:$CUDA_HOME/lib64:$CUDA_HOME/deps/nvidia/cublas/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The CUDA llama.cpp comparison uses the preserved `gtx-build/bin` libraries;
add that directory first in `LD_LIBRARY_PATH` only for the comparison.
The main build scripts default to `out/llama.cpp`, `out/build` and `out/cuda`.

To seed a **new** checkout for `results/accelerate.py`, after building
the engines and obtaining the model files, copy the original baseline
and greedy logs into `out/` once:

```sh
mkdir -p out
cp -n evidence/baseline/*-humaneval.json evidence/baseline/*.jsonl out/
cp -n evidence/measurements/stdlib.ids out/
```

Use a new tag for each run. The benchmark compares the original log
digests and rejects substituted baselines. Some archived headers refer
to the original `qwen-blood` directory; verification uses model filenames.
