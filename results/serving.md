# Adaptive verification and 2K serving

**Keep the fixed budget as the default.** With the same 2,048-position
engine, reducing verification work after a string of wrong guesses did
not reliably improve end-to-end time. The paired 95% task-bootstrap
interval for adaptive over fixed was 0.982–1.006× (point estimate 0.992×).

## GTX 1070 results

The [tuning sweep](../evidence/adaptive-pilot/) used only the last four
writing prompts of the previous quality audit. On the 1K server, draft
block size / verification budget of 16/16, 16/8, 8/8 and 16/4 yielded
58.67, 60.30, 59.20 and 58.72 visible tokens/s respectively. All matched
768 generated IDs. The sweep motivated a smaller budget, not a smaller
draft block. It is excluded from the evaluation below.

The [new workload](serving_cases.json) uses six prose requests in three
languages, two programming prompts and four ledger questions, capped at
128 generated tokens each. Two ledgers were shortened from 196 to 187
entries before timing: 2,003 prompt tokens would leave only 45 outputs.
Final prompt lengths were 37–1,913; the longest request reached 2,041
tokens. Outputs were checked against a separate `quality_long` greedy
run. These are equivalence checks, not grades for answer quality.

| 2K Micro, 12 requests | Visible tok/s | With startup | Guesses | Target passes after prefill |
| --- | ---: | ---: | ---: | ---: |
| Fixed, fresh | 43.88 | 40.63 | 5,046 | 465 |
| Adaptive, fresh | 43.51 | 40.34 | 4,191 | 479 |
| Adaptive, exact prefix | 57.66 | 52.29 | 4,191 | 479 |

Fresh runs were fixed → adaptive → adaptive → fixed. Rates divide total
visible tokens by total external wall time across repetitions; counts are
per run. Resampling pairs the two timings for each task before drawing
5,000 samples. Fresh runs varied from 42.77 to 45.06 tok/s, so small
differences should be treated cautiously. All five runs matched every
one of the 1,536 IDs, 12 texts and 12 stop decisions (all at cap).
Prefix mode was run once and reused 3,989 of 6,328 inputs in each
model, including 1,881 positions on the last edit. That gain depends
on adjacent requests sharing a long prefix.

The budget starts at 16 per request. A six-pass window with at most
10 accepted guesses narrows it to eight. One pass with five matches or
a window with 15 reopens it. Six misses allow one target-only step
before probing again. No target-only step was triggered on the new
12 prompts. The draft still processes its 16-position mask block; only
the draft head and verification plan shrink. The 8B target checks every
path with its full vocabulary. The shorter budget reduced scheduled
draft-head work from 0.886 to 0.660 trillion MACs, but the extra passes
cost another 14 sweeps through the target. The six prose prompts alone
went from 65.07 to 65.56 tok/s using summed request intervals.

### HumanEval, 2K adaptive server

The [full 164-task run](../evidence/adaptive-2k-v1/) used the established
384-token cap, one request at a time, with no warm-up. Each mode matched
all 12,048 generated IDs, 164 texts, 163 natural stops and one cap.
Running the official tests again gave the same 131 passes and 33 failures.
The independent prefix list matched both models at all 6,041 reused
positions. All rates credit only the 11,885 visible tokens.

| Mode | Wall s | Visible tok/s | With startup | vs original Micro (paired 95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Fresh | 113.491 | 104.72 | 102.24 | 2.075× (2.026–2.124) |
| Exact prefix | 107.367 | 110.70 | 107.94 | 2.035× (1.984–2.087) |

These are single runs against the original 50.48/54.41 tok/s baseline.
The task intervals do not capture clock drift or run-to-run variation.
Do not credit the improvement over the previous 103.04/110.12 tok/s
milestone to adaptation. Only 10 tasks narrowed the budget, for 30 of
1,511 passes, with no target-only steps. The other 154 tasks accounted
for 1.585 s of the 1.848 s fresh time saving despite unchanged proposal,
branch and pass counts. The earlier server also used a different KV pitch.

### Reproduction

Run from the Micro root. Offline replay only requires Python 3.12:

```sh
python3 results/serving.py check evidence/serving-v1
python3 results/check_requests.py evidence/adaptive-2k-v1 --flash --compact
python3 results/verify_speedup.py evidence/adaptive-2k-v1 evidence/baseline
```

For new GPU runs, start with the [prepared toolchain](../evidence/README.md)
and [siblings-v1 dependencies](accelerated.md). The long build uses
the stable runtime's 2K KV kernels. Auxiliary attention, branch copying,
draft context and feature kernels use the same pitch under `out/long/`.
Multi-sibling kernels still run only through position 512. Beyond that
the verifier can fork once. The branch/continuation differential checked
42,997,888 logits, including a fork filling all 2,048 physical slots.

```sh
sh results/build_accelerated.sh --long-kernels
sh results/build_accelerated.sh --long --quality
sh results/build_accelerated.sh --long --fork
sh results/build_accelerated.sh --long --flash
settings=$(python3 -c 'import json; print(json.load(open("evidence/quality-audit/quality-audit-v1.json"))["settings"])')
env $settings out/check_fork_long out/Qwen3-8B-Q5_0.gguf
python3 results/serving.py reference out/serving-new
python3 results/serving.py measure out/serving-new
env $settings ADAPT_VERIFY=1 python3 results/accelerate.py out/HumanEval.jsonl.gz adaptive-2k-new --flash --long --full
```

Use fresh output names. Leave `ADAPT_VERIFY` unset for fixed. To check
the original prepared binaries before rebuilding, use
`sha256sum -c evidence/serving-v1/runtime.sha256`.

## SGLang BF16 on one NVIDIA L4

This is a **within-SGLang** comparison of Qwen3-8B BF16 greedy versus
BF16 with Z-Lab DFlash on one modern GPU. It uses Micro's prompts and
caps, not Micro's Q5_0 arithmetic. Compare DFlash with its own greedy
reference. A cross-device rate ratio would conflate precision, GPU,
server and transport.

**The [Colab run](../evidence/sglang-l4-v1/) failed greedy equivalence.**
Of 164 HumanEval answers, 13 changed, with two passes lost and one
gained. Ten of the 12 diagnostic answers also changed. Stop reasons
matched on all 176 requests. The observed rates are not credited as
an output-preserving speedup.

| Workload | SGLang mode | Visible tokens | Wall s | Visible tok/s | Passed |
| --- | --- | ---: | ---: | ---: | ---: |
| HumanEval | Greedy | 11,819 | 729.221 | 16.21 | 127/164 |
| HumanEval | DFlash | 11,813 | 177.125 | 66.69 | 126/164 |
| Diagnostics | Greedy | 1,536 | 93.580 | 16.41 | |
| Diagnostics | DFlash | 1,536 | 47.994 | 32.00 | |

### Reproduction

Use a dedicated BF16-capable host with sufficient memory for both models.
The L4 run used Python 3.12 and `sglang==1.0.1` with the pinned snapshots
downloaded before starting the servers. See the [installed packages](../evidence/sglang-l4-v1/installed.txt).
Run the client in a separate shell on that host from the Micro checkout.
The client uses Python's standard library. For the official suite provide
the [pinned archive and test sandbox](quality-audit/HANDOFF.md).

```sh
# Server shell: start greedy. Stop it before starting DFlash.
common="--model-path Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --dtype bfloat16 --kv-cache-dtype bfloat16 --max-running-requests 1 --disable-radix-cache --host 127.0.0.1 --port 30000"
common="$common --context-length 4096 --cuda-graph-max-bs-decode 1 --attention-backend triton --sampling-backend pytorch --mem-fraction-static 0.90 --max-total-tokens 4608 --chunked-prefill-size 1024"
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
python -m sglang.launch_server $common
# After collecting both greedy logs, stop the server and use:
python -m sglang.launch_server $common --speculative-algorithm DFLASH \
  --speculative-draft-model-path z-lab/Qwen3-8B-DFlash-b16 \
  --speculative-draft-model-revision 9b41424b7109f9c5413454f481b09a82b85333f4 \
  --speculative-num-draft-tokens 16
```

```sh
# Client shell: run the first pair on greedy, the second on DFlash.
python3 results/sglang_bench.py greedy out/sg-diagnostic
python3 results/sglang_bench.py greedy out/sg-he --humaneval out/HumanEval.jsonl.gz
python3 results/sglang_bench.py dflash out/sg-diagnostic
python3 results/sglang_bench.py dflash out/sg-he --humaneval out/HumanEval.jsonl.gz
python3 results/sglang_bench.py check out/sg-diagnostic
python3 results/sglang_bench.py check out/sg-he --humaneval out/HumanEval.jsonl.gz
```

One non-streaming `/generate` request at a time, raw templated text,
temperature zero, no prefix hits. The external interval spans first
request construction to final parsed response, including all intervening
gaps. Server startup is excluded. The client preserves raw responses,
checks effective model settings, prompt lengths and verification counts,
and excludes terminal IDs from throughput. Missing IDs or inconsistent
stops fail the run. The comparison checks every ID, text, stop and
official verdict before crediting a speedup. A mismatch is a result,
not a reason to discard a task.

The client has been exercised against a local HTTP fixture, including
a deliberately changed ID. Independently, Hugging Face `tokenizers`
0.22.2 with the pinned target's `tokenizer.json` (SHA-256
`aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`)
reproduced the 176 Micro input lengths, decoded reference strings and
exact shared-prefix lengths across both suites.
