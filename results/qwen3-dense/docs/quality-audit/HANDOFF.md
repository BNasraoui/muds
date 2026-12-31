# Micro on a GTX 1070: did faster inference change the answers?

**Finding: no detectable quality regression on the tested requests.** In both accelerated modes, Micro returned exactly the same answers as its ordinary greedy decoder on all 164 OpenAI HumanEval problems. This includes the same mistakes. The original and accelerated answers passed the same 131 tests and failed the same 33.

On a separate set of 28 non-code prompts, every accelerated run also matched the greedy reference exactly, including when we reversed request order with prefix reuse enabled.

**Assignment for the next agent:** try to falsify output equivalence on new inputs. Preserve the frozen `siblings-v1` records. Report the first differing token even if both answers pass the task. Separately measure how often the model is right.

## What was compared

The hardware was one NVIDIA GeForce GTX 1070 (8 GiB, Pascal `sm_61`). The target was Qwen3-8B Q5_0 with a full Q6_K output projection. One request ran at a time, with a 1,024-position benchmark context. The accelerated executable is `out/flash_server`; these results apply to that configuration, not the interactive `./ask` command.

Three runs serve different purposes:

| Role | Engine | What it establishes |
| --- | --- | --- |
| Quality reference | Ordinary Micro, `dense` in the saved HumanEval log | The target's own greedy output, generated separately without a draft |
| Speed baseline | Original Micro with adaptive Qwen3-0.6B Q8_0 drafting | How long the same requests took before this work |
| Candidate | `siblings-v1` with compact Z-Lab DFlash and multi-path verification | Output equivalence and end-to-end wall time |

The reference shares Micro's target implementation. It can reveal a regression introduced by acceleration, but a bug common to both paths could survive. A separate, earlier Q5_0 check matched CPU llama.cpp on 256 of 258 next-token choices. Do not claim universal equality with llama.cpp, an unquantized model, or a different sampler.

## How the acceleration works

Micro uses Blood to schedule GPU work and CUDA kernels for inference. Weights, intermediate states and the attention history stay in GPU memory. The runtime uses llama.cpp for the model format and tokenizer. Micro computes the model predictions.

1. The five-layer [DFlash draft](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) uses features from five verified 8B layers to propose up to 15 tokens in parallel. Its vocabulary shortlist includes prompt tokens, common Python standard-library tokens and recent target predictions. This can affect proposal quality. The 8B target still scores all 151,936 vocabulary entries.
2. The scheduler fits a main continuation and up to three alternative suffixes into 16 positions. Each suffix can attend only to its legal history. The target checks the guesses causally. At a disagreement the target's greedy token wins; unmatched guesses cannot appear in the answer. The runtime retains the winning history and discards the other branches.
3. Repacked Q5 weights and shared activation tiles let multiple positions use the same GPU work. Some unused final-layer queries are skipped. Exactness depends on preserving arithmetic order, positions, attention masks and the retained key/value history. A differential test caught a change in floating-point rounding during rotary position encoding. Explicitly fixing the multiply and fused-add order restored agreement; the final branch and continuation check matched 38,287,872 logits.

The target made **1,510 instead of 2,440** post-prompt verification passes, a 38.1% reduction. Of 1,049 forked passes, 316 selected an alternative, including 83 beyond the first alternative. Sharing work across tokens explains how useful output can exceed the 48.48 tok/s estimate for reading all compact weights once per token. That estimate is conditional; it is not a measurement of memory traffic.

## Measured results

| Whole-request HumanEval | Fresh | Exact prefix reuse |
| --- | ---: | ---: |
| Baseline → candidate, seconds | 235.450 → 115.339 | 218.448 → 107.929 |
| Baseline → candidate, visible tok/s | 50.48 → **103.04** | 54.41 → **110.12** |
| Speedup on the full suite | **2.041×** | **2.024×** |
| Paired 95% task-bootstrap interval | 1.993–2.091× | 1.973–2.076× |
| Candidate tok/s charging one startup | 100.64 | 107.39 |
| Prompt positions computed per model | 29,393 | 23,352 |
| Changed IDs / texts / stop flags / verdicts | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

The numerator was **11,885 visible answer tokens**. An external clock included tokenization, prompt work for both models, every draft and rejection, verification, synchronization, rendering, IPC and gaps between requests. Model startup is shown separately. No answer caching, forced target tokens or cross-request batching. Prefix mode reused 6,041 matching input positions per model. It still generated the answers.

All 164 requests were faster in both modes; 98 fresh and 97 prefix requests individually reached 2×. The intervals resample paired task times 5,000 times with seed 1070. They describe sensitivity to the task mix, not thermal variation across runs. Both contain 2×. The fixed suite exceeded 2×; a 2× lower bound on new traffic is unproven. A 17-task subset was used in tuning. HumanEval is therefore not an untouched performance holdout.

For context, a separate CUDA `llama-bench` workload measured 29.22 decode tok/s in llama.cpp and 38.05 in ordinary Micro. Dividing these into the headline whole-request rates would mix different workloads.

## Quality audit

**Equivalence.** Each task used the same chat template, implementation instruction and 384-ID cap. Compare the entire generated ID sequence including the stop token, the unmodified rendered text and the stop flag before extracting code. Each mode matched all **12,048 IDs**, all 164 texts and all 164 stop decisions: 163 natural stops and one capped response. An unchanged headline score alone could hide a lost pass offset by a newly solved task. Exact output comparison rules that out here.

**Correctness.** Using the extracted proof archive, we reran the official tests for both sets of responses in separate Bubblewrap sandboxes. Each scored **131/164 (79.88%)**. This is one greedy, chat-formatted completion per task, scored with the official tests. The scorer keeps supplied helpers and imports, extracts the first Python code block if present, and executes it with the task's checks. Scoring is outside inference timing.

**What went wrong on the other 33?** The recorded outcomes were 25 assertion failures, two type errors, two syntax errors and one each of `ModuleNotFoundError`, `error`, `IndexError` and `AttributeError`. These are exception labels, not 33 independently diagnosed causes. Examples shared by all engines:

- **HumanEval/15:** slicing `string.digits` cannot produce the requested sequence past 9.
- **HumanEval/18:** the answer calls `len()` on the iterator returned by `re.finditer`.
- **HumanEval/81:** the only capped answer ended inside a quoted string and failed to parse.
- **HumanEval/105:** the answer imports NumPy, which the standard-library-only sandbox does not provide. Keep the original verdict; changing the environment would be a separate experiment.

**Scorer controls.** All 164 canonical implementations passed. All 164 deliberately broken functions raised `RuntimeError` and failed. An additional 40 hand-written boundary cases on 20 selected passing tasks passed for both the canonical solutions and the saved fresh completions. The accelerated and reference texts were already identical. These selected checks are a diagnostic, not an extra 40 benchmark tasks or a comprehensive test of every solution.

### New non-code diagnostic

We froze 28 prompts covering arithmetic, logic, text transformations, multilingual questions, facts in a supplied record, long lookups and open-ended writing. Only prompts and generation controls went to the servers. `probe.py` compared fresh, prefix and reversed-order prefix runs against new ordinary greedy outputs, indexed by task rather than row position. The longest reused prefix was 556 tokens for both models.

**All three candidate runs matched all 1,002 generated IDs, 28 texts and 28 stop decisions each.** In each run 21 responses ended naturally and seven reached their caps. Reversing the order changes the previous request and helps expose accidental carryover.

All engines matched **14 of 24** short answer keys exactly after trimming outer whitespace. The ten misses illustrate why we separate regression checks from absolute quality:

| Observed issue | Cases | Example |
| --- | ---: | --- |
| Wrong value or transformation | 4 | `37 × 46` returned `1692` instead of `1702` |
| Extra punctuation or words | 3 | `NO.` instead of the requested `NO` |
| Reached the 48-ID limit mid-explanation | 3 | The discounted jacket calculation stopped before the total |

These categories are a manual reading of the logged misses. The four open-ended answers all reached the 192-ID limit. We checked their equivalence, not their literary or factual merit. These are small, purpose-built diagnostics. Do not interpret 14/24 as a general reasoning score or use these runs for timing.

## Recheck the evidence

Run these commands from the extracted `micro-quality-handoff.zip` directory. The first group needs Python 3.12 and no GPU or model downloads. `proof.zip` holds the actual measurements. `micro-source.zip` is the frozen source snapshot. The additional quality probes and their raw results are alongside these archives.

```sh
sha256sum -c SHA256SUMS
python3 -m zipfile -e proof.zip proof
python3 proof/check_requests.py proof --flash --compact
python3 proof/verify_speedup.py proof proof/before
python3 probe.py quality-audit-v1.json
```

To execute the official tests again, use x86-64 Linux with Bubblewrap, user namespaces and `/usr/bin/python3.12`. The scorer checks the archive hash before use. Run in a new directory for each audit; the controls script creates its output exclusively.

```sh
rev=b9453e8f1865df0a0057a1383767caa400acfbcf
curl -fL "https://raw.githubusercontent.com/openai/human-eval/$rev/data/HumanEval.jsonl.gz" -o HumanEval.jsonl.gz
python3 proof/check_requests.py proof --flash --compact HumanEval.jsonl.gz
PYTHONPATH=proof python3 edges.py HumanEval.jsonl.gz proof controls-rerun.json
cmp quality-controls-v1.json controls-rerun.json
```

Inspect `proof/Qwen3-8B-Q5_0-humaneval.jsonl` (`dense`), `proof/before/` (time baseline) and `proof/*-requests-{fresh,prefix}.jsonl` (candidate). Each JSONL starts with one metadata header. Pair by task ID. Check IDs, text, `eog`, cap, prompt length and the per-task verdicts in the JSON reports. Recompute throughput as `sum(len(ids) - int(eog)) * 1e9 / header.wall_ns`. The CPU checks verify the records and calculations. Only a new GPU run can independently reproduce elapsed time.

### Regenerate on a GPU

Extract `micro-source.zip`. In `qwen-blood`, follow `gpu/README.md` for the base runtime and `results/accelerated.md` for build dependencies, packed model hashes, kernel checks and the full `siblings-v1` settings. The archives omit model weights. On the original machine `~/qwen-blood` is the prepared project. The main files are `results/flash.hpp` (draft), `policy.hpp` (path selection), `wide.hpp` (verification), `attention.cu` (branch isolation), `fast_tiles.cu` (projections), `quality.cpp` (reference) and `request_bench.py` (external clock).

On a newly built copy, put the proof's `*-humaneval.json` and `*-humaneval.jsonl`, **baseline** logs from `proof/before/`, and `stdlib.ids` in `out/`. Use a fresh output tag. On a prepared machine leave the original logs in place. Set `AUDIT` to the absolute directory containing this handoff and the downloaded dataset. Run the following from `qwen-blood`, with no competing GPU workloads:

```sh
python3 "$AUDIT/probe.py" out/quality-rerun.json --run
export TAIL=1 SIMT=1 TUNED=1 COMPACT=1 TREE=16 TRIM=1 WIDTH=15 POLICY=0.8
export SHUFFLE=1 PANEL=1 PANELS=7 SHORT=4096 LEXICON=16384 REPRICE=1 CARRY=20
export PATHS=3 VOCAB=1 CONTEXT_PANEL=1 MAPPED_PANEL=1
python3 results/accelerate.py "$AUDIT/HumanEval.jsonl.gz" independent-01 --full --flash
python3 results/check_requests.py out/independent-01 --flash --compact "$AUDIT/HumanEval.jsonl.gz"
python3 results/verify_speedup.py out/independent-01
```

This compares a new candidate to the original frozen baseline. For a new speed claim, also time the baseline again on the same machine. Alternate run order, log clocks and temperature, and report all replicates. Keep these new records separate from the pinned comparison.

## Next investigation

1. Freeze a new prompt set before tuning. Include unfamiliar code, multi-turn edits, arithmetic, translation, long answers and inputs close to the context boundary. Keep the model, tokenizer, prompt template, cap and greedy policy fixed.
2. Run the ordinary target first, then fresh and prefix modes in original, shuffled and reversed order. Exercise repeated prompts, edits near the beginning and end, and shared histories around 512 positions. Do not pass expected IDs into generation.
3. For any mismatch, retain both raw runs and the preceding request. Find the first divergent position. Compare the two leading target logits on the same prefix, then isolate branch masking, position indices, history restoration and arithmetic order. Report a mismatch even if the answer appears better.
4. Evaluate correctness separately. Use stronger private tests for code, held-out answer keys for factual tasks and blinded human review for open-ended responses. Report errors common to both decoders separately from new failures. Do not pool these scores with HumanEval.
