# Prompt-calibrated neuron drafting

The [pruning paper](../moe-cpu-v1/#checking-the-published-artifact)
motivated a different experiment: can a narrower expert propose tokens
cheaply enough for the complete 30B model to verify? This is online
activation scoring, not the paper's offline Fisher estimator. One
loaded Qwen3-30B-A3B-Instruct-2507 Q3_K_M serves both roles. The GTX
1070 and i7-7700K use `split` 26, four threads, dispatch 1, prefetch,
down overlap and **CPU mode 3** for all timing. This isolates drafting from
the four-token experiment.

* For each prompt, start with fresh KV and fresh masks. In the first
  26 layers, collect the difference of summed squared pre-quantization
  down inputs for each adjacent pair of channels per expert, over the
  intercepted prompt chunks. A pair's higher-energy channel wins.
* During drafting only, CPU gate/up misses for previously seen experts
  compute 384 of 768 rows, zeroing the other half. Unseen experts,
  CUDA hits and the GPU tail run full width. Down matrices still run
  full width. The router always selects eight experts.
* Starting with the last committed output, predict one or two tokens.
  Discard the draft KV suffix and verify the pending token and guesses
  in a single full-width causal target batch (original experiment) or
  one position at a time (serial diagnostic). Commit target decisions
  through the first mismatch or EOS, or include one bonus decision
  if all guesses match. Truncate unused KV and check its position.
  If only one output fits, decode it normally.
* `accepted` counts extra emitted tokens beyond one per round, not
  matching EOS without a bonus. `verified` counts every position
  evaluated by the target batch, including discarded suffixes. An
  audit repeats every intercepted **target** projection using the
  stock CPU reference. It does not compare deliberately pruned drafts
  to dense outputs.

## Measurement

The [screen](screen.jsonl) uses six development prompts in order
0, 1, 2, 2, 1, 0 (0 = no draft). Select the nonzero depth by fewest
changed tasks, breaking ties by total external wall time. The
[transfer](transfer.jsonl) compares that candidate with control in
forward and reverse order on [fresh prompts](../../results/moe_neuron_cases.json).
Both are checked against independent greedy `local` responses. Only
visible tokens count. External wall time includes prompt calibration,
drafting, rollback, verification, rejected work, rendering, IPC,
synchronization and request gaps. Report one startup for each mixed
session. The separate [audit](confirm.jsonl) adds six boundary cases.

### Development result

Source `36ace39`. Two passes, 350 visible tokens per depth; no changes
to IDs, text or stops. The arithmetic task hit its cap and failed its
check in all three modes. Ordering, JSON and sandboxed code checks
passed in all three.

| Guesses | Wall s | Visible tok/s | Extra tokens / guesses | Draft ms/guess | Verify ms/round |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 15.853 | 22.08 | — | — | — |
| 1 | 19.505 | 17.94 | 168 / 178 | 30.31 | 50.39 |
| 2 | 20.691 | 16.92 | 228 / 240 | 29.73 | 69.55 |

Depth one was selected for the transfer test. It skipped 14,223,360
gate/up rows in the draft passes, but still paid for attention,
routing, down matrices, the GPU tail and the vocabulary projection.
Each draft call took roughly as long as a greedy step (29.46 ms).

To see whether better guesses alone could close the gap, let `s` be
the control decode time per position, `r` the number of rounds, `g`
the number of guesses and `V` the total verification time. Even if all
guesses earned one extra token at those same batch costs, the time
available per guess would be `((r + g) * s - V) / g`. This ignores
calibration costs and terminal tails. The development budgets were
8.53 ms (one guess) and 9.42 ms (two). Both fall far short of the
measured draft costs. This is a diagnostic, not a throughput estimate.

### Batched verification: rejected

On fresh requests, both control passes matched the local reference.
Both one-guess passes changed `email` at the 47th generated token
(ID 1573 → 8305). The wording changed from “before our team meeting”
to “ahead of the upcoming meeting.” The model stopped after 70 IDs
instead of 69. Each pass had five other matching responses.

| Variant | Visible tokens | Wall s | Visible tok/s |
| --- | ---: | ---: | ---: |
| Control | 416 | 17.924 | 23.21 |
| One guess, batched target | 418 | 22.722 | 18.40 |

Different outputs, **no speedup credit**. Including 20.304 s startup
the mixed session yielded 13.68 visible tok/s. The proposer skipped
42.61% of CPU draft gate/up rows and earned 202 extra positions from
212 guesses. Nevertheless 29.93 ms per guess exceeded the optimistic
7.80 ms budget, given 49.78 ms per verification and 28.79 ms per
greedy step. Strong agreement on the development set did not establish
greedy equivalence of batched target decoding.

`orchard` hit its cap before producing the requested number even in
the reference. The catalog was correct; the `deltas` function passed
empty, singleton, mixed-sign and duplicate-input cases.

The batched audit reproduced the same change while 799,891,456
intercepted target projection values agreed bitwise with the CPU
reference on the inputs they received. That rules out a mismatch in
those dots on that run. It does not establish that the input states
or the rest of the batched graph equal a sequence of single steps.
Both the transfer and audit checkers reject the batched variant.

### Serial diagnostic

Source `b0d3c6e`. For an opted-in draft the CLI now uses the single-token
target graph. It stops evaluating guesses on the first correction or
EOS. The original batched target remains available only as an explicit
JSON experiment. `runtime.sha256` identifies the original preserved
binaries and `serial.sha256` the diagnostic build; the reference
outputs are shared. This mode cannot amortize target work, because
it still runs one full-width forward pass per committed position.

The [serial comparison](serial-transfer.jsonl) restored all six
responses in both repetitions. Control took 17.989 s for 416 visible
tokens (23.13 tok/s); drafting took 23.734 s for 416 (17.53 tok/s),
**24.21% lower throughput**. The mixed session reached 13.42 tok/s
including 20.276 s startup. The [serial audit](serial-confirm.jsonl)
matched 790,945,792 projection outputs bitwise, 225 generated IDs,
12 texts and 12 stop decisions (11 EOS and one cap). Tokenizer
replay passed. This supports retaining the ordinary greedy path.

The separate [combined audit](combined.jsonl) enables CPU mode 4 and
interleaves greedy requests with both draft depths in the same process.
It uses two prompts from the quartet trial with fresh KV on every
request. Compare IDs, text and stops with the saved local reference,
check that pruning is confined to the draft requests and verify
the full-width projections. These are correctness checks only.

## Replay

See [build and measurement](../../results/moe.md). From the repository
root, append `--verify` and the pinned tokenizer path for independent
tokenization and decoding.

```sh
python3 results/moe_neuron.py check evidence/moe-neuron-v1 serial-transfer
python3 results/moe_neuron.py check evidence/moe-neuron-v1 serial-confirm
python3 results/moe_neuron.py check evidence/moe-neuron-v1 combined
```

For the original batched run, omit `serial-`. Both replays
intentionally exit nonzero for the changed answer. The same data is
used for comparisons across verifier modes, so serial diagnosis is
not a second independent holdout.
