# Development runs: six prose requests

Only the first six [mixed requests](../../../results/serving_cases.json)
were used for proposal tuning. Every run matched the 768 IDs, texts
and cap decisions from [greedy Micro](../../serving-v1/reference.jsonl).
Each used a fresh context. Only `previous.jsonl` and `proposer.jsonl`
have external wall times. Other times below are internal decode totals
including draft, useful for screening but not throughput claims.

## Coverage

The [rank probe](ranks.jsonl) computed proposals, recorded the best 16
token IDs and logit gaps at each draft position, then discarded its
guesses. The target advanced one token per pass. No reference IDs were
inputs to inference. This yields 126 eligible starting points per task:
the first ID comes from prefill and there is no draft for the final
target-only step. The [trace](ranks.trace.xz) has 756 records and 10,710
ranked positions. At the first position, the correct token was first
479 times (63.4%), in the top four 630 times (83.3%) and outside the top
16 in 62 cases (8.2%). Of the 476 with a correct first guess and a
second position to score, just 242 had a correct second guess.

```sh
python3 results/rank_replay.py evidence/proposer-v1/pilot
```

This checks every pilot's greedy equivalence, the trace digest, prefix
lengths and [conditional rank counts](ranks-summary.json), and replays
probability-ranked trees. Each depth uses a softmax over 16 scores;
the cost of extending a non-leading choice increases by 0.25 in negative
log probability. The tree includes the root. At temperatures 0.45–2,
the best simulated pass counts were 296 (8 positions) and 275 (16).
These are estimates. The draft shortlist in a real run also collects
tokens from rejected branches. The simulation omits that feedback and
does not measure the cost of constructing or verifying nested trees.
We kept the existing three-sibling limit.

## What changed the cost

All Z-Lab rows below use a 16-position block and `FAN=1 LONG_TILE=1`.
`POLICY` scales the scheduler's estimates only, never target sampling.

| Log | Change | Passes | Draft s | Decode s |
| --- | --- | ---: | ---: | ---: |
| [current](current.jsonl) | Previous configuration | 288 | 1.620 | 10.618 |
| [sharp](sharp.jsonl) | POLICY=0.55 | 299 | 1.701 | 11.369 |
| [soft](soft.jsonl) | POLICY=1.2 | 288 | 1.609 | 10.339 |
| [soft2](soft2.jsonl) | POLICY=1.6 | 295 | 1.640 | 10.434 |
| [short](short.jsonl) | WIDTH=7 | 290 | 1.618 | 10.668 |
| [reduced](reduced.jsonl) | SHORT=2048 LEXICON=2048 CARRY=12 | 294 | 1.514 | 10.731 |
| [expanded](expanded.jsonl) | SHORT=65536 | 286 | 1.930 | 10.910 |
| [full](full.jsonl) | All draft vocabulary rows | 285 | 2.502 | 11.500 |

`screen-*` trials changed the scheduler scale after four passes if
the running average of accepted guesses per pass fell below `BOUND`.
The trial with `SOFT=1.2 BOUND=3` took 286 passes, 2,047 guesses and
10.339 s of decode. The 2.5 threshold took the same passes and 2,084
guesses. Both trials at 1.4 took 289 passes. A bound of 100 switches
unconditionally after four passes and took 288.

The [tile screening sample](tile-sample.json) compares shared-memory
and narrow Q5 projections against the ordinary GPU computation. At
eight positions the 24,576-row gate/up projection went from 348.17 to
331.14 µs and the 4,096-row down projection from 183.23 to 170.99 µs.
At 14, the existing 16-wide shared tile also beat the 14-wide kernel.
These are CUDA event medians, not whole-model times. The final
[8-wide verification](tail8.json) checks slots 2 and 3 at 6–8 positions
against the dense reference, 1,204,224 outputs including reference rows.
The [fork test](fork.txt) compares the full vocabulary and subsequent
continuation against separate linear passes.

With the final executable and external clock, [previous](previous.jsonl)
versus [proposer](proposer.jsonl) measured 69.24 vs 71.76 visible tok/s
on the same development requests (one run each). Passes fell 288 → 286
and proposals 2,569 → 2,047. The scheduler switched on 243 passes.

## Draft alternatives

The [Red Hat checkpoint](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.dflash/tree/e488639bef37448c6d644fe38b1358e5c5c6d9d3)
was trained on responses without thinking. It uses causal sliding
attention, which covers this entire 2K context. We reuse Micro's
embedding and output head. Pack it with
`python3 results/flash_pack.py out/redhat.safetensors --redhat --compact`.
The converter checks the upstream digest and marks the attention type
in the file header. The model is optional.

`run-*` filenames give checkpoint, block size and scheduler scale with
the experimental `DRAFT8=1` projection path available for blocks of
up to eight. At 0.8, Red Hat needed 324 passes with a full block and
326 with eight positions. At 1.2 with eight it needed 317. Z-Lab
itself needed 310 and 315 passes with the shorter block at 0.8 and 1.2.
The faster short draft could not offset the added target work.
The [Red Hat](tiles-redhat.txt) and [Z-Lab](tiles-dflash.txt) GPU tests
compare projections, feature KV and the mapped draft head bitwise.
The causal test also matched 138,992 logits between 8- and 16-position
forwards with the same prefix. Z-Lab uses bidirectional masks within
the draft block, so shortening that block can change earlier guesses.

The older `redhat-*` and `block7-*` probe logs used a temporary loader.
Their filename fields after the model are causal mask (0/1), take the
first prediction at the anchor (0/1), block size and scheduler scale.
The [DeepSeek block-7 checkpoint](https://huggingface.co/deepseek-ai/dflash_qwen3_8b_block7/tree/9e44dbbb6cb68b0c943abf9c5fc3c17c00897cdf)
(`9d9482b3d342c762dd428878ff1714da829beeadb9b823d4955a257ea7c067ae`)
needed 304 passes in the best of four mask/alignment probes.
This was an exploratory adaptation, not an evaluation of its native
inference stack. Neither alternate model is used in the paired trials.
