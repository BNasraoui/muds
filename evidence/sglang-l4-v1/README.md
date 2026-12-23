# SGLang 1.0.1 on the Colab L4

**DFlash changed the output on 23 of 176 requests.** The two modes
used the same NVIDIA L4 (23,034 MiB, driver 580.82.07), Qwen3-8B BF16
weights, BF16 KV, Triton attention, PyTorch sampling and temperature zero.
This is a separate experiment from Micro's GTX 1070 Q5_0 measurements.

| Suite | Mode | Generated IDs | Visible | Seconds | Visible tok/s | Tests passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HumanEval | [Greedy](he/greedy.jsonl) | 11,983 | 11,819 | 729.221 | 16.21 | 127/164 |
| HumanEval | [DFlash](he/dflash.jsonl) | 11,977 | 11,813 | 177.125 | 66.69 | 126/164 |
| Diagnostics | [Greedy](diagnostic/greedy.jsonl) | 1,536 | 1,536 | 93.580 | 16.41 | |
| Diagnostics | [DFlash](diagnostic/dflash.jsonl) | 1,536 | 1,536 | 47.994 | 32.00 | |

## Output checks

All 164 HumanEval requests stopped on ID 151645 within the 384-token
cap. IDs and text differed for tasks 19, 33, 68, 83, 88, 112, 113,
117, 118, 129, 132, 144 and 148. The [official test results](he/verdicts.json)
are ordered by task number, each pair greedy then DFlash. Both passed
125 tasks and both failed 36. Four detailed verdicts differed:

| HumanEval | Greedy | DFlash | First different output ID position (1-based) |
| --- | --- | --- | ---: |
| 83 | pass | AssertionError | 20 |
| 118 | pass | AssertionError | 30 |
| 129 | AssertionError | MemoryError | 99 |
| 144 | AssertionError | pass | 78 |

For example, on 144 the first differing token was ` True` versus
` False`, and the two implementations returned opposite booleans.
On 129 the new loop never decremented `k`. The cause of the token
divergences is unknown. No logits were recorded.

Both modes reached the 128-token cap on all 12 diagnostics. Only
`code/7` and `ledger/9` matched exactly. Diagnostics were not graded.
An independent decode with `tokenizers` 0.22.2 and the [pinned tokenizer](../../results/serving.md)
reproduced all 352 response strings and prompt lengths. Stop metadata
matched for each pair. No output-preserving speedup is claimed.

## Measurement

Colab could not allocate an A100. The L4 rate was 2.73 compute units/h.
About 27 minutes elapsed from the L4 allocation request through teardown,
including setup and downloads. The reported account balance dropped
by 1.13 units. After termination, usage was zero with no assignments.

One [greedy](greedy-launch.json) server ran diagnostics then HumanEval;
it was stopped before the [DFlash](dflash-launch.json) server repeated
the same order. Startup took 160.25 and 217.76 seconds, respectively,
outside the throughput intervals. One request at a time, no cache hits,
6,328 diagnostic and 29,393 HumanEval input tokens per mode. DFlash
reported 536 and 1,762 verification steps respectively. The in-VM
client timed the entire request loop, including prompt work, generation,
rejected drafts, rendering, HTTP and gaps. Only nonterminal output IDs
count toward throughput. No reference answers or tests went to Colab.

The local CLI timed out while the in-VM client was still running
HumanEval. The kernel completed the run. The resumed command skipped
complete files and retrieved the archive. All four files match the
downloaded JSONL bytes. Archive SHA-256:
`6da0c3b80566428babf5b2dce2784a6551bc105d2259589e0ad33ff2ad1e903c`.

## Replay

From the Micro root, with the [pinned dataset and sandbox](../../results/quality-audit/HANDOFF.md):

```sh
sha256sum -c evidence/sglang-l4-v1/checksums.sha256
python3 results/sglang_bench.py check evidence/sglang-l4-v1/diagnostic
python3 results/sglang_bench.py check evidence/sglang-l4-v1/he --humaneval out/HumanEval.jsonl.gz
```

Both checks are expected to exit nonzero with `Not greedy-equivalent`
after reporting differences. The HumanEval check rewrites `verdicts.json`.
See [launch and timing details](../../results/serving.md) for new runs.
