# Micro: fresh non-code pilot on the GTX 1070

This is an exploratory timing run of the 28 existing quality-audit requests, in their original order. It is separate from HumanEval. No context reuse or cross-request batching. Each configuration runs once, so differences can include run-order and clock effects.

| Log | Configuration |
| --- | --- |
| `original.jsonl` | Micro `request_bench`, adaptive Qwen3-0.6B Q8_0 |
| `siblings.jsonl` | `flash_server`, exact `siblings-v1` settings from the HumanEval run |
| `linear.jsonl` | Same `flash_server` with `PATHS=0 TREE=0`, retaining the cost-aware linear scheduler |

The third configuration uses the final optimized kernels; it is not the earlier `flash-v1` build or an external serving engine. All runs use the same Qwen3-8B Q5_0 target. `summary.json` records the common accelerated settings, executable hashes, commands and phase totals. Compare the output IDs, text, stop flags and input lengths against `greedy-reference.json` by task ID. The servers receive only the fields in `requests.json`.

The external timer starts after the server prints its startup header and stops after the client parses the last response. `wall_ns` covers all 28 requests and inter-request gaps. `open_wall_ns` starts just before sending request 24 and runs through the end of the same process's workload. Divide the sum of `len(ids) - int(eog)` by seconds. `cold_ns` additionally charges startup to the full run. The draft time, when reported, is part of decode time.

The **open** subset is the last four requests, not additional trials. These are short prompts (32–38 tokens) followed by 192 generated IDs each; all reached the cap. The first 24 questions include four 568-token lookups returning just nine visible tokens combined. This mix tests prompt cost and short responses as well as generation. It does not measure sustained long-context generation or concurrent serving.

| Visible tok/s, excluding startup | Original | Optimized linear | Optimized multi-path |
| --- | ---: | ---: | ---: |
| All 28 (981 visible) | 34.62 | 46.10 | 47.32 |
| Four open-ended (768 visible) | 55.64 | 56.87 | 58.40 |

All three matched the independently generated 1,002 IDs, texts and stop flags. The multi-path run saved 7.60 seconds versus the original on all 28 prompts. Of that, 6.67 seconds came from faster prompt processing. On the open subset it won three of four requests versus the original, losing on the Spanish dialogue. Compared with optimized linear DFlash, multi-path verification reduced target passes from 377 to 336 but increased time per pass. The observed 2.7% throughput gain is a single measurement, not a reliable estimate of a general speedup.

**Follow-up control:** `open-full-vocab.jsonl` is a separate fresh process for requests 24–27 only. Same multi-path configuration except `SHORT=150912`, `LEXICON` and `CARRY` unset. The mandatory final 1,024 IDs bring the mapped draft projection to all 151,936 rows, verified from each row's `draft_rows / draft_positions`. It matched all 768 IDs, texts and stop flags, used 337 passes and returned 55.18 visible tok/s. Expanding the vocabulary did not recover the gap with code in this sample. The 8B target used the full vocabulary in every configuration.
