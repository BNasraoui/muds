# Expert routing across prompt microbatches

The [first page audit](../moe-pages-v1/) assumed 48 CUDA router
launches in every chunk. Trace the local b8057 server with the
original [six boundary requests](../moe-split-v1/boundary.json)
and the existing `moe-top-trace.so` observer. All six responses
matched the original local IDs, texts, stops and tokenizer checks.
The trace contains 717 fused launches and 28,071 top-eight lists.
All 15,522 observed host copies matched the corresponding CUDA lists.

| Prompt tokens | Router launches per prompt chunk |
| ---: | --- |
| 31, 32, 128 | 48 |
| 129, 135, 136 | 47 then 48 |

When the prompt continues in the next chunk, layer 47 has no
output positions, so its experts do not run. In the last chunk
only one position reaches its experts. A simple modulo-48 counter
would use the wrong expert permutation after the first chunk.
`991018e` checks the expected row count at each launch and resets
the layer at the actual chunk boundary. The observer explicitly
synchronizes; its elapsed times are not generation benchmarks.

```sh
python3 results/moe_map.py trace evidence/moe-pages-v2
```
