# Which projections change batched predictions?

Follow-up to the [KV snapshot audit](../moe-width-kv-v1/), using the
same checkpoint, device, policy and inputs. Build `4af5e32`. Score each
of three 64-position suffixes once per intervention. Keep batched
attention, masks, KV allocation and all expert computations. Slice
only the specified CUDA projections into single-position submissions:

1. Q, K and V: 9,216 projections per suffix.
2. Also attention output and expert router: 15,360 per suffix.

| Width | Choice differences / 192 (1 → 2) | First changed KV layer (1 → 2) | ms/input (2) |
| ---: | ---: | --- | ---: |
| 1 (reference) | 0 | none | 22.388 |
| 2 | 5 → 5 | 1–2 → 1–2 | 23.823 |
| 4 | 1 → 0 | 1–3 → none | 21.226 |
| 8 | 3 → 1 | 1 → 27 | 16.216 |
| 16 | 1 → 1 | 1 → 27 | 14.044 |
| 32 | 1 → 1 | 1 → 27 | 13.093 |
| 64 | 1 → 1 | 1 → 27 | 12.407 |

Number layers from zero. At widths 8–64, intervention 2 restores all
tested K/V rows through layer 26, the first layer with GPU-only experts.
Every last-layer key still differs. Width four matches every inspected
row and greedy choice in this sample, but already exceeds the time
budget before paying for proposals. These are scoring diagnostics,
not generation rates. The server reported 64.56 MiB free at ready.

```sh
python3 results/moe_width.py check evidence/moe-width-slice-v1 --slice
```
