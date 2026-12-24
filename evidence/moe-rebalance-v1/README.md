# Rebalancing recovered expert pages

GTX 1070, Qwen3-30B-A3B-Instruct-2507 Q3_K_M, `ea0a130`.
Both arms use the same experimental [160-expert plan](../moe-pages-v2/)
and CPU Q3 mode 5. Trade four of the seven extra fixed gate/up pairs
per hybrid layer for seven extra down matrices. Compare on development
only, order 0, 7, 7, 0. All 720 timed IDs, 24 texts and stops matched
the local control. Separate verification and tokenizer replay passed.

| Extra downs | Gate/up decode hits | Down decode hits | Prompt s | Decode s | External s | Visible tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 62,288 | 13,098 | 5.894 | 9.800 | 15.715 | 22.27 |
| 7 | 56,288 | 20,202 | 6.042 | 9.921 | 15.986 | 21.89 |

350 visible tokens per arm, all intervals after load including gaps.
Both orders lost. No transfer or change to the non-page policy.

```sh
python3 results/moe_rebalance.py check evidence/moe-rebalance-v1
```
