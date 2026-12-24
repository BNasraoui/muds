# How much of the pruning is common across tasks?

Recount of the [published data](https://doi.org/10.5281/zenodo.25199661)
for [García-Carrasco et al.](https://arxiv.org/abs/2612.24055).
The paper uses task gradients to rank MLP channels across layers. A
smaller dense network needs the corresponding gate/up rows and down
columns physically removed. Our [earlier draft](../moe-neuron-v1/)
used prompt activation energy and full-width downs instead.

`matrix_fisher_qwen_50.json`: dense Qwen3-4B, half the channels removed
using a separate mask per row. Counts reconstructed from positive margins,
with the same test slice and seed as the parent. These are candidate
decisions, not free-generation token comparisons.

| Calibration | Names /128 | Addition /125 | Colors /50 | ARC-Easy /128 |
| --- | ---: | ---: | ---: | ---: |
| Parent | 128 | 119 | 50 | 122 |
| Names | 128 | 10 | 49 | 39 |
| Addition | 92 | 105 | 45 | 35 |
| Colors | 126 | 12 | 50 | 63 |
| ARC-Easy | 107 | 8 | 50 | 111 |

All four masks remove 109,445 of the same 350,208 channels (31.25%).
Independently choosing the same number of removals **in each layer**
would give 84,221 in expectation. The overlap partly reflects a common
preference for particular layers. The archive does not evaluate the
intersection as a standalone model.

The [separate curve experiment](../moe-cpu-v1/#checking-the-published-artifact)
uses different masks. At the largest cuts retaining 95% of each parent
task accuracy (60/30/60/40%), 82,272 removals coincide (23.49%),
versus 64,581 expected given the layer counts. Only 13 of 1,368 aligned
groups of 256 channels are wholly inside the intersection. Compaction
could form 312 such groups within layers. This is a layout calculation
on the dense masks; changing quantization groups can change outputs.

## Separate 30B Q3_K_M storage budget

Micro's 45 Q4-down and three Q5-down layers use 273 and 297 MiB of
expert weights per layer, respectively, totaling 13,176 MiB. The
[split configuration](../moe-bias-v1/) spends 22 × 273 MiB on tail
experts, 26 × 18 × 2 × 768 × 896 bytes on padded pairs and
6 × 2048 × (23 × 432 + 3 × 528) bytes on downs: 6,755.25 MiB.
Holding other allocations and headroom fixed, fitting all experts
into that budget would require **48.73% fewer expert bytes**. A
uniform cut from 768 to 512 channels still needs 8,784 MiB. A
256/512 split across 24 layers each would need 6,576–6,600 MiB,
depending on which widths go to Q5 banks. This assumes compact native
blocks and would require runtime support and calibration on the MoE
itself. Neither accuracy nor latency follows from the byte count.

```sh
python3 evidence/moe-fisher-v1/overlap.py out/moe-cpu/gisp_circuits_zenodo.zip
```
