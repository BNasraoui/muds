# Where the adaptive run spends time

Diagnostics on `1431327`, with the [same six prompts](../../../results/moe_adaptive_cases.json),
four CPU workers, minimum one and prompt prefetch. These are internal
wall-clock observations with extra instrumentation, not throughput runs.
For whole-request rates use the [original paired measurements](../README.md).
In those measurements, generation after the first token took 71.27% of the
prefetch policy's loaded time, or 30.69 ms per decode step.

## Projection timers

[Responses](run.jsonl) and [phase totals](timings.txt), one prefill
and one decode row per request. CPU graph markers on the lead thread
bracket each split projection and each host down projection. Columns
after the phase name: gate/up ns, down ns, all CPU graphs ns, split
submission ns, split finish ns, lead worker's CPU dot loop ns, Blood
decision ns, gate/up count, down count. The four inner timers apply
only to grouped decode and are already inside gate/up. Device work
runs concurrently with the CPU dot loop.

| Phase | Gate/up | Down | Both / phase |
| --- | ---: | ---: | ---: |
| 310 input tokens | 1.656 s | 1.204 s | 72.8% |
| 305 decode steps | 2.027 s | 1.740 s | 40.2% |

The 7,930 decode groups averaged 6.64 ms for gate/up and 5.70 ms for
down **per step** across 26 layers. Of the gate/up time, the lead
worker spent 5.85 ms on CPU dots, 0.150 ms submitting GPU work,
0.100 ms finishing it and 0.0032 ms calling the Blood decision.
These timings include host call overhead. They do not measure raw
device time or all device synchronization.

On average, 136.2 of 208 selected gate/up pairs per step ran on the CPU.
Their Q3_K matrices total `136.2 × 2 × 768 × 880` bytes (175.57 MiB).
All 208 down projections ran there too: `8 × (3 × 176 + 23 × 144) × 6144`
bytes (180 MiB) for the Q5_K and Q4_K blocks. These are weight footprints,
not measured DRAM traffic. No hardware counters were available to
separate memory stalls from unpacking and arithmetic.

## Decode timeline

A [second run](timeline.jsonl) timed the existing calls with a monotonic
clock, without inserting the graph markers or any extra GPU fences.
The [host timeline](timeline.txt) partitions each one-token prediction
at entry/exit of CPU graphs containing split projections, return from
`llama_decode`, and return from sampling. Each row after `TIME` gives
stage ID, wall ns, synchronization ns, copy call ns, submission ns,
non-device-to-device copy bytes, interval count, sync count, copy count,
kernel launches and graph launches. The API measurements are nested
in wall time. They cover main-thread CUDA runtime stream/event/device
sync, `cudaMemcpyAsync`, `cudaLaunchKernel` and `cudaGraphLaunch`.

| ID | Stage | ms/step | Share |
| ---: | --- | ---: | ---: |
| 0 | Start to first host expert graph | 0.29 | 0.95% |
| 1 | 25 gaps between host expert graphs | 6.02 | 19.67% |
| 2 | 26 host expert graphs, including concurrent CUDA | 12.53 | 40.94% |
| 3 | Last host graph to decode return, including 22 GPU layers and logits | 11.38 | 37.18% |
| 4 | Greedy sampling | 0.39 | 1.26% |

The gaps include attention, routing, transfers and waiting for results;
4.38 ms/step was inside sync calls there. In stage 3, 10.32 ms was inside
copy calls for just 673,284 non-device-to-device bytes per step. This
includes waiting for preceding work in the stream. Neither interval
isolates PCIe time. Both diagnostic runs matched the reference on all
311 IDs, six texts and six stops; prompt lengths and decoded text were
also verified with the independent tokenizer.
