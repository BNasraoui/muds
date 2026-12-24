# How much can a uniform cache resize buy?

This is a development-trace calculation, **not measured performance**.
The [original trace](../moe-v1/experts-25.routes.jsonl.gz) came from
the older 25-bank run. Use the first 26 layers of its recorded routes
as a proxy. Its selections differ slightly from current split-26.

Count the logical CPU weight bytes avoided by a GPU hit during the
174 decode steps. A gate/up pair avoids `2 × 768 × 880` bytes and
uses 1.3125 MiB on Pascal after padding. A down hit avoids and stores
1.03125 MiB in the first three layers or 0.84375 MiB elsewhere.
Charge each cache for its full size and each dynamic slot for one
upload per request, even if fewer experts qualify.

Hold the extra cache budget to 749.25 MiB and request uploads to
204 MiB, excluding scratch space. Sweep all uniform counts:
0–14 fixed entries in each of the two caches, plus as many prompt
entries as the upload budget permits. Take the fixed entries in
frozen profile order; fill the prompt slots by decreasing frequency
in the current prompt, with at least three uses and ties by expert
ID. Exclude fixed entries in each ranking. No future selections
influence the cache contents.

| Fixed + prompt pairs | Fixed + prompt downs | Weights MiB | Refresh MiB | Avoided MiB/step |
| --- | --- | ---: | ---: | ---: |
| 14 + 4 | 3 + 3 | 749.25 | 204.0 | 128.87 |
| 8 + 4 | 12 + 3 | 747.00 | 204.0 | 131.80 |
| 10 + 4 | 9 + 3 | 747.75 | 204.0 | 131.50 |

The current allocation ranks first if the down cache is limited
to six entries. Even allowing larger down caches, the best of 7,122
feasible layouts saves only 2.94 additional MiB per step by this
metric. This calculation ignores prefill, launch and transfer times,
the CPU cost of each format, and the extra scratch needed for more
down jobs. It suggests testing better reuse or faster CPU kernels
before rebuilding the executor for a larger uniform down cache.

Reproduce from the repository root:

```python
from collections import Counter
from itertools import product
import gzip, json

with gzip.open("evidence/moe-v1/experts-25.routes.jsonl.gz") as f:
    _, *rows = map(json.loads, f)
with open("evidence/moe-split-v1/profile.json") as f:
    profile = json.load(f)

cases = []
for row in rows:
    n = row["input"]
    for i, bank in enumerate(profile):
        route = row["routes"][i]
        freq = Counter(e for ids in route[:n] for e in ids)
        rank = sorted((e for e in freq if freq[e] >= 3), key=lambda e: (-freq[e], e))
        hits = Counter(e for ids in route[n:] for e in ids)
        cases.append((bank, rank, hits, 1.03125 if i < 3 else 0.84375))

def layouts(pair):
    slot = 34.125 if pair else 22.5
    for k, m in product(range(15), range(int(204/slot)+1)):
        total = 0
        for bank, rank, hits, size in cases:
            fixed = set(bank[:k])
            dynamic = [e for e in rank if e not in fixed][:m]
            total += sum(hits[e] for e in fixed.union(dynamic)) * (1.2890625 if pair else size)
        yield k, m, total/174, slot*(k+m), slot*m

options = [(a[2]+b[2], a[:2], b[:2]) for a, b in product(layouts(True), layouts(False))
           if a[3]+b[3] <= 749.25 and a[4]+b[4] <= 204]
print(len(options), max(options), max(x for x in options if sum(x[2]) <= 6))
```
