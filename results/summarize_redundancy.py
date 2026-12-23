"""Aggregate identical projection types without hiding first-layer reuse."""
import json
import sys
from collections import Counter
from pathlib import Path

for file in sys.argv[1:]:
    data = json.loads(Path(file).read_text())
    slots = [sum(map(Counter, samples), Counter()) for samples in
             zip(*(r["slots"] for r in data), strict=True)]
    print(Path(file).stem, len(data), "prompts,", sum(r["verified_logits"] for r in data), "logits")
    for name, selected in (
        ("all", slots),
        ("QKV0", slots[:1]),
        ("QKV1+", slots[4:-1:4]),
        ("attention", slots[1::4]),
        ("gate/up", slots[2::4]),
        ("down", slots[3::4]),
        ("output", slots[-1:]),
    ):
        s = sum(selected, Counter())
        n = s["blocks"]
        c = s["compared"]
        print(f"{name:10} {n*32} values, {s['zeros']/n/32:.3%} zero, "
              f"{s['zero_words']/n/8:.4%} empty DP4A, {s['zero_pairs']} empty nibble pairs, "
              f"{s['zero_blocks']} empty groups, {s['same_ints']/c/32:.3%} same bytes, "
              f"{s['same_values']/c/32:.3%} same scaled, {s['same_blocks']} same groups, "
              f"{s['same_vectors']} consecutive, {s['seen_vectors']} reusable vectors")
        if s["updates"]:
            print(f"  {s['rounded']} rounded away and {s['zero_delta']} zero / {s['updates']} adds")
    print("Slots with any reusable vector:", [i for i, s in enumerate(slots) if s["seen_vectors"]])
