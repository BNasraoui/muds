"""Challenge a frozen layout with new prompt inputs, free-running outputs and a stress control."""
import json
import sys
from pathlib import Path

import numpy as np
from neuron_study import correlation, read_trace
from quiet import opportunities


def summarize(x, original, fit, order, bits):
    rate = x.mean(axis=0)
    quiet = original[fit].all(0)
    known = original.all(0)
    new = (~x).any(0)
    top = original[fit].mean(0).argsort()[-(len(rate)//10):]
    return {
        "positions": len(x),
        "zero": float(rate.mean()),
        "corr": correlation(original[fit].mean(0), rate),
        "quietest_decile_zero": float(rate[top].mean()),
        "woke_from_fit": int((quiet & new).sum()),
        "woke_from_seven": int((known & new).sum()),
        "unchanged_silent": int((known & ~new).sum()),
        "original": opportunities(x, bits),
        "frozen": opportunities(x[:, order], bits),
    }


def coverage(prefix):
    info, data, fit = read_trace(Path(prefix + "-neurons.json"))
    order = np.fromfile(prefix + "-layout.u16", dtype="<u2").reshape(data.shape[1:])
    challenge = json.loads(Path(prefix + "-challenge.json").read_text())
    assert info["model"] == challenge["model"] and info["bits"] == challenge["bits"]
    samples = np.memmap(prefix + "-challenge.i8", dtype=np.int8, mode="r").reshape(-1, *data.shape[1:])
    phase, domain, offset = [], [], []
    prompts = {row["prompt"] for row in info["cases"]}
    for row in challenge["cases"]:
        category = row["category"]
        domain.extend([category] * row["steps"])
        offset.extend(range(row["steps"]))
        if category == "random":
            phase.extend(["random"] * row["steps"])
        else:
            assert row["prompt"] not in prompts
            prompts.add(row["prompt"])
            phase.extend(["input"] * row["input"] + ["output"] * len(row["ids"]))
    assert len(samples) == len(phase)
    phase, domain, offset = np.array(phase), np.array(domain), np.array(offset)
    sweeps = []
    for suffix in ("-vocab.json", "-vocab-alt.json"):
        path = Path(prefix + suffix)
        if path.exists():
            sweep = json.loads(path.read_text())
            assert sweep["tokens"] == 151643 and sweep["checked"] > 0
            counts = np.array(sweep["nonzero"])
            assert counts.shape == (4, data.shape[2])
            assert counts.min() >= 0 and counts.max() <= sweep["tokens"]
            sweeps.append((sweep["prefix"], counts))
    selections = {key: phase == key for key in ("input", "output", "random")}
    selections["natural"] = phase != "random"
    for key in sorted(set(domain) - {"random"}):
        selections[key] = domain == key
    results = []
    for layer, bits in enumerate(info["bits"]):
        old = data[:, layer] == 0
        x = samples[:, layer] == 0
        known = old.all(0)
        result = {
            "layer": layer+1,
            "quiet_fit": int(old[fit].all(0).sum()),
            "quiet_seven": int(known.sum()),
            "quiet_all": int((known & x.all(0)).sum()),
            "splits": {},
        }
        if layer < 4:
            # Match the budget per prompt, not just the number of prompts.
            # Include the template in each prefix, in the recorded order.
            result["first_64_per_prompt"] = {}
            for key in sorted(set(domain) - {"random"}):
                sample = (domain == key) & (offset < 64)
                result["first_64_per_prompt"][str(key)] = {
                    "positions": int(sample.sum()),
                    "woke_from_seven": int((known & ~x[sample].all(0)).sum()),
                }
            values = samples[selections["natural"], layer][:, known]
            result["previously_silent_magnitudes"] = np.bincount(np.abs(values).ravel()).tolist()
            result["positions_with_exception"] = int((values != 0).any(1).sum())
            remaining = known & x[selections["natural"]].all(0)
            result["sweeps"] = []
            for text, counts in sweeps:
                silent = counts[layer] == 0
                remaining &= silent
                result["sweeps"].append({
                    "prefix": text,
                    "silent_this_sweep": int(silent.sum()),
                    "woke_from_seven": int((known & ~silent).sum()),
                    "still_silent_after_natural_and_sweeps": np.flatnonzero(remaining).tolist(),
                })
        for key, selection in selections.items():
            if layer >= 4 and key not in ("natural", "random"):
                continue
            result["splits"][key] = summarize(x[selection], old, fit, order[layer], bits)
        results.append(result)
        if layer in (1, 2, 3):
            print(layer+1, result["quiet_fit"], result["quiet_seven"], result["quiet_all"])
            for key, m in result["splits"].items():
                print(key, m["positions"], m["woke_from_seven"], m["unchanged_silent"],
                      *(round(m[k], 5) for k in ("corr", "zero", "quietest_decile_zero")),
                      round(m["original"]["empty_dp4a"], 4), round(m["frozen"]["empty_dp4a"], 4))
    Path(prefix + "-coverage.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    coverage(sys.argv[1])
