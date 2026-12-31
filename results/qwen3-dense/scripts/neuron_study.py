"""Analyze neuron stability on held-out prompts and transfer a Q4 layout to Q5."""
import json
import sys
from pathlib import Path

import numpy as np
from quiet import fit_order, opportunities


def correlation(a, b):
    if not a.std() or not b.std():
        return None
    return float(np.corrcoef(a, b)[0, 1])


def analyze(fit, test, bits, rng):
    train_rate = fit.mean(0)
    rate = test.mean(0)
    top = train_rate.argsort()[-max(1, len(rate)//10):]
    scale = 16 if bits == 6 else 32
    indices = np.arange(len(rate)).reshape(-1, scale)
    shuffled = rng.permuted(indices, axis=1).ravel()
    order = fit_order(fit, bits)
    assert np.array_equal(np.sort(order.reshape(-1, scale), axis=1), indices)
    # Measure whether channels go quiet together beyond what individual
    # frequencies predict. The ordering is fitted without any test examples.
    stats = {
        "mean_zero": float(rate.mean()),
        "fit_test_corr": correlation(train_rate, rate),
        "quietest_decile_test": float(rate[top].mean()),
        "always_zero": int(np.count_nonzero((rate == 1) & (train_rate == 1))),
        "over_90pct": int(np.count_nonzero(rate >= 0.90)),
        "active_after_perfect_fit": int(np.count_nonzero((train_rate == 1) & (rate < 1))),
        "original": opportunities(test, bits),
        "random": opportunities(test[:, shuffled], bits),
        "learned": opportunities(test[:, order], bits),
    }
    return stats, order


def read_trace(path):
    meta = json.loads(path.read_text())
    steps = sum(row["steps"] for row in meta["cases"])
    shape = (steps, len(meta["bits"]), meta["channels"])
    data = np.memmap(path.with_suffix(".i8"), mode="r", dtype=np.int8).reshape(shape)
    fit = np.concatenate([np.full(r["steps"], r["split"] == "fit") for r in meta["cases"]])
    assert fit.any() and not fit.all()
    return meta, data, fit


def study(path, reference=None):
    meta, data, fit = read_trace(path)
    original = path.with_name(path.name.replace("-neurons", "-redundancy"))
    if "8B-Q4_K_M" in path.name and original.exists():
        # Independent comparison to the earlier full-logit audit.
        known = {row["prompt"]: row["slots"] for row in json.loads(original.read_text())}
        start = 0
        for row in meta["cases"]:
            stop = start+row["steps"]
            assert row["matches"] == row["steps"]+1
            assert np.array_equal((data[start:stop] == 0).sum((0, 2)),
                                  [s["zeros"] for s in known[row["prompt"]][3::4]])
            start = stop
    rng = np.random.default_rng(1070)
    results, orders = [], []
    if reference:
        other, ref_data, ref_orders = reference
        assert data.shape == ref_data.shape
        assert [r["prompt"] for r in meta["cases"]] == [r["prompt"] for r in other["cases"]]
    for layer, bits in enumerate(meta["bits"]):
        mask = data[:, layer] == 0
        test = mask[~fit]
        stats, order = analyze(mask[fit], test, bits, rng)
        stats.update(layer=layer+1, bits=bits)
        if reference:
            transferred = ref_orders[layer]
            assert np.all(transferred//32 == np.arange(len(order))//32)
            stats["from_q4"] = opportunities(test[:, transferred], bits)
            q4 = ref_data[~fit, layer] == 0
            stats["q4_test_corr"] = correlation(q4.mean(0), test.mean(0))
            stats["q4_zero_jaccard"] = float((test & q4).sum() / (test | q4).sum())
        results.append(stats)
        orders.append(order)
    order_array = np.array(orders, dtype="<u2")
    report = {"model": meta["model"], "fit_steps": int(fit.sum()), "test_steps": int((~fit).sum()),
              "channels": data.shape[2], "layers": results}
    dest = path.with_name(path.name.replace("-neurons", "-layout"))
    dest.write_text(json.dumps(report, indent=2, allow_nan=False))
    order_array.tofile(dest.with_suffix(".u16"))
    print(dest.name, "highest held-out sparsity:", flush=True)
    for r in sorted(results, key=lambda a: -a["mean_zero"])[:3]:
        print(r["layer"], r["bits"], *(round(r[k], 4) for k in
              ("mean_zero", "fit_test_corr", "quietest_decile_test")), r["over_90pct"], r["always_zero"],
              {k: [round(v, 6) for v in r[k].values()] for k in
               ("original", "random", "learned", "from_q4") if k in r}, flush=True)
    return meta, data, order_array


if __name__ == "__main__":
    q4_layout = None
    for name in sys.argv[1:]:
        capture = Path(name)
        measured = study(capture, q4_layout if "8B-Q5_0" in name else None)
        if "8B-Q4_K_M" in name:
            q4_layout = measured
