"""Fast diagnostic ablation sweep for MoE experts, channels, and layers."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
MODEL = str(ROOT / "out/Qwen3-30B-A3B-Instruct-2507-Q3_K_M.gguf")
SERVER = str(ROOT / "out/moe-local-server")
PROBE = str(ROOT / "out/moe-ablate-probe.so")
CASES = json.loads((ROOT / "results/qwen3-moe/cases/moe_cases.json").read_bytes())
REF_PATH = ROOT / "evidence/moe-tune-v1/reference.jsonl"


def build_masks(out_dir: Path):
    energy = np.fromfile(ROOT / "out/moe-child/energy.f32", "<f4").reshape(48, 128, 769)
    plan = json.loads((ROOT / "evidence/moe-wave-dev-v1/plan368.json").read_bytes())
    gpu25 = np.zeros((26, 128), dtype=np.uint8)
    for l in range(26):
        for eid in plan["pairs"][l][:25]:
            gpu25[l, eid] = 1
    gpu25_path = out_dir / "gpu25.bin"
    gpu25.tofile(gpu25_path)

    # Energy-ranked channel masks (zero requantization error!).
    scores = energy[:, :, 1:]  # (48, 128, 768)
    masks = {}
    for name, fn in [
        ("cal_512", lambda l: 512),
        ("cal_384", lambda l: 384),
        ("cal_256", lambda l: 256),
        ("cal_512_256", lambda l: 512 if (l < 12 or l >= 36) else 256),
    ]:
        m = np.zeros((48, 128, 768), dtype=np.uint8)
        for l in range(48):
            k = fn(l)
            idx = np.argsort(-scores[l], axis=1, kind="stable")[:, :k]
            np.put_along_axis(m[l], idx, 1, axis=1)
        p = out_dir / f"{name}.bin"
        m.tofile(p)
        masks[name] = p
    return gpu25_path, masks


def check_answers(rows):
    by = {r["task"]: r["text"].strip() for r in rows}
    ok = {}
    ok["arith"] = by["arithmetic"] == "395"
    ok["reason"] = by["reasoning"].lower().replace(" ", "") == "red,blue,green"
    try:
        j = json.loads(by["extraction"])
        ok["json"] = j.get("item", "").lower() == "steel washers" and j.get("quantity") == 17
    except Exception:
        ok["json"] = False
    # Check unique_first code without bwrap by quick AST/exec check on pure python
    code = by["code"]
    if "```" in code:
        parts = code.split("```")
        code = parts[1]
        if code.startswith("python"):
            code = code[6:]
    ns = {}
    try:
        exec(code, {"__builtins__": {"set": set, "list": list, "dict": dict, "len": len, "range": range}}, ns)
        fn = ns["unique_first"]
        ok["code"] = (
            fn(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
            and fn([]) == []
            and fn(["x", "x"]) == ["x"]
        )
    except Exception:
        ok["code"] = False
    return ok


def run_mode(name, ctl_line, out_dir: Path, gpu25_path: Path, mask_path: Path | None, refs):
    ctl = out_dir / "ctl.txt"
    ctl.write_text(ctl_line + "\n")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        str(ROOT / p) for p in ("out/gtx-build/bin", "out/local/gtx-toolkit/lib64", "out/local/gtx-toolkit/deps/nvidia/cublas/lib")
    )
    env["LD_PRELOAD"] = PROBE
    env["MICRO_ABLATE_CTL"] = str(ctl)
    env["MICRO_ABLATE_GPU25"] = str(gpu25_path)
    if mask_path:
        env["MICRO_ABLATE_MASK"] = str(mask_path)
    data = "".join(json.dumps(c) + "\n" for c in CASES)
    proc = subprocess.run(
        [SERVER, MODEL, "local", "26", "json"],
        input=data,
        text=True,
        capture_output=True,
        env=env,
        check=True,
    )
    lines = proc.stdout.strip().splitlines()
    rows = [json.loads(l) for l in lines[1:]]
    stats = [l for l in proc.stderr.splitlines() if l.startswith("ABLATE_STATS")]
    avg_kept = stats[-1].split("avg_kept=")[1].split()[0] if stats else "-"
    exact_tasks = 0
    prefix_match = 0
    total_ref_toks = 0
    for ref, r in zip(refs, rows):
        a, b = ref["ids"], r["ids"]
        total_ref_toks += len(a)
        if a == b:
            exact_tasks += 1
        k = 0
        for x, y in zip(a, b):
            if x == y:
                k += 1
            else:
                break
        prefix_match += k
    checks = check_answers(rows)
    passed = sum(checks.values())
    (out_dir / f"{name}.jsonl").write_text(proc.stdout)
    print(
        f"{name:14s} | kept={avg_kept:>7s} | exact={exact_tasks}/6 | prefix={prefix_match:3d}/{total_ref_toks} | "
        f"tasks={passed}/4 {checks} | fr={rows[1]['text'].strip()[:45]!r}",
        flush=True,
    )


def main():
    out_dir = ROOT / "out/moe-ablate-v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu25_path, masks = build_masks(out_dir)
    ref_lines = REF_PATH.read_text().strip().splitlines()
    refs = [json.loads(l) for l in ref_lines[1:7]]

    # Run all modes sequentially? Wait: model load is ~20s per process;
    # better: keep ONE persistent server process per mask-free group!
    modes = [
        ("noop_glu", "noop_glu 0 1.0"),
        ("noop_w", "noop_w 0 1.0"),
        ("topk_6", "topk 6 1.0"),
        ("topk_4", "topk 4 1.0"),
        ("topk_3", "topk 3 1.0"),
        ("topk_2", "topk 2 1.0"),
        ("mass_90", "mass 0 0.90"),
        ("mass_80", "mass 0 0.80"),
        ("mass_70", "mass 0 0.70"),
        ("gpu25", "gpu25 0 1.0"),
        ("gpu25_t4", "gpu25_t4 0 1.0"),
        ("skip_odd", "skip_odd 0 1.0"),
        ("dyn_ch_384", "dyn_ch 384 1.0"),
        ("dyn_ch_256", "dyn_ch 256 1.0"),
        ("dyn_ch_192", "dyn_ch 192 1.0"),
        ("cal_512", f"cal_mask 512 1.0 {masks['cal_512']}"),
        ("cal_384", f"cal_mask 384 1.0 {masks['cal_384']}"),
        ("cal_256", f"cal_mask 256 1.0 {masks['cal_256']}"),
        ("cal_512_256", f"cal_mask 384 0.5 {masks['cal_512_256']}"),
    ]

    # Single persistent server process for ALL 19 modes!
    ctl = out_dir / "ctl.txt"
    log_path = out_dir / "probe.err"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        str(ROOT / p) for p in ("out/gtx-build/bin", "out/local/gtx-toolkit/lib64", "out/local/gtx-toolkit/deps/nvidia/cublas/lib")
    )
    env["LD_PRELOAD"] = PROBE
    env["MICRO_ABLATE_CTL"] = str(ctl)
    env["MICRO_ABLATE_GPU25"] = str(gpu25_path)
    ctl.write_text("noop_glu 0 1.0\n")

    with log_path.open("w") as errf:
        proc = subprocess.Popen(
            [SERVER, MODEL, "local", "26", "json"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errf,
            text=True,
            env=env,
            bufsize=1,
        )
        hdr = proc.stdout.readline()
        assert hdr, "Server failed to start"
        print("Loaded 30B local-server once for warm 19-mode ablation sweep.", flush=True)

        for i, (name, ctl_line) in enumerate(modes):
            ctl.write_text(ctl_line + "\n")
            rows = []
            for c in CASES:
                proc.stdin.write(json.dumps(c) + "\n")
                proc.stdin.flush()
                rows.append(json.loads(proc.stdout.readline()))
            exact_tasks = sum(ref["ids"] == r["ids"] for ref, r in zip(refs, rows))
            prefix_match = 0
            total_ref_toks = 0
            for ref, r in zip(refs, rows):
                total_ref_toks += len(ref["ids"])
                for x, y in zip(ref["ids"], r["ids"]):
                    if x == y:
                        prefix_match += 1
                    else:
                        break
            checks = check_answers(rows)
            passed = sum(checks.values())
            (out_dir / f"{name}.jsonl").write_text(hdr + "".join(json.dumps(r) + "\n" for r in rows))
            print(
                f"{name:14s} | exact={exact_tasks}/6 | prefix={prefix_match:3d}/{total_ref_toks} | "
                f"tasks={passed}/4 {checks} | fr={rows[1]['text'].strip()[:45]!r}",
                flush=True,
            )
        proc.stdin.close()
        proc.wait()
    print("\n--- ABLATE_STATS ---", flush=True)
    stats_lines = [line for line in log_path.read_text().splitlines() if line.startswith("ABLATE_STATS")]
    for line in stats_lines:
        print(line, flush=True)
    non_noop = sum(1 for n, _ in modes if not n.startswith("noop"))
    if len(stats_lines) != non_noop:
        raise RuntimeError(f"Expected {non_noop} ABLATE_STATS lines, got {len(stats_lines)}")


if __name__ == "__main__":
    main()
