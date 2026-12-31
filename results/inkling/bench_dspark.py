"""Benchmark Inkling 2 Mini (AR or DSpark speculative decoding) across dev, joined, and x16 suites."""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results/qwen3-moe/scripts"))
sys.path.insert(0, str(ROOT / "results/qwen3-dense/scripts"))
import moe  # noqa: E402
import quality  # noqa: E402

SERVER = str(ROOT / "out/llama-inkling-build/bin/llama-server")
BASE_ENV = dict(os.environ)
BASE_ENV["LD_LIBRARY_PATH"] = (
    f"{ROOT}/out/llama-inkling-build/bin:"
    f"{ROOT}/out/local/gtx-toolkit/lib64:"
    f"{ROOT}/out/local/gtx-toolkit/deps/nvidia/cublas/lib"
)


def load_suites():
    return {
        "dev": [{"task": r["task"], "prompt": r["prompt"], "cap": r["cap"]} for r in moe.requests()],
        "joined": json.loads((ROOT / "results/qwen3-moe/cases/moe_joined_cases.json").read_text()),
        "x16": json.loads((ROOT / "results/qwen3-moe/cases/moe_x16_cases.json").read_text()),
    }


def run_py(text, fn_name, test_code):
    code = quality.extract(text)
    runner = (
        "import resource\n"
        "resource.setrlimit(resource.RLIMIT_AS, (256*1024*1024, 256*1024*1024))\n"
        "ns = {}\n"
        f"exec({code!r}, ns)\n"
        f"exec({test_code!r}, ns)\n"
        f"ns['check'](ns[{fn_name!r}])\n"
    )
    try:
        r = subprocess.run([sys.executable, "-c", runner], timeout=2, capture_output=True)
        return r.returncode == 0
    except Exception:
        return False


def check_quality(all_rows):
    by = {r["task"]: r["text"].strip() for r in all_rows}

    def jcheck(s, want):
        try:
            return json.loads(s) == want
        except Exception:
            return False

    return {
        "arithmetic": re.findall(r"[-+]?\d+(?:\.\d+)?", by.get("arithmetic", ""))[-1:] == ["395"],
        "reasoning": by.get("reasoning", "").lower().replace(" ", "") == "red,blue,green",
        "extraction": jcheck(by.get("extraction", ""), {"item": "steel washers", "quantity": 17}),
        "code": run_py(by.get("code", ""), "unique_first", "def check(fn):\n  for xs,w in [([],[]),(['a','b','a','c','b'],['a','b','c'])]: c=xs[:]; assert fn(c)==w and c==xs\n"),
        "bakery": re.findall(r"[-+]?\d+(?:\.\d+)?", by.get("bakery", ""))[-1:] == ["71"],
        "classes": jcheck(by.get("classes", ""), {"Pottery": 7, "Dance": 6, "Choir": 0}),
        "interleave": run_py(by.get("interleave", ""), "interleave", "def check(fn):\n  for a,b,w in [([],[],[]),([1,2],['x'],[1,'x',2]),([1,2],[3,4],[1,3,2,4])]: x,y=a[:],b[:]; r=fn(x,y); assert r==w and x==a and y==b\n"),
        "pages": re.findall(r"[-+]?\d+(?:\.\d+)?", by.get("pages", ""))[-1:] == ["535"],
        "harbor": jcheck(by.get("harbor", ""), {"Swift": "18:45", "Ember": "12:00", "Dawn": "08:05"}),
        "runs": run_py(by.get("runs", ""), "run_lengths", "def check(fn):\n  for xs,w in [([],[]),([1,1,2,2,2,1],[(1,2),(2,3),(1,1)]),([[1],[1],[2]],[([1],2),([2],1)])]: assert fn(xs)==w\n"),
    }


def bench_model(model_path, draft_path=None, port=18089, ubatch=32):
    kv = os.environ.get("INK_KV", "q8_0")
    batch = os.environ.get("INK_BATCH", "512")
    draft_max = os.environ.get("INK_DRAFT_MAX", "2")
    cmd = [
        SERVER, "-m", str(model_path),
        "-ot", r"token_embd\.weight=CPU",
        "-ngl", "99", "-c", "2048", "-b", batch, "-ub", str(ubatch), "-np", "1", "-t", "4",
        "-ctk", kv, "-ctv", kv,
        "--host", "127.0.0.1", "--port", str(port),
        "--no-webui", "--metrics", "-fa", "on", "--cache-reuse", "0",
    ]
    if draft_path:
        cmd += [
            "-md", str(draft_path), "-ngld", "99",
            "--spec-type", "draft-dspark", "--spec-draft-n-max", draft_max,
            "-ctkd", "q8_0", "-ctvd", "q8_0",
        ]
    log_path = Path(f"/tmp/inkling_srv_{port}.log")
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=logf, env=BASE_ENV, cwd=ROOT)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    logf.flush()
                    raise RuntimeError(f"Server exited early:\n{log_path.read_text()[-1500:]}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except Exception:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Server health timeout")

            suites = load_suites()
            all_rows = []
            for sname, tasks in suites.items():
                s_vis = s_dec_tok = s_draft_n = s_draft_acc = 0
                s_wall = s_dec_ms = 0.0
                per = []
                for t in tasks:
                    prompt = (
                        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                        f"<|message_user|><|content_text|>{t['prompt']}<|end_message|>"
                        "<|message_model|><|content_text|>"
                    )
                    payload = json.dumps({
                        "prompt": prompt,
                        "n_predict": t["cap"],
                        "temperature": 0.0,
                        "stop": ["<|end_message|>", "<|content_model_end_sampling|>"],
                        "special": True,
                        "cache_prompt": False,
                    }).encode()
                    t0 = time.perf_counter()
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/completion",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=120) as r:
                        res = json.loads(r.read())
                    wall = time.perf_counter() - t0
                    tim = res.get("timings", {})
                    n_pred = tim.get("predicted_n", res.get("tokens_predicted", 0))
                    dec_ms = tim.get("predicted_ms", 0.0)
                    s_vis += n_pred
                    s_wall += wall
                    s_dec_tok += n_pred
                    s_dec_ms += dec_ms
                    s_draft_n += tim.get("draft_n", 0)
                    s_draft_acc += tim.get("draft_n_accepted", 0)
                    dtps = (n_pred / (dec_ms / 1000.0)) if dec_ms > 0 else 0.0
                    per.append(f"{t['task'][:6]}={dtps:5.1f}")
                    all_rows.append({"task": t["task"], "text": res.get("content", ""), "n_pred": n_pred})
                acc_pct = (100.0 * s_draft_acc / s_draft_n) if s_draft_n > 0 else 0.0
                print(
                    f"  {sname:6s}: vis={s_vis/s_wall:6.2f} dec={s_dec_tok/(s_dec_ms/1000.0):6.2f} tok/s "
                    f"| draft_acc={s_draft_acc}/{s_draft_n} ({acc_pct:4.1f}%) | {' '.join(per)}"
                )
            q = check_quality(all_rows)
            print(f"  QUALITY: {sum(q.values())}/{len(q)} {q}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    model = sys.argv[1]
    draft = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "none" else None
    print(f"=== BENCH {model} | draft={draft} ===")
    bench_model(model, draft)
