"""Compare capped and non-code requests with independent greedy GPU decoding."""
import json
import subprocess

from quality import compare, out


def run(server, draft, requests, *args):
    cmd = [out/server, out/"Qwen3-8B-Q5_0.gguf", out/draft, *args]
    data = "".join(json.dumps(r)+"\n" for r in requests)
    result = subprocess.run(cmd, input=data, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr)
    return list(map(json.loads, result.stdout.splitlines()[1:]))


if __name__=="__main__":
    prefix = "Translate this into Japanese, with no commentary: "
    long = "The tide came in. The boats left port. " * 54
    examples = [
        ("Describe a thunderstorm from the point of view of a dog.", 1),
        ("Describe a thunderstorm from the point of view of a dog.", 7),
        ("Write a four-line poem about a broken clock.", 64),
        (prefix+"Fresh peaches are on the table.", 40),
        (prefix+"Fresh peaches are on the chair.", 40),
        ("¿Por qué se forma el arcoíris? Responde en una frase.", 64),
        (long+"What happened first? Answer briefly.", 32),
        (long+"What happened last? Answer briefly.", 32),
    ]
    requests = [{"task":i, "prompt":p, "cap":cap, "reverse":bool(i%2)}
                for i,(p,cap) in enumerate(examples)]
    reference = run("quality", "Qwen3-0.6B-Q8_0.gguf", requests)
    for mode in ("fresh", "prefix"):
        rows = run("flash_server", "dflash-b16.q4", requests, mode)
        for req,ref,row in zip(requests,reference,rows,strict=True):
            assert req["task"]==ref["task"]==row["task"]
            assert ref["input"]==row["input"] and ref["cap"]==req["cap"]
            assert row["paths"]==3 and row["vocab"] and row["context_panel"] and row["mapped_panel"]
            compare(ref["dense"],row)
        assert rows[-1]["input"]>512
        assert (rows[-1]["reused"]>512 if mode=="prefix" else all(not r["reused"] for r in rows))
        print(mode,len(rows),"matching answers,",sum(len(r["ids"]) for r in rows),"identical IDs")
