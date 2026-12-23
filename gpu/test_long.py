"""Exercise interactive limits, including a prompt past the first 1,024 positions."""
import os
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]


def warm(lines,*args):
    return subprocess.run(["./ask","--warm",*args],cwd=root,
                          env=dict(os.environ,SIZE="0.6B",SPEC="0"),
                          input="\n".join(lines)+"\n",capture_output=True,text=True,check=True)


if __name__=="__main__":
    question = "Write a three minute song about laundry."
    clipped = warm([question,question],"1")
    assert clipped.stderr.count("output limit of 1 token")==2,clipped.stderr
    assert len(clipped.stdout.splitlines())==2
    # Compare a suffix edit after position 1,024 with fresh execution;
    # the model's factual accuracy on a repetitive prompt is immaterial.
    prefix = " cat"*1234+" Answer in one word: what is the capital of "
    edited = prefix+"France?"
    result = warm([" cat"*2100,prefix+"Germany?",edited],"8")
    assert result.stderr.count("2048-token context")==1,result.stderr
    fresh = warm([edited],"8")
    assert fresh.stdout.strip() and result.stdout.endswith(fresh.stdout),result
    automatic = warm(["Say hello."])
    assert automatic.stdout.strip() and "reached the" not in automatic.stderr,automatic
    print("Explicit cap, cached truncation, oversized input, long KV and natural stop passed")
