"""Run the warm CLI through a terminal, not just a pipe."""
import os
from pathlib import Path

import pexpect


def check(args):
    child = pexpect.spawn("./ask",args,cwd=str(Path(__file__).resolve().parents[1]),
                          env=dict(os.environ,SIZE="0.6B",SPEC="0"),encoding="utf-8",timeout=15)
    try:
        child.expect_exact("Micro> ")
        child.expect_exact("You> ")
        assert child.before.strip(), "Missing first answer"
        child.sendline("Say hello.")
        child.expect_exact("Micro> ")
        child.expect_exact("You> ")
        assert child.before.strip(), "Missing second answer"
        child.sendeof()
        child.expect(pexpect.EOF)
    finally:
        child.close(force=True)
    assert child.exitstatus==0


def interrupt():
    child = pexpect.spawn("./ask",["--warm"],cwd=str(Path(__file__).resolve().parents[1]),
                          env=dict(os.environ,SIZE="0.6B",SPEC="0"),encoding="utf-8",timeout=15)
    try:
        child.expect_exact("You> ")
        child.sendline("Count from one to one thousand.")
        child.expect_exact("Micro> ")
        child.sendintr()
        child.expect_exact("Answer cancelled")
        child.expect_exact("You> ")
        child.sendline("Say hello.")
        child.expect_exact("Micro> ")
        child.expect_exact("You> ")
        assert child.before.strip()
        child.sendeof()
        child.expect(pexpect.EOF)
    finally:
        child.close(force=True)
    assert child.exitstatus==0


if __name__=="__main__":
    check(["--warm","Say hello."])
    check(["Say hello.","--warm","8"])
    interrupt()
