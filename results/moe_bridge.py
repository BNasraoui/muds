"""Test pinned, stream-ordered handoffs with the same routed CPU reduction."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="bridge"),__doc__)
