"""Test staged Q3_K inputs with Q4_K attention outputs and optional Q6_K vocabulary."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="stage"),__doc__)
