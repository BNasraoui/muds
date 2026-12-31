"""Test three-input tails in CPU expert batches with fresh greedy responses."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="trio"),__doc__)
