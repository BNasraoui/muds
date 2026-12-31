"""Test immediate expert reuse and causal decode-time weight replacement."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="reuse"),__doc__)
