"""Compare router-ordered CPU summation before transfer with a full upload."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="merge"),__doc__)
