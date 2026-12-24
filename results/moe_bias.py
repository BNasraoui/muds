"""Compare precomputed Q8_K pair corrections in prompt and decode."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="bias"),__doc__)
