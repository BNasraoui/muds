"""Compare AVX2 Q4_K down row sharing with the pinned CPU dot."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="cpu_q4"),__doc__)
