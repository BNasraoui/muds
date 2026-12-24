"""Compare staged expert downs and eight-row gates with the offset policy."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="warp"),__doc__)
