"""Compare GPU Q4_K down projections with the one-warp gate control."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="tail"),__doc__)
