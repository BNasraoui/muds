"""Test the single-warp attention projections and vocabulary head."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="dense"),__doc__)
