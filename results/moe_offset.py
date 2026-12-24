"""Compare signed and offset-binary AVX2 activation products on grouped prompts."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="offset"),__doc__)
