"""Share Q8_1 activation words and scales across Q3_K projection rows on Pascal."""
from functools import partial

import moe_cuda
import moe_gate

if __name__=="__main__":
    moe_cuda.main(partial(moe_gate.evaluate,field="cta"),__doc__)
