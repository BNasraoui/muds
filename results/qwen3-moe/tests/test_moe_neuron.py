import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_neuron


class Neuron(unittest.TestCase):
    def test_rejected_candidates_pay_for_both_passes(self):
        # Two rounds at depth two: one bonus, one immediate rejection.
        draft={"rounds":2,"proposed":4,"accepted":2,"verified":6,"total":1664,"hot":32,
               "down":832,"pruned_rows":768,"draft_ns":40,"verify_ns":55}
        row={"ids":[2,3,4,5,6],"neuron_depth":2,"draft":draft,"input":32,"decode_ns":100,
             "split_total":38*416,"decode_total":6*416,"split_checked":0,
             "down_prompt":{"total":32*208,"checked":0},"down_decode":{"total":6*208,"checked":0}}
        moe_neuron.coverage(row,2,False)
        for bad in ({"accepted":3},{"verified":5},{"total":0},{"down":0},{"hot":1664},
                    {"pruned_rows":384},{"draft_ns":50}):
            with self.assertRaises(ValueError):
                moe_neuron.coverage(dict(row,draft=dict(draft,**bad)),2,False)
        with self.assertRaises(ValueError):
            moe_neuron.coverage(row,2,True)
        serial=dict(row,decode_total=416*4,split_total=416*36,down_decode={"total":4*208,"checked":0},
                    draft=dict(draft,verified=4))
        moe_neuron.coverage(serial,2,False,serial=True)
        with self.assertRaises(ValueError):
            moe_neuron.coverage(row,2,False,serial=True)
