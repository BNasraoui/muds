import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_budget


class Budget(unittest.TestCase):
    def test_caps_and_eos_have_different_visible_counts(self):
        row={"interval_ns":50_000_000,"prefill_ns":15_000_000,"decode_ns":34_000_000,
             "ids":[2,3,151645],"eog":True,"decode_total":832,"decode_hot":232,
             "down_decode":{"total":416,"hot":16}}
        capped=dict(row,ids=[1,2,3],eog=False)
        stats=moe_budget.report([row,capped],50)
        self.assertEqual(stats["visible"],5)
        self.assertEqual(stats["steps"],4)
        self.assertEqual(stats["decode_budget_ms"],17)
        self.assertEqual(stats["min_host_bytes"],300*768*880+200*2048*432+16*2048*96)
        self.assertEqual(stats["max_host_bytes"],300*768*880+200*2048*432+24*2048*96)
        self.assertAlmostEqual(stats["tps"],50)
        with self.assertRaises(ValueError):
            moe_budget.report([dict(row,decode_hot=900)],60)
