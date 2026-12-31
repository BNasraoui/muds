import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_graph


class Replay(unittest.TestCase):
    def test_check_all_positions_and_charge_first_capture(self):
        row={"ids":[1,2,3,4,151645],"graph":2,"segments":[27,27,54],
             "compared":4*(26*2064+151936)}
        moe_graph.coverage(row,2,True)
        for invalid in ({"segments":[0,27,81]},{"segments":[27,0,81]},{"compared":0},
                        {"segments":[27,27,53]},{"graph":1}):
            with self.assertRaises(ValueError):
                moe_graph.coverage({**row,**invalid},2,True)
        moe_graph.coverage(dict(row,graph=1,segments=[30,26,52],compared=0),1,False)
