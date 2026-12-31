import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_working_set as ws


class WorkingSet(unittest.TestCase):
    def test_layer_cost_uses_joint_hit_distribution_not_average(self):
        # The two-miss burst cannot overlap with the fully resident layer.
        rank=list(range(16))
        a=ws.bank([], [rank[:8],rank[2:10]],rank,8,8)
        b=ws.bank([], [rank[1:9],rank[1:9]],rank,8,8)
        self.assertEqual(a["decode_misses"],b["decode_misses"])
        costs=[500,400,300,250,200,165,140,100,90]
        self.assertEqual(ws.layer_time(a,costs),230)
        self.assertEqual(ws.layer_time(b,costs),200)

    def test_admission_cannot_erase_the_first_miss(self):
        report=ws.bank([[1]],[[2],[2],[1]],list(range(3)),fixed=0,capacity=2)
        self.assertEqual(report["decode_misses"],1)
        self.assertEqual(report["prompt_loads"],1)
        self.assertEqual(report["decode_loads"],1)
        self.assertEqual(report["contacts"],1)

    def test_permanent_weights_survive_and_compulsory_traffic_is_distinct(self):
        report=ws.bank([[0,2],[0,2]],[[0,2],[0,2]],list(range(3)),fixed=2,capacity=2)
        self.assertEqual(report["compulsory"],1)
        self.assertEqual(report["prompt_unique"],1)
        self.assertEqual(report["prompt_misses"],2)
        self.assertEqual(report["decode_misses"],2)
        self.assertEqual(report["decode_loads"],0)

    def test_never_counts_unseen_experts_as_uploads(self):
        report=ws.bank([[0]],[[0],[0]],list(range(4)),fixed=1,capacity=4)
        self.assertEqual(report["prompt_loads"]+report["decode_loads"],0)

    def test_final_layer_only_runs_for_last_prompt_token(self):
        route=list(range(8))
        row={"input":3,"ids":[1,2],"routes":[[route]*4]*47+[[route]*2]}
        stats=ws.simulate(row,[list(range(128))]*48,0,65)
        self.assertEqual(stats["prompt_misses"],(47*3+1)*8)
        self.assertEqual(stats["decode_misses"],0)
        self.assertEqual(stats["prompt_loads_bytes"],8*(48*2236416+3*196608))
