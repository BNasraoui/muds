import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_dispatch as dispatch
import moe_tune as tune


class Dispatch(unittest.TestCase):
    def test_elastic_upload_limits_are_separate_and_causal(self):
        p=tune.replace(tune.BASE,reuse=3,gpu_greedy=True)
        row={"reuse":3,"ids":[1,2,151645],"input":41,"early_hits":900,
             "uploads":104,"down_uploads":78,"split_hot":2000,"decode_hot":100,
             "pair_changes":16,"down_changes":10}
        tune.reuse_coverage(p,row,2)
        tune.reuse_coverage(p,row,3)
        for mistake in ({"pair_changes":17,"down_changes":0},{"down_changes":11,"pair_changes":0}):
            with self.assertRaises(ValueError):
                tune.reuse_coverage(p,{**row,**mistake},2)
        with self.assertRaises(ValueError):
            tune.reuse_coverage(p,row)

    def test_request_slot_refresh_accounts_for_uploads_and_prefill_work(self):
        policy=tune.replace(tune.BASE,gpu_greedy=True,gate=2,tail=2,reuse=3)
        self.assertIn(policy,tune.neighbors(tune.replace(policy,reuse=0),8,4))
        row={"reuse":3,"ids":[1,2,151645],"input":41,"early_hits":900,
             "uploads":104,"down_uploads":78,"split_hot":2000,"decode_hot":100,
             "pair_changes":8,"down_changes":8}
        tune.reuse_coverage(policy,row)
        for mistake in ({"early_hits":623},{"early_hits":1902},{"pair_changes":9},
                        {"down_changes":-1},{"reuse":0},{"uploads":0}):
            with self.assertRaises(ValueError):
                tune.reuse_coverage(policy,{**row,**mistake})
        with self.assertRaises(ValueError):
            tune.reuse_coverage(tune.replace(policy,reuse=1),dict(row,reuse=1))

    def test_transfer_freezes_best_prefetch_and_its_matched_control(self):
        values=[5,4,3,2,9,7,8]
        rows=[{"interval_ns":n} for n in values for _ in range(6)]
        self.assertEqual(dispatch.transfer_order(rows),
                         [(0,False),(2,False),(2,True),(2,True),(2,False),(0,False)])
        with self.assertRaises(ValueError):
            dispatch.transfer_order(rows[:-1])

    def test_counts_are_tied_to_threshold_and_generated_steps(self):
        row={"input":41,"ids":[1,2,151645],"minimum":2,"prefetch":True,
             "groups":[10,11,16,15,0,0,0,0,0],"launches":31,"decode_total":832,
             "decode_hot":154,"uploads":82,"predicted":50,
             "split_total":43*416,"split_hot":7000,"split_checked":0}
        dispatch.coverage(row,2,True,False)
        for bad in ({"groups":[52]*9},{"minimum":1},{"launches":30},{"decode_hot":156},
                    {"uploads":105},{"predicted":155},{"split_checked":768},{"decode_total":416},
                    {"split_hot":154},{"split_hot":155}):
            with self.assertRaises(ValueError):
                dispatch.coverage(dict(row,**bad),2,True,False)
        with self.assertRaises(ValueError):
            dispatch.coverage(row,2,True,True)
        dispatch.coverage(dict(row,split_checked=43*416*768),2,True,True)
        dispatch.coverage(dict(row,minimum=4,launches=0,decode_hot=0,predicted=0),4,True,False)
        with self.assertRaises(ValueError):
            dispatch.coverage(dict(row,prefetch=False),2,False,False)

    def test_intervals_cannot_hide_a_request_gap(self):
        rows=[{"elapsed_ns":14,"interval_ns":20},{"elapsed_ns":16,"interval_ns":22}]
        dispatch.intervals(42,rows)
        for wall in (41,43):
            with self.assertRaises(ValueError):
                dispatch.intervals(wall,rows)
        with self.assertRaises(ValueError):
            dispatch.intervals(42,[dict(rows[0],interval_ns=27),dict(rows[1],interval_ns=15)])
