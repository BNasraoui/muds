import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_partition as study


class Partition(unittest.TestCase):
    def test_global_cold_list_and_extra_pairs_keep_original_cache_intact(self):
        row={"input":1,"routes":[[list(range(8)),list(range(8,16))]]*48}
        frozen=[list(range(14)) for _ in range(26)]
        plan=study.plan([row],frozen,160)
        self.assertEqual(len(plan["cold"]),160)
        self.assertTrue(all(l>=26 and i>=16 for l,i in plan["cold"]))
        self.assertEqual(len({tuple(x) for x in plan["cold"]}),160)
        for bank in plan["pairs"]:
            self.assertEqual(bank[:14],list(range(14)))
            self.assertEqual(len(set(bank)),24)
        with self.assertRaises(ValueError):
            study.plan([row],frozen,2817)

    def test_migrated_slots_fit_in_existing_bytes_after_q3_padding_and_q5(self):
        for removed in (0,8,32,64,96,128):
            pairs,downs=study.capacities(removed)
            self.assertTrue(14<=pairs<=124 and 3<=downs<=125)
            added=(pairs-14)*26*2*768*896+(downs-3)*2048*(3*528+23*432)
            freed=22*removed*(2*768*880+2048*432)
            self.assertLessEqual(added,freed)
            self.assertLess(freed-added,26*2*768*896+2048*(3*528+23*432))

    def test_prompt_slots_never_learn_from_the_answer(self):
        cold=list(range(8))
        prompt=list(range(8,16))
        profile=[list(range(16,128))+cold+prompt]*48
        row={"input":3,"routes":[[prompt]*3+[cold,prompt]]*47+[[prompt,cold,prompt]]}
        result=study.work(row,profile,0)
        self.assertEqual(result["prefix_bytes"],26*12*768*880*2+13*2048*(3*528+23*432))
        self.assertEqual(result["tail_bytes"],0)
        self.assertEqual(result["tail_upload"],0)
        self.assertEqual(study.work(row,profile,16)["tail_upload"],22*8*(2*768*880+2048*432))

    def test_tail_cold_loads_count_once_per_expert_per_prompt(self):
        g=list(range(8))
        profile=[list(range(127,-1,-1))]*48
        result=study.work({"input":4,"routes":[[g]*6]*47+[[g]*3]},profile,8)
        self.assertEqual(result["tail_contacts"],44)
        self.assertEqual(result["tail_bytes"],result["tail_upload"]*2)
