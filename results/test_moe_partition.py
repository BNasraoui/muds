import unittest

import moe_partition as study


class Partition(unittest.TestCase):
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
