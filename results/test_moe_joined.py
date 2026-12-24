import unittest

import moe_joined


class Joined(unittest.TestCase):
    def test_capacity_charges_padding_and_q5(self):
        h={"joined_slots":24,"split_slots":12,"extra_down":9,"map":"folder/plan352.json",
           "result_mib":3,"planes":5,"gpu_free_ready":64<<20}
        log="MICRO_JOINED 352 cold, 671088640 host bytes, 24 slots\n"
        self.assertEqual(moe_joined.layout(h,log),24)
        for invalid in (log.replace("671088640","335544320"),log*2,log.replace("352","350")):
            with self.assertRaises(ValueError):
                moe_joined.layout(h,invalid)

    def test_must_return_one_down_per_pair(self):
        row={"decode_hot":16,"split_hot":32,"uploads":1,"down_uploads":1,"early_hits":8,
             "pair_changes":2,"down_changes":2,"predicted":4,"launches":2,
             "down_prompt":{"hot":8,"predicted":4},"down_decode":{"hot":8,"predicted":2,"launches":2}}
        moe_joined.pairing(row)
        for bad in ({"decode_hot":14},{"early_hits":6},{"down_changes":1},{"predicted":2}):
            with self.assertRaises(ValueError):
                moe_joined.pairing({**row,**bad})
