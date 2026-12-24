import unittest

import moe_planes


class PlaneTrial(unittest.TestCase):
    def test_reject_control_substitution_and_reduced_reserve(self):
        header={"planes":5,"result_mib":3,"gpu_free_ready":64<<20}
        moe_planes.check_layout(header,1)
        with self.assertRaisesRegex(ValueError,"layout"):
            moe_planes.check_layout(header,0)
        with self.assertRaisesRegex(ValueError,"reserve"):
            moe_planes.check_layout(dict(header,gpu_free_ready=(64<<20)-1),1)

    def test_transfer_rejects_even_one_changed_admission(self):
        base={"groups":[0,1],"down_decode":{"hot":3},"pair_changes":1,
              "down_changes":1,"predicted":6}
        with self.assertRaisesRegex(ValueError,"schedule"):
            moe_planes.same_work([base],[dict(base,down_changes=0)])
