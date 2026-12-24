import unittest

import moe_width


class Width(unittest.TestCase):
    def test_cost_per_scored_input_and_disagreement(self):
        row={"width":4,"task":"note","input":104,"prefix":40,
             "choices":[12]*64,"wall_ns":720_000_000,"graphs":416,
             "host_ns":310_000_000,"tail_ns":245_000_000,"rest_ns":160_000_000}
        ref=dict(row,width=1,graphs=1664,choices=[11]+[12]*63)
        self.assertEqual(moe_width.compare(row,ref),(11.25,1))
        for bad in ({"graphs":415},{"prefix":39},{"choices":[12]*63},
                    {"wall_ns":700_000_000},{"width":3}):
            with self.assertRaises(ValueError):
                moe_width.compare({**row,**bad},ref)
