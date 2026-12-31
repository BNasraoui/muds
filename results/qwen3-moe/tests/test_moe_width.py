import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_width


class Width(unittest.TestCase):
    def test_fused_groups_cover_all_22_gpu_moe_layers(self):
        for width in (4,8,16,32,64):
            row={"width":width,"slice":3,"sliced":307*64,"submissions":263*(64//width),
                 "fused":22*(64//width),"routed":0}
            moe_width.check_packed(row,fused=True)
            moe_width.check_fused(row)
            with self.assertRaises(ValueError):
                moe_width.check_fused({**row,"fused":21*(64//width)})

    def test_routed_groups_use_all_three_products_per_layer(self):
        for width in (4,8,16,32,64):
            row={"width":width,"routed":66*16}
            moe_width.check_routed(row)
            with self.assertRaises(ValueError):
                moe_width.check_routed({**row,"routed":44*16})

    def test_multi_projection_coverage_excludes_two_q5_values(self):
        row={"width":16,"multi":(48*4-2+1)*4}
        moe_width.check_multi(row)
        for bad in ({"width":2},{"multi":row["multi"]+8},{"multi":0}):
            with self.assertRaises(ValueError):
                moe_width.check_multi({**row,**bad})

    def test_packed_submissions_cover_every_row_and_group_of_four(self):
        row={"width":16,"task":"note","slice":3,"sliced":307*64,
             "submissions":241*4+66*16}
        moe_width.check_packed(row)
        for bad in ({"submissions":307*64},{"sliced":307*64-1},{"width":8}):
            with self.assertRaises(ValueError):
                moe_width.check_packed({**row,**bad})

    def test_partial_projection_coverage_is_not_an_intervention(self):
        row={"width":16,"task":"note","slice":2,"sliced":48*64*5-1}
        with self.assertRaisesRegex(ValueError,"coverage"):
            moe_width.check_slice(row,"note",16,2)
        moe_width.check_slice(dict(row,sliced=48*64*5),"note",16,2)

    def test_perfect_blocks_still_pay_for_last_partial_request(self):
        # A two-input round can cover both positions in the first request.
        # Its spare capacity at the second request cannot be shared.
        costs={1:18,2:10,4:8}
        self.assertEqual(moe_width.ideal_cost([2,1,0],costs),38)
        self.assertEqual(moe_width.ideal_cost([3],costs),32)
        self.assertEqual(moe_width.ideal_cost([4],costs),32)

    def test_state_drift_even_when_greedy_ids_match(self):
        row={"width":2,"kv_changed":[0]*96}
        row["kv_changed"][49]=63
        row["kv_changed"][46]=64
        self.assertEqual(moe_width.first_changed(row),(46,1))
        with self.assertRaises(ValueError):
            moe_width.first_changed(dict(row,width=1))
        with self.assertRaises(ValueError):
            moe_width.first_changed(dict(row,kv_changed=[0]*95))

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
