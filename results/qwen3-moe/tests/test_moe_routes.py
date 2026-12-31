import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_routes


class Routes(unittest.TestCase):
    def test_last_block_only_routes_last_prompt_position(self):
        picks=list(range(8))
        row={"input":4,"ids":[1,2,3],"routes":[[picks]*6 for _ in range(47)]+[[picks]*3]}
        self.assertEqual(moe_routes.decode_hits(row,8),[8]*96)
        for i in (0,47):
            row["routes"][i].pop()
            with self.assertRaises(ValueError):
                moe_routes.decode_hits(row,8)
            row["routes"][i].append(picks)

    def test_hit_requires_residency_before_all_eight_lookups(self):
        # Looking up misses first must not evict hits from the same token.
        rows=[list(range(8)),[8,9,10,11,0,1,2,3],list(range(8))]
        self.assertEqual(moe_routes.hits(rows,1,8),[4,4])
        self.assertEqual(moe_routes.hits(rows,1,12),[4,8])
        self.assertEqual(moe_routes.hits(rows,2,12),[8])
        self.assertEqual(moe_routes.hits(rows[1:],0,8),[0,4])

    def test_rejects_bad_or_incomplete_routing(self):
        for bad in ([1]*8,list(range(7)),[128,*range(7)],[-1,*range(7)]):
            with self.assertRaises(ValueError):
                moe_routes.hits([bad],0,8)
        with self.assertRaises(ValueError):
            moe_routes.hits([list(range(8))],2,8)
