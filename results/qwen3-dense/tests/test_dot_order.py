import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import dot_order
import numpy as np
from subdots import census


class OrderTests(unittest.TestCase):
    def test_group_interleaved_redundant_columns(self):
        rng = np.random.default_rng(191)
        for width in (4,8):
            q = np.tile(rng.integers(-16,16,(512,4),dtype="i1"),(1,16))
            before = census(q,width)
            order = dot_order.search(q,width,32,896)
            after = census(np.ascontiguousarray(q[:,order]),width)
            self.assertGreater(after["global"],before["global"]+before["terms"]//3)

    def test_per_scale_dot_is_exact_including_halves_and_signs(self):
        rng = np.random.default_rng(260)
        q = rng.integers(-32,32,(257,64),dtype="i1")
        x = rng.integers(-127,128,64,dtype="i4")
        for span in (16,32):
            for width,affine in ((4,False),(4,True),(8,False)):
                order = dot_order.search(q,width,span,128,affine)
                np.testing.assert_array_equal(np.sort(order),np.arange(len(x)))
                np.testing.assert_array_equal(order//span,np.arange(len(x))//span)
                moved = np.ascontiguousarray(q[:,order])
                np.testing.assert_array_equal((q*x).reshape(len(q),-1,span).sum(2),
                                              (moved*x[order]).reshape(len(q),-1,span).sum(2))
                self.assertGreaterEqual(census(moved,width,affine)["global"],
                                        census(q,width,affine)["global"])

    def test_frozen_table_reconstructs_original_columns(self):
        rng = np.random.default_rng(319)
        q = rng.integers(-16,16,(384,96),dtype="i1")
        q[64:,:8] = q[:320,:8]%2
        tables = dict(dot_order.layouts(q))
        self.assertEqual(set(tables),{"identity","random","learned"})
        for book in tables.values():
            order = book["coordinates"].astype(int).reshape(-1,32)+np.arange(3)[:,None]*32
            ids = book["base"][None,:,None]+book["index"].reshape(len(q),3,4)
            actual = book["data"][ids].reshape(q.shape)[:,np.argsort(order.ravel())]
            np.testing.assert_array_equal(actual,q)
        self.assertLessEqual(len(tables["learned"]["data"]),len(tables["identity"]["data"]))

    def test_four_costs_match_scalar_sets_and_bound_every_partition(self):
        rng = np.random.default_rng(490)
        for bits in (4,5):
            q = rng.integers(0,1<<bits,(96,8),dtype="i1")-(16 if bits==5 else 0)
            q[20:40] = q[:20]
            q[40:60] = (15 if bits==4 else -1)-q[:20]
            groups,costs = dot_order.all_fours(q,bits)
            self.assertEqual(len(groups),70)
            for g,(raw,affine) in zip(groups,costs,strict=True):
                v = q[:,g].astype(int)
                centered = v-v[:,:1]
                self.assertEqual(raw,len(set(map(tuple,v))))
                self.assertEqual(affine,len({min(tuple(x),tuple(-x)) for x in centered}))
            bound = dot_order.lower_bound(groups,costs)
            optimum = (costs+costs[::-1]).min(0)
            self.assertTrue((bound<=optimum).all())

    def test_down_rebuilds_both_halves_of_q5(self):
        rng = np.random.default_rng(198)
        q = rng.integers(-16,16,(192,64),dtype="i1")
        q[:160,::2] = 0
        plan = dot_order.down_plan(q,dot_order.search(q,4,32,128))
        ref = plan["refs"]
        ids = np.stack([(ref>>(12*j))&4095 for j in range(4)],axis=2).astype(int)
        first = plan["words"][plan["starts"][:,:4,None].transpose(0,2,1)+ids].reshape(2,len(q),16)
        low = plan["low"].view("u1").reshape(2,len(q),8)
        nibbles = np.concatenate((low&15,low>>4),axis=2)
        signs = (plan["signs"][:,:,None]>>np.arange(16))&1
        restored = np.concatenate((first,nibbles-16*signs),axis=2)
        order = plan["order"].astype(int)+np.array([[0],[32]])
        np.testing.assert_array_equal(restored.transpose(1,0,2),q[:,order])


if __name__=="__main__":
    unittest.main()
