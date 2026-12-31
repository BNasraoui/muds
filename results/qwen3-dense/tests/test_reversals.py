import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import numpy as np
import reversals


class ReversalTests(unittest.TestCase):
    def test_readout_can_suppress_opposing_direction(self):
        updates = np.array([[[1,10],[1,-10]]],dtype="f8")
        stats = reversals.readout(updates,np.array([1.,.01]),[1,0],
                                  {"answer":np.array([True])})
        self.assertAlmostEqual(stats["answer"],-.99/1.01)
        self.assertEqual(stats["smaller"],[0,1])

    def test_patch_control_restores_entire_layer_span(self):
        d = {"layers":{"coordinates":list(range(32))}}
        report = {"layers":{"top":[{"indices":[34,35]}]}}
        patches = reversals.patch_plans(report,d)
        self.assertEqual(patches["undo_four"]["coords"],[0,1,2,3])
        self.assertEqual(patches["keep_four"]["coords"],[0,1,2,3])
        self.assertEqual(patches["undo_four"]["source"],68)
        self.assertEqual(patches["keep_four"]["source"],72)
        self.assertFalse(set(patches["undo_random"]["coords"]) & set(range(32)))

    def test_concentrated_reversal_can_hide_reinforcement(self):
        updates = np.array([[[1,10],[1,-10]],[[3,0],[1,0]]],dtype="f8")
        parts = reversals.contributions(updates)
        np.testing.assert_allclose(parts.sum(1),[99/101,-.6])
        self.assertEqual(parts[0].argmax(),1)
        np.testing.assert_allclose(reversals.contributions(updates[:,:,:1]).sum(1),[-1,-.6])

    def test_plan_uses_only_fit_and_distinguishes_nonadjacent_layers(self):
        data = np.zeros((3,5,5),"f4")
        data[0,1,3] = .5
        data[1:,0,2] = 1
        split = {"fit":np.arange(3)==0,"natural":np.arange(3)!=0}
        ranked = reversals.summarize(data,split)
        self.assertEqual(ranked["top"][0]["indices"],[1,3])
        plan = reversals.plans(dict.fromkeys(("pair","layers","span","window"),ranked))
        self.assertEqual(plan["layers"],[2,3,6,7])
        self.assertEqual(plan["window"],[2,3,4,5,6,7])
        self.assertEqual(plan["pair"],[1,3])
        self.assertEqual(plan["span"],[1,2,3])

    def test_equal_opposite_writes_can_leave_an_intervening_update(self):
        states = np.array([[[3,4],[4,4],[4,6],[3,6]],
                           [[3,4],[4,4],[4,4],[3,4]]],dtype="f4")
        pairs,spans = reversals.metrics(states)
        np.testing.assert_allclose(pairs[:,0,2],[1,1])
        np.testing.assert_allclose(spans[:,0,2],[1-4/6,1],atol=1e-6)
        self.assertEqual(reversals.exact(states)[0,3],1)

    def test_exact_uses_fp32_bits_and_every_coordinate(self):
        states = np.zeros((2,4,32),dtype="f4")
        states[0,1,-1] = -0.
        states[1,2,5] = np.nextafter(np.float32(0),np.float32(1))
        matches = reversals.exact(states)
        self.assertEqual(matches[0,1],1)
        self.assertEqual(matches[0,2],1)
        self.assertEqual(matches[0,3],2)
        self.assertEqual(matches[1,2],0)


if __name__=="__main__":
    unittest.main()
