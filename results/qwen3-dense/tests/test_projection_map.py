import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import numpy as np
from projection_map import ff_screen, fractions, interval, vocab_screen
from tail_floor import min_tail


class MapTests(unittest.TestCase):
    def test_best_tail_uses_magnitude_and_allows_per_row_choices(self):
        a = np.array([[1.,-3.,4.],[-6.,2.,-1.]])
        self.assertAlmostEqual(min_tail(a,1),np.sqrt(5/41))
        self.assertAlmostEqual(min_tail(a,2),np.sqrt(1/41))
    def test_each_row_gets_one_vote(self):
        w = np.array([[1.,0.,0.],[0.,500.,0.],[2.,0.,0.]])
        np.testing.assert_allclose(fractions(w), [2/3,1/3,0])

    def test_tail_keeps_cancellation(self):
        w = np.array([[1., 1., -1.], [-50., 1., 0.]])
        x = np.array([[1., -1., 0.], [2., 0., 5.]])
        center, radius = interval(x,w,[0])
        self.assertTrue(np.all(np.abs(x@w.T-center) <= radius))
        self.assertTrue(np.all(radius < 10))

    def test_gate_requires_zero_byte_and_actual_margin(self):
        w = np.array([[-25.,0.],[-25.,30.],[1.,0.]])
        x = np.array([[1.,1.]])
        u = np.ones_like(w)
        peak = np.ones((1,3))
        np.testing.assert_array_equal(ff_screen(x,w,u,[0],peak), [[True,False,False]])

    def test_strict_top_one_with_tie(self):
        w = np.array([[1.,0.],[0.,1.],[0.,0.]])
        x = np.array([[1.,1.]])
        self.assertEqual(vocab_screen(x,w,[0],np.array([1.])).tolist(), [1])


if __name__ == "__main__":
    unittest.main()
