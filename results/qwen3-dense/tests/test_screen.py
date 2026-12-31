import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import numpy as np
from screen import product_bound


class GateIntervalTests(unittest.TestCase):
    def test_negative_silu_minimum_inside_interval(self):
        # At both endpoints the negative lobe is tiny, but around -1.28
        # its absolute value exceeds 0.27. Endpoint-only tests are unsafe.
        self.assertGreater(product_bound(-18., 0., 1.), .27)
        self.assertLess(product_bound(-18., -15., 1.), 1e-5)

    def test_uncertain_sign_and_scaled_inputs(self):
        rng = np.random.default_rng(1070)
        lo = rng.uniform(-100, 5, 4096)
        hi = lo+rng.uniform(0, 16, 4096)
        up = rng.uniform(.1, 100, 4096)
        upper = product_bound(lo, hi, up)
        for v in np.linspace(lo, hi, 32):
            np.testing.assert_array_less(np.abs(v/(1+np.exp(-v)))*up, upper+1e-30)


if __name__ == "__main__":
    unittest.main()
