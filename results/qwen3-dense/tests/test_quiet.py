import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import numpy as np
from quiet import fit_order, opportunities


class QuietTests(unittest.TestCase):
    def test_correlated_but_equally_frequent(self):
        # Phase alternates by channel. Marginal zero counts alone cannot
        # distinguish the two sets; the pairings must use joint observations.
        x = np.indices((24, 1024)).sum(axis=0) % 2 == 0
        order = fit_order(x[:16], 4)
        self.assertEqual(opportunities(x[16:], 4)["empty_words"], 0)
        packed = opportunities(x[16:, order], 4)
        self.assertEqual(packed["empty_words"], 0.5)
        self.assertEqual(packed["empty_sectors"], 0.5)
        self.assertEqual(packed["empty_warps"], 0.5)

    def test_scale_boundaries_and_signed_dots(self):
        rng = np.random.default_rng(23)
        x = rng.integers(-127, 128, size=(32, 1024), dtype=np.int32)
        x[rng.random(x.shape) < 0.7] = 0
        for bits in (4, 5, 6, 8):
            group = 16 if bits == 6 else 32
            order = fit_order(x[:20] == 0, bits)
            np.testing.assert_array_equal(np.sort(order), np.arange(x.shape[1]))
            np.testing.assert_array_equal(order // group, np.arange(x.shape[1]) // group)
            w = rng.integers(-32, 32, size=(1024,), dtype=np.int32)
            before = (x[20:] * w).reshape(12, -1, group).sum(-1)
            after = (x[20:, order] * w[order]).reshape(12, -1, group).sum(-1)
            np.testing.assert_array_equal(before, after)


if __name__ == "__main__":
    unittest.main()
