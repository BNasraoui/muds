import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import consumers
import numpy as np


class ConsumerTests(unittest.TestCase):
    def test_packed_equality_is_stricter_than_zero_gain_or_byte_equality(self):
        # A zero gain still participates in RMS. Modifying that channel
        # can leave every byte identical yet change all nonempty scales.
        before = np.ones((2,2,32),"f4")
        after = before.copy()
        after[0,0,0] = 100
        after[1,0,0] = -1
        gain = np.ones((2,32),"f4")
        gain[0,0] = 0
        a,b = [consumers.pack_reference(x,gain) for x in (before,after)]
        np.testing.assert_array_equal(a["q"],b["q"])
        self.assertFalse(np.any(a["scale"][0]==b["scale"][0]))
        np.testing.assert_array_equal(a[1],b[1])

    def test_needed_queries_distinguish_cache_and_verification(self):
        self.assertEqual(consumers.needed(64,False,False),0)
        self.assertEqual(consumers.needed(64,True,False),1)
        self.assertEqual(consumers.needed(7,True,True),7)
        self.assertEqual(consumers.needed(1,True,False),1)

    def test_prefill_cost_counts_real_consumers_not_padding(self):
        self.assertEqual(consumers.query_macs(64,False,False),64*4096**2)
        self.assertEqual(consumers.query_macs(64,True,False),63*4096**2)
        self.assertEqual(consumers.query_macs(5,True,True),0)


if __name__=="__main__":
    unittest.main()
