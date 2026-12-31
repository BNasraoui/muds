import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import joint
import numpy as np


class JointTests(unittest.TestCase):
    def test_group_quiet_channels_and_use_live_weights(self):
        rng = np.random.default_rng(59)
        q = rng.integers(-16,16,(512,64),dtype="i1")
        x = rng.integers(1,100,(75,64),dtype="i1")
        x[:,::4] = 0
        q[:,1::4] %= 2
        p = joint.fit(q,x,np.arange(64))
        np.testing.assert_array_equal(np.sort(p.reshape(-1,32)).ravel(),np.arange(64))
        pairs = p.reshape(2,4,8)[:,:2]
        for b in pairs:
            self.assertTrue(any(np.all(row%4==0) for row in b))
            self.assertTrue(any(np.all(row%4==1) for row in b))

    def test_count_overlap_once_and_restore_rare_exceptions(self):
        q = np.zeros((32,32),dtype="i1")
        q[:,0] = np.arange(32)%2
        x = np.zeros((4,32),dtype="i1")
        x[1,0] = 5
        x[2,9] = -3
        x[3,0:16] = 2
        r = joint.measure(q,x,np.arange(32))
        self.assertEqual(r["skipped_pairs"],4)
        self.assertEqual(r["words"],4*4*32+2*(2+1)+2*(1+1))
        self.assertEqual(r["skip_only_words"],4*4*32+4*2*32)
        self.assertEqual(r["share_only_words"],4*(4*32+5))


if __name__=="__main__":
    unittest.main()
