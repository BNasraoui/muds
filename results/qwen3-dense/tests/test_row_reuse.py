import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import numpy as np
from row_reuse import compare, corrections, nearest


class Neighbours(unittest.TestCase):
    def test_scale_independent_code_sharing_and_word_granularity(self):
        q = (np.arange(32)%16).astype("i1")
        codes = np.stack([q,15-q,q+1])
        codes[2,7] -= 1
        w = codes.astype("f4")*np.array([[1.],[3.],[2.]],dtype="f4")
        idx = np.array([1,0,0],"i4")
        stats = compare(w,codes,idx,np.array([-1.,-1.,1.],"f4"))
        np.testing.assert_array_equal(stats["affine_words"],[8,8,7])
        np.testing.assert_array_equal(stats["same_word"],[0,0,0])
        np.testing.assert_array_equal(stats["affine_groups"],[1,1,0])
        header,words = corrections(codes[idx],codes)
        self.assertEqual(words.size,1)
        self.assertEqual(header[2,0]&255,2)
        np.testing.assert_array_equal(words.view("i1"),[0,0,0,-1])

    def test_negation_and_single_bit_changes(self):
        q = np.arange(-16,16,dtype="i1")
        codes = np.stack([q,-q,-q])
        codes[2,9] += 1
        stats = compare(codes.astype("f4"),codes,np.array([1,0,0],"i4"),-np.ones(3,"f4"))
        np.testing.assert_array_equal(stats["same_word"],[8,8,7])
        np.testing.assert_array_equal(stats["same_scalar"],[32,32,31])

    def test_distinct_signed_neighbour_across_tiles(self):
        rng = np.random.default_rng(1070)
        w = rng.standard_normal((515,128),dtype="f4")
        w[514] = -3*w[0]
        idx,cos = nearest(w,tile=256)
        v = w.astype("f8")
        v /= np.linalg.norm(v,axis=1)[:,None]
        s = v@v.T
        np.fill_diagonal(s,0.)
        self.assertEqual(idx[0],514)
        self.assertEqual(idx[514],0)
        np.testing.assert_allclose(cos,s[np.arange(len(w)),idx],atol=2e-6)
        np.testing.assert_allclose(abs(cos),abs(s).max(1),atol=2e-6)


if __name__=="__main__":
    unittest.main()
