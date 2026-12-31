import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import numpy as np
from subdots import census, dictionary, packed_pairs


class SubdotTests(unittest.TestCase):
    def test_same_codes_at_different_offsets_do_not_share(self):
        a = [1,2,3,4]
        b = [-2,3,7,8]
        x = np.array([a+b,b+a,a+b,a+a],dtype="i1")
        four = census(x,4)
        self.assertEqual(four["terms"],8)
        self.assertEqual(four["global"],4)
        self.assertEqual(four["tile2"],1)
        self.assertEqual(four["top1"],5)
        self.assertEqual(census(x,8)["global"],1)

    def test_sign_offset_and_constant(self):
        a = np.array([1,2,-4,3],dtype="i1")
        x = np.stack([a,5-a,2+a,np.zeros_like(a),np.full_like(a,3)])
        self.assertEqual(census(x,4)["global"],0)
        folded = census(x,4,affine=True)
        self.assertEqual(folded["global"],3)
        self.assertEqual(folded["constant"],2)
        self.assertEqual(folded["tile2"],1)

    def test_zero_and_tails(self):
        x = np.zeros((131,16),dtype="i1")
        for width in (4,8):
            d = census(x,width)
            self.assertEqual(d["tile128"],129*16//width)
            self.assertEqual(d["zero"],d["terms"])
            self.assertEqual(d["top32"],d["terms"])

    def test_lookup_preserves_order_and_never_crosses_scales(self):
        rng = np.random.default_rng(1070)
        x = rng.integers(-16,16,size=(96,64),dtype="i1")
        x[32:64] = x[:32]
        x[64:,32:] = x[:32,32:]
        for width in (4,8,16,32):
            book = dictionary(x,width)
            b = book["base"]
            codes = book["index"].reshape(len(x),2,-1)
            indices = b[None,:,None]+codes
            np.testing.assert_array_equal(book["data"][indices].reshape(x.shape),x)
            expected = sum(len(np.unique(y)) for y in x.view(f"V{width}").T)
            self.assertEqual(book["unique"],expected)

    def test_nibbles_pair_operands_sixteen_channels_apart(self):
        x = np.arange(64,dtype="i1").reshape(1,64)
        pairs = packed_pairs(x).reshape(-1,8)
        np.testing.assert_array_equal(pairs[:,0],[0,4,8,12,32,36,40,44])
        np.testing.assert_array_equal(pairs[:,4:],pairs[:,:4]+16)


if __name__=="__main__":
    unittest.main()
