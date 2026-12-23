import unittest

import flash_pack
import numpy as np


class Flash(unittest.TestCase):
    def test_q6_draft_head_uses_two_independent_signed_scales(self):
        # The packed target stores one FP16 base, then a signed multiplier
        # per half-block. The draft integer codes use a factor of 16.
        values = np.array([list(range(-32,32))],dtype="i1")
        scales = np.array([[1,-2,3,-4]],dtype="f")
        s,words = flash_pack.head4(values,scales)
        self.assertEqual(s.shape,(1,2,2))
        q = np.stack([(words<<4).view("i1"),(words&240).view("i1")],axis=2)
        decoded = q*s[:,:,:,None]
        expected = (values.reshape(1,4,16)*scales[:,:,None]).reshape(decoded.shape)
        self.assertLessEqual(np.max(abs(expected-decoded)),16)

    def test_signed_nibbles_unpack_without_byte_carry(self):
        a = np.tile(np.arange(-8,8,dtype="f"),(4,2))
        a[:,16:] = a[:,16:][:,::-1]
        scale,packed = flash_pack.nibbles(a)
        self.assertEqual(packed.shape,(4,1,16))
        q = np.concatenate([(packed<<4).view("i1"),(packed&240).view("i1")],axis=2)
        np.testing.assert_array_equal((q*scale[:,:,None]).reshape(a.shape),a)

    def test_reconstruct_by_channel_and_group(self):
        a = np.random.default_rng(10).normal(size=(16,96)).astype("f")
        a[0,:32] = 0
        scales,words = flash_pack.pack(a)
        self.assertEqual(scales.shape,(16,3))
        self.assertEqual(words.shape,(2,16,3,16))
        recovered = words.transpose(1,2,0,3).reshape(16,3,32)*scales.astype("f")[:,:,None]
        self.assertLess(float(np.max(abs(a-recovered.reshape(a.shape)))),.017)

    def test_conditioning_layer_and_feature_order(self):
        self.assertEqual(flash_pack.captures,[1,9,17,25,33])
        self.assertEqual(flash_pack.slots(),[4,20,36,52,68])


if __name__=="__main__":
    unittest.main()
