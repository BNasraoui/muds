import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_cuda


class Trace(unittest.TestCase):
    def test_trace_charge_is_one_token_not_one_logit_row(self):
        text="MICRO_CUDA 2 tail launch 1166 0 700000\nMICRO_CUDA 2 tail d2h 2 8 5000"
        self.assertEqual(moe_cuda.parse_trace(text,2,True)["tail","d2h"],(2,8,5000))
        for wrong in (text.replace("2 8","2 1215488"),text.replace("2 tail","1 tail"),
                      text.replace("2 8","1 8"),text+"\n"+text):
            with self.assertRaises(ValueError):
                moe_cuda.parse_trace(wrong,2,True)

    def test_trace_must_cover_the_whole_reference_path(self):
        with self.assertRaises(ValueError):
            moe_cuda.parse_trace("MICRO_CUDA 174 sample stream 870 0 60000",174,False)

    def test_kernel_samples_cover_every_launch_in_sampled_tails(self):
        text="MICRO_KERNEL 10 5810 76543210 48x1x1 matvec"
        self.assertEqual(moe_cuda.kernel_totals(text,174,581),{"matvec":76543210})
        with self.assertRaises(ValueError):
            moe_cuda.kernel_totals(text,174,583)
