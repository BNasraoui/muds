import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_child
import moe_child_check
import numpy as np


class Slicing(unittest.TestCase):
    def test_report_only_credits_shared_prefix_before_divergence(self):
        parent={"task":"a","input":9,"ids":[7,18,11,151645],"text":"one","eog":True}
        child=dict(parent,ids=[7,16,11,12],text="two",eog=False)
        self.assertEqual(moe_child_check.agreement([parent],[child]),
                         {"exact":0,"common_visible":1,"stop_changes":1,"requests":1})
        self.assertEqual(moe_child_check.agreement([parent],[parent]),
                         {"exact":1,"common_visible":3,"stop_changes":0,"requests":1})

    def test_calibration_and_evaluation_must_be_disjoint(self):
        with self.assertRaisesRegex(ValueError,"overlap"):
            moe_child_check.check_prompts([{"prompt":"Same","task":"a"}],[{"prompt":"Same","task":"b"}])

    def test_selection_keeps_down_columns_paired_with_rows(self):
        # A large down column should win over a more active but weaker one.
        x=np.array([1,0,2,3],dtype=np.float32)
        down=np.array([[10,1,2,3],[5,0,2,1]],dtype=np.float32)
        keep=moe_child.select(x*x,np.ones(4),down,2)
        self.assertEqual(keep.tolist(),[0,3])
        np.testing.assert_array_equal(down[:,keep]@x[keep],down@np.array([1,0,0,3]))

    def test_unseen_uses_weight_prior(self):
        keep=moe_child.select(np.zeros(4),np.array([0,8,1,2]),np.ones((1,4)),2)
        self.assertEqual(keep.tolist(),[1,3])

    def test_mismatched_calibration_rejected(self):
        with self.assertRaises(ValueError):
            moe_child.validate_energy(np.zeros((48,128,769)),[{"input":20,"ids":[12,13]}])

    def test_uneven_final_layer_calibration(self):
        a=np.zeros((48,128,769))
        a[:47,:8,0]=21
        a[47,:8,0]=2
        a[:,:8,1]=1
        moe_child.validate_energy(a,[{"input":20,"ids":[12,13]}])
        a[47,0,0]+=1
        with self.assertRaises(ValueError):
            moe_child.validate_energy(a,[{"input":20,"ids":[12,13]}])
