import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import calibrate
import numpy as np
import serving


class Calibration(unittest.TestCase):
    def test_fixed_splits_never_send_holdout_to_collector(self):
        path = (Path(__file__).resolve().parent.parent / "cases" / "calibration_cases.json")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "8876b895e9e8f026eaf0a96164759aa70daf504acd3b0d76cb454c59802b22fa")
        groups = json.loads(path.read_bytes())
        dev = calibrate.development()
        self.assertEqual([r["prompt"] for r in dev],groups["fit"]+groups["validation"])
        all_prompts = [r["prompt"] for r in dev+serving.requests()+serving.general_requests()
                       +serving.transfer_requests()]+groups["holdout"]
        self.assertEqual(len(set(all_prompts)),120)

    def test_labels_follow_verified_prefix_not_draft_position(self):
        # Prefill produced 10; the first pass consumed two more IDs.
        # The last, guaranteed target token has no proposal at the cap.
        row = {"input":9,"ids":[10,11,12,13,14],"passes":2,"opening":0,"eog":False}
        self.assertEqual(calibrate.labels(row,[9,11],5),[[11,12,13],[13]])
        row.update(passes=3)
        self.assertEqual(calibrate.labels(row,[9,11],5),[[11,12,13],[13]])
        with self.assertRaises(ValueError):
            calibrate.labels(row,[10,11],5)

    def test_natural_stop_has_no_labels_beyond_end(self):
        row = {"input":15,"ids":[40,41,151645],"passes":2,"opening":0,"eog":True}
        self.assertEqual(calibrate.labels(row,[15,16],128),[[41,151645],[151645]])
        with self.assertRaises(ValueError):
            calibrate.labels(row,[15],128)

    def test_gradient_includes_shrinkage_and_depth_weight(self):
        features = np.array([[[1.,2.],[2.,-1.]],[[.5,1.],[1.,.5]]])
        weights = np.array([1.,.4])
        offset = np.array([.1,-.2])
        def loss(d):
            return calibrate.objective(d,features,weights,2.)
        _,grad = loss(offset)
        for j,h in enumerate(np.eye(2)*1e-5):
            self.assertAlmostEqual(grad[j],(loss(offset+h)[0]-loss(offset-h)[0])/2e-5,places=6)
        self.assertLess(loss(offset-.01*grad)[0],loss(offset)[0])

    def test_scoring_counts_only_unbroken_prefixes(self):
        # A correct third token cannot rescue a miss at position two.
        metrics = calibrate.metrics(np.array([0,4,0,1,0]),np.array([0,1,2,0,1]))
        self.assertEqual(metrics,{"starts":2,"first":1,"top4":2,"matched":1})

    def test_compact_replay_rejects_impossible_and_truncated_prefixes(self):
        ranks = np.array([[0,0,1,2,0],[1,0,2,3,3]],dtype=np.uint8)
        self.assertEqual(calibrate.trace_metrics(ranks,[3,2])[0]["matched"],2)
        with self.assertRaises(ValueError):
            calibrate.trace_metrics(ranks,[3,1])
        ranks[0,0] = 33
        with self.assertRaises(ValueError):
            calibrate.trace_metrics(ranks,[3,2])

    def test_export_changes_only_output_norm_on_a_new_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            src,dst = Path(folder)/"original",Path(folder)/"new"
            prefix = b"DFQ4B16\n"+bytes(4096*4)
            norm = np.arange(4096,dtype="<f4")
            original = prefix+norm.tobytes()+b"all other layers"
            src.write_bytes(original)
            with self.assertRaises(ValueError):
                calibrate.export(src,dst,np.full(4096,np.nan))
            self.assertFalse(dst.exists())
            calibrate.export(src,dst,np.full(4096,1.25))
            self.assertEqual(dst.read_bytes(),prefix+(norm*1.25).tobytes()+b"all other layers")
            self.assertEqual(src.read_bytes(),original)
            with self.assertRaises(FileExistsError):
                calibrate.export(src,src,np.ones(4096))
