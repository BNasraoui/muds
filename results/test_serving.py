import hashlib
import json
import unittest

import serving


class Serving(unittest.TestCase):
    def test_frozen_workload(self):
        raw = json.dumps(serving.requests(),indent=2,ensure_ascii=False)+"\n"
        self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(),
                         "8334b647b943476b48f6851cecd9108f6d9e2feac91a2cd219f3424336b26b20")
        self.assertEqual(len(serving.requests()),12)
        self.assertEqual(len({r["task"] for r in serving.requests()}),12)

    def test_exact_comparison_checks_order_and_stops(self):
        request = {"task":"a","cap":3}
        dense = {"ids":[3,4,0],"text":"abc","eog":True}
        ref = {"task":"a","input":10,"cap":3,"dense":dense}
        candidate = dict(dense,task="a",input=10,passes=1,accepted=1)
        serving.compare([request],[ref],[candidate])
        for change in ({"ids":[3,5,0]},{"text":"abd"},{"task":"b"},{"input":11},{"eog":False}):
            with self.assertRaises(ValueError):
                serving.compare([request],[ref],[dict(candidate,**change)])
        with self.assertRaises(ValueError):
            serving.compare([request],[ref],[])

    def test_external_wall_includes_gaps(self):
        rows = [{"ids":[1,2,3],"eog":True,"elapsed_ns":400_000_000}]*2
        self.assertEqual(serving.rate(rows,1_000_000_000),4)
        with self.assertRaises(ValueError):
            serving.rate(rows,600_000_000)

    def test_pairing_repeats_resamples_tasks_not_individual_runs(self):
        rows = [{"task":"A","ids":[1],"eog":False,"elapsed_ns":10},
                {"task":"B","ids":[2,3],"eog":True,"elapsed_ns":20}]
        header = {"load_ns":10,"wall_ns":40,"cold_ns":50}
        wall,paired = serving.pool([(header,rows),(header,rows)])
        self.assertEqual(wall,80)
        self.assertEqual([r["elapsed_ns"] for r in paired],[20,40])
        with self.assertRaises(ValueError):
            serving.pool([(header,rows),(header,rows[::-1])])
        with self.assertRaises(ValueError):
            serving.pool([(dict(header,cold_ns=42),rows)])


if __name__=="__main__":
    unittest.main()
