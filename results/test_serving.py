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

    def test_general_workload_is_independent(self):
        cases=serving.general_requests()
        self.assertEqual(len(cases),16)
        self.assertEqual(len({r["prompt"] for r in cases+serving.requests()}),28)
        self.assertTrue(all(r["cap"]==128 and set(r)=={"task","prompt","cap"} for r in cases))
        raw=json.dumps(cases,indent=2,ensure_ascii=False)+"\n"
        self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(),
                         "6d488376a625199a11735f374665d9005e51a45d2f0bff919eab5095b4a0f04c")

    def test_general_runs_are_not_interchangeable_with_baseline(self):
        base={"width":15,"shortlist":4096,"copy":1,"draft4":0,"grouped":False,
              "paired_attention":True,"gap":1.5}
        for key in ("fan","long_tile"):
            with self.assertRaises(ValueError):
                serving.accelerate.configuration([base,dict(base,**{key:True})])

    def test_control_does_not_allow_swapping_whole_logs(self):
        p=serving.root/"evidence/general-v1/general"
        for name,wrong in (("candidate-1","fixed"),("fixed-1","candidate")):
            header,rows=serving.read(p/f"{name}.jsonl")
            with self.assertRaisesRegex(ValueError,"configuration"):
                serving.check_settings(wrong,header,rows)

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

    def test_summary_counts_stops_once_and_charges_all_repetitions(self):
        row = {"task":"a","ids":[4,5,0],"eog":True,"elapsed_ns":900_000_000,
               "prefill_ns":100,"decode_ns":800,"draft_ns":200,"passes":1}
        h = {"load_ns":100_000_000,"wall_ns":1_000_000_000,"cold_ns":1_100_000_000}
        other = dict(h,wall_ns=3_000_000_000,cold_ns=3_100_000_000)
        stats = serving.summary([(h,[row]),(other,[dict(row,elapsed_ns=2_900_000_000)])])
        self.assertEqual(stats["visible_tps"],1)
        self.assertEqual(stats["visible"],2)
        self.assertEqual(stats["passes"],1)
        self.assertEqual(stats["verify_ns"],600)
        self.assertAlmostEqual(stats["cold_tps"],4/4.2)
        for invalid in (-1,801):
            with self.assertRaisesRegex(ValueError,"draft"):
                serving.summary([(h,[dict(row,draft_ns=invalid)])])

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
