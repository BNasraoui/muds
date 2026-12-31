import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe


class Moe(unittest.TestCase):
    def test_answers_checked_after_generation(self):
        rows=[{"task":"arithmetic","text":"395"},{"task":"reasoning","text":"Red, blue, green"},
              {"task":"extraction","text":'{"quantity":17,"item":"steel washers"}'}]
        self.assertTrue(all(moe.check_answers(rows).values()))
        for row in rows:
            for bad in ("", "Not sure", '{"quantity":"17","item":"steel washers"}'):
                self.assertFalse(moe.check_answers([dict(row,text=bad)])[row["task"]])

    def test_small_suite_charges_inter_request_gaps_and_load(self):
        items=[{"task":"A","cap":3},{"task":"B","cap":2}]
        rows=[{"task":item["task"],"ids":[42,151645],"text":"K","input":10,"eog":True,
               "reused":0,"draft_reused":0,"elapsed_ns":400_000_000,"tokenize_ns":50,
               "prefill_ns":5_000_000,"decode_ns":1_000_000,"render_ns":20} for item in items]
        header={"wall_ns":1_000_000_000,"load_ns":3_000_000_000,"cold_ns":4_000_000_000}
        stats=moe.summary(items,header,rows)
        self.assertEqual(stats["visible"],2)
        self.assertEqual(stats["tps"],2.)
        self.assertEqual(stats["cold_tps"],.5)
        for bad in ({"eog":False},{"ids":[151645,42,151645]},{"ids":[42],"eog":False},
                    {"task":"B"},{"reused":1},{"input":2048},{"decode_ns":500_000_000}):
            with self.assertRaises(ValueError):
                moe.summary(items,header,[dict(rows[0],**bad),rows[1]])
        with self.assertRaises(ValueError):
            moe.summary(items,dict(header,wall_ns=700_000_000,cold_ns=3_700_000_000),rows)

    def test_placement_comparison_does_not_assume_identical_answers(self):
        row={"task":"A","ids":[42,151645],"text":"K","eog":True,"input":10}
        self.assertEqual(moe.changed([row],[row]),[])
        for change in ({"ids":[40,151645]},{"text":"J"},{"eog":False}):
            self.assertEqual(moe.changed([row],[dict(row,**change)]),["A"])
        with self.assertRaises(ValueError):
            moe.changed([row],[dict(row,input=12)])
