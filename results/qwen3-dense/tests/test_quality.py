import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import plot_quality
import quality


class QualityTests(unittest.TestCase):
    def test_digest_alone_is_not_enough_to_verify_throughput(self):
        run = {"ids":[1,2,3,4],"text":"ok","eog":True,"decode_ms":40,
               "prefill_ms":20,"passes":3,"accepted":0}
        stats = {"visible_decode":2,"decode_tps":50,"with_prefill_tps":50,
                 "passed":1,"passes":3}
        sample = {"task":"HumanEval/0","auto":"pass","dense":"pass"}
        summary = {"samples":[sample],"tasks":1,"identical_ids":4,"dense":stats,"auto":stats}
        rows = [{"task":"HumanEval/0","auto":run.copy(),"dense":run.copy()}]
        plot_quality.verify(summary,rows)
        rows[0]["auto"]["decode_ms"] = 20
        with self.assertRaises(ValueError):
            plot_quality.verify(summary,rows)

    def test_throughput_excludes_prefill_stop_and_rejected_work(self):
        rows = [{"ids":[12,13,14,15],"eog":True,"decode_ms":50,"prefill_ms":10},
                {"ids":[12,13,14,15],"eog":False,"decode_ms":150,"prefill_ms":40}]
        stats = quality.rates(rows)
        self.assertEqual(stats["visible_decode"],5)
        self.assertEqual(stats["decode_tps"],25)
        self.assertEqual(stats["with_prefill_tps"],28)

    def test_identical_scores_do_not_hide_divergence(self):
        a = {"ids":[1,2],"text":"ok","eog":True}
        quality.compare(a,a)
        for key,value in (("ids",[1,3]),("text","ok!"),("eog",False)):
            with self.assertRaises(ValueError):
                quality.compare(a,dict(a,**{key:value}))

    def test_first_fenced_python_block_only(self):
        answer = "Here:\n```python\ndef foo(): return 3\n```\n```python\nfoo()\n```"
        self.assertEqual(quality.extract(answer),"def foo(): return 3")

    def test_real_tests_must_run(self):
        task = {"prompt":"def inc(x):\n    \"\"\"Increment x.\"\"\"\n","entry_point":"inc",
                "test":"def check(candidate):\n    assert candidate(2)==3"}
        self.assertEqual(quality.execute(task,"def inc(x): return x+1"),"pass")
        self.assertEqual(quality.execute(task,"def inc(x): return x"),"AssertionError")
        self.assertNotEqual(quality.execute(task,"raise SystemExit(0)"),"pass")

    def test_roof_excludes_embedding_and_gpu_padding(self):
        header = {"bus_bits":256,"memory_khz":4004000,
                  "block_bytes":4775215104,"head_bytes":544538624}
        result = quality.roofs(header)
        self.assertEqual(result["bandwidth_Bps"],256256000000)
        self.assertEqual(result["compact_bytes"],5285720064)
        self.assertAlmostEqual(result["compact_tps"],48.480811866)
        self.assertGreater(result["blocks_only_tps"],result["compact_tps"])


if __name__=="__main__":
    unittest.main()
