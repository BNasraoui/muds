import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import sglang_bench as bench


class SGLang(unittest.TestCase):
    def test_stop_is_preserved_but_never_credited(self):
        req = {"task":"A","cap":4,"prompt":"test"}
        meta = {"prompt_tokens":12,"completion_tokens":2,"cached_tokens":0,
                "finish_reason":{"type":"stop","matched":151645},"spec_verify_ct":1}
        data = {"text":"Hi","output_ids":[9,151645],"meta_info":meta}
        row = bench.parse(req,data,100)
        self.assertEqual(row["ids"],[9,151645])
        self.assertTrue(row["eog"])
        for change in ({"cached_tokens":1},{"completion_tokens":3},
                       {"finish_reason":{"type":"length"}},{"finish_reason":{"type":"abort"}},
                       {"finish_reason":{"type":"stop","matched":151643}}):
            with self.assertRaises(ValueError):
                bench.parse(req,dict(data,meta_info=meta|change),100)
        with self.assertRaises(ValueError):
            bench.parse(req,dict(data,output_ids=[9,10]),100)

    def test_cap_and_raw_chat(self):
        req = {"task":"A","cap":2,"prompt":"hello"}
        payload = bench.payload(req)
        self.assertEqual(payload["text"],"<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        self.assertEqual(payload["sampling_params"]["temperature"],0)
        self.assertEqual(payload["sampling_params"]["max_new_tokens"],2)
        meta = {"prompt_tokens":12,"completion_tokens":2,"cached_tokens":0,
                "finish_reason":{"type":"length","length":2}}
        self.assertFalse(bench.parse(req,{"text":"Hi!","output_ids":[9,1],"meta_info":meta},10)["eog"])

    def test_mixed_precision_or_unverified_generation_rejected(self):
        config = bench.expected("dflash")
        bench.validate_config(config,"dflash")
        for change in ({"dtype":"float16"},{"disable_radix_cache":False},{"speculative_algorithm":None},
                       {"revision":"main"},{"speculative_draft_model_revision":"main"},{"max_running_requests":8}):
            with self.assertRaises(ValueError):
                bench.validate_config(config|change,"dflash")
        with self.assertRaises(ValueError):
            bench.validate_config(config,"greedy")

    def test_declared_prompt_lengths_must_match_micro(self):
        items = bench.serving.requests()
        rows = [{"task":r["task"],"input":n} for r,n in zip(
            items,[42,43,41,50,38,47,38,37,683,1483,1913,1913],strict=True)]
        bench.check_inputs(rows)
        rows[0]["input"]+=1
        with self.assertRaises(ValueError):
            bench.check_inputs(rows)


if __name__=="__main__":
    unittest.main()
