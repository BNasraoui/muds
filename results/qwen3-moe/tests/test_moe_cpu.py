import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_cpu


class CPU(unittest.TestCase):
    def test_activation_correction_coverage_is_phase_specific(self):
        row={"split_total":416*33,"split_hot":4100,"decode_total":416,"decode_hot":100,
             "paired":2000,"quads":6200,"singles":316,"zero_tiles":[0]*4}
        for mode,prompt,decode in [(7,0,316),(8,9312,0),(9,9312,316)]:
            case=dict(row,cpu_q3=mode,bias_prompt=prompt,bias_decode=decode,offset_jobs=0 if prompt else 8200)
            moe_cpu.coverage(case,mode,False)
            for bad in ({"bias_prompt":prompt+1},{"bias_decode":decode+1},{"offset_jobs":1}):
                with self.assertRaises(ValueError):
                    moe_cpu.coverage(dict(case,**bad),mode,False)

    def test_triples_charge_both_gate_and_up_once(self):
        row={"cpu_q3":6,"split_total":416*33,"split_hot":4100,"decode_total":416,
             "decode_hot":100,"paired":2000,"quads":6200,"singles":316,"triples":900,
             "offset_jobs":9100,"zero_tiles":[0]*4}
        moe_cpu.coverage(row,6,False)
        for bad in ({"triples":903,"offset_jobs":9103},{"offset_jobs":8200},
                    {"triples":1200,"offset_jobs":9400},{"cpu_q3":5}):
            with self.assertRaises(ValueError):
                moe_cpu.coverage({**row,**bad},bad.get("cpu_q3",6),False)

    def test_offset_binary_only_applies_to_grouped_prompt_inputs(self):
        row={"cpu_q3":5,"split_total":416*33,"split_hot":4100,"decode_total":416,
             "decode_hot":100,"paired":2000,"quads":6200,"singles":316,
             "offset_jobs":8200,"zero_tiles":[0]*4}
        moe_cpu.coverage(row,5,False)
        for bad in ({"offset_jobs":6200},{"offset_jobs":8516},{"cpu_q3":4}):
            with self.assertRaises(ValueError):
                moe_cpu.coverage({**row,**bad},bad.get("cpu_q3",5),False)

    def test_quartets_must_be_disjoint_from_pairs(self):
        row={"cpu_q3":4,"split_total":416*33,"split_hot":4100,"decode_total":416,
             "decode_hot":100,"paired":2000,"quads":6200,"singles":316,"zero_tiles":[0]*4}
        moe_cpu.coverage(row,4,False)
        for bad in ({"quads":6204},{"quads":8000},{"cpu_q3":3},{"singles":0}):
            with self.assertRaises(ValueError):
                moe_cpu.coverage(dict(row,**bad),bad.get("cpu_q3",4),False)

    def test_unchanged_routes_and_exact_dispatch_coverage(self):
        row={"cpu_q3":3,"split_total":416*33,"split_hot":4100,"decode_total":416,
             "decode_hot":100,"paired":8200,"singles":316,"zero_tiles":[100,20,2,0]}
        moe_cpu.coverage(row,3,True)
        for bad in ({"paired":8201},{"paired":9400},{"singles":315},{"cpu_q3":0},
                    {"zero_tiles":[100,20,4,1]},{"zero_tiles":[100,26,0,0]}):
            with self.assertRaises(ValueError):
                moe_cpu.coverage(dict(row,**bad),3,True)
        with self.assertRaises(ValueError):
            moe_cpu.coverage(row,3,False)
        moe_cpu.coverage(dict(row,cpu_q3=0,paired=0,singles=0,zero_tiles=[0]*4),0,False)
