import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_gate
import moe_tune as tune


class Gate(unittest.TestCase):
    def test_qkv_reuse_audits_both_packed_inputs_in_every_decode_layer(self):
        p=tune.replace(tune.BASE,gate=2,tail=2,dense=1,cta=6)
        row={"ids":[17,9,151645],"cta":6,"cta_launches":334,
             "qkv_reused":192,"qkv_checked":192*64*36}
        tune.cta_coverage(p,row,True)
        tune.cta_coverage(p,dict(row,qkv_checked=0),False)
        for change in ({"qkv_reused":96},{"qkv_checked":0},{"cta_launches":332}):
            with self.assertRaises(ValueError):
                tune.cta_coverage(p,{**row,**change},True)
        with self.assertRaises(ValueError):
            tune.cta_coverage(tune.replace(p,cta=4),dict(row,cta=4),True)

    def test_staging_output_and_vocabulary_does_not_count_value_matrices(self):
        for mode in (3,4):
            p=tune.replace(tune.BASE,gate=2,dense=1,cta=mode)
            launches=144+int(mode==4)
            width=48*(4096+512+2048)+(151936 if mode==4 else 0)
            row={"ids":[1,2,151645],"cta":mode,"cta_launches":2*(launches+22),
                 "dense":1,"dense_launches":2*launches,"dense_checked":2*width}
            tune.cta_coverage(p,row)
            tune.dense_coverage(p,row,True)
            with self.assertRaises(ValueError):
                tune.dense_coverage(p,dict(row,dense_checked=2*(width+46*512)),True)
            with self.assertRaises(ValueError):
                tune.cta_coverage(tune.replace(p,dense=2),row)

    def test_staged_inputs_require_exact_dense_and_gate_coverage(self):
        base=tune.replace(tune.BASE,gate=2,dense=1)
        p=tune.replace(base,cta=2)
        self.assertIn(p,tune.neighbors(base,8,4))
        self.assertEqual(tune.environment(p,{})["MOE_CTA"],"2")
        row={"ids":[11,12,151645],"cta":2,"cta_launches":236}
        tune.cta_coverage(p,row)
        for change in ({"cta":1},{"cta_launches":192},{"cta_launches":354}):
            with self.assertRaises(ValueError):
                tune.cta_coverage(p,{**row,**change})
        for change in ({"dense":0},{"gate":1}):
            with self.assertRaises(ValueError):
                tune.cta_coverage(tune.replace(p,**change),row)
        tune.cta_coverage(tune.replace(p,cta=1),dict(row,cta=1,cta_launches=192))

    def test_dense_coverage_excludes_two_q5_values_and_prefill(self):
        base=tune.replace(tune.BASE,gpu_greedy=True,gate=2,tail=2)
        row={"ids":[7,9,151645],"dense":3,"dense_launches":382,
             "dense_checked":2*(48*(4096+512+2048)+46*512+151936)}
        p=tune.replace(base,dense=3)
        self.assertIn(p,tune.neighbors(base,8,4))
        tune.dense_coverage(p,row,True)
        for change in ({"dense_launches":386},{"dense_checked":0},{"dense":2}):
            with self.assertRaises(ValueError):
                tune.dense_coverage(p,{**row,**change},True)

    def test_down_requires_every_routed_row_and_no_prompt_work(self):
        base=tune.replace(tune.BASE,gpu_greedy=True,gate=2)
        p=tune.replace(base,tail=1)
        self.assertIn(p,tune.neighbors(base,8,4))
        row={"ids":[2,3,151645],"gate":2,"gate_launches":44,"gate_checked":270336,
             "tail":1,"tail_launches":44,"tail_checked":720896}
        tune.gate_coverage(p,row,True)
        for mistake in ({"tail":0},{"tail_launches":66},{"tail_checked":720895}):
            with self.assertRaises(ValueError):
                tune.gate_coverage(p,{**row,**mistake},True)

    def test_mixed_policy_rates_charge_only_their_own_tokens(self):
        base=tune.replace(tune.BASE,gpu_greedy=True,gate=2)
        opt=tune.replace(base,tail=2)
        rows=[{"ids":[1,2,151645],"eog":True,"gate":2,"tail":p.tail} for p in (base,opt,opt,base)]
        self.assertEqual(moe_gate.visible_tokens(rows,[base,opt,opt,base],1),{base:4,opt:4})

    def test_all_gpu_layers_checked_after_prefill_only(self):
        policy=tune.replace(tune.BASE,gate=1)
        row={"ids":[11,19,151645],"gate":1,"gate_launches":44,"gate_checked":270336}
        tune.gate_coverage(policy,row,True)
        for mistake in ({"gate":0},{"gate_launches":43},{"gate_checked":270335}):
            with self.assertRaises(ValueError):
                tune.gate_coverage(policy,{**row,**mistake},True)
        with self.assertRaises(ValueError):
            tune.gate_coverage(policy,row,False)
        tune.gate_coverage(policy,dict(row,ids=[151645],gate_launches=0,gate_checked=0),True)

    def test_faster_changed_kernel_is_ineligible(self):
        base=tune.replace(tune.BASE,gpu_greedy=True)
        candidate=tune.replace(base,gate=1)
        self.assertIn(candidate,tune.neighbors(base,8,4))
        times={base:[120,115],candidate:[110,110]}
        self.assertEqual(tune.promote(candidate,times,set(),True,base),candidate)
        self.assertEqual(tune.promote(candidate,times,{candidate},True,base),base)

    def test_kernel_comparison_covers_all_three_paths(self):
        text="\n".join(f"MICRO_KERNEL 30 220 {ns} 768x8x1 {fn}" for ns,fn in
                       [(300,"mul_mat_vec_q"),(260,"micro_gateILi4E"),(280,"micro_gateILi1E")])
        self.assertEqual(moe_gate.gate_times(text,160),[30,26,28])
        with self.assertRaises(ValueError):
            moe_gate.gate_times(text.replace("220 280","198 280"),160)

    def test_tail_event_accounting_keeps_gate_separate(self):
        data="""MICRO_KERNEL 30 660 20000 768x8x1 micro_gateILi1E
MICRO_KERNEL 30 220 1900 2048x8x1 mul_mat_vec_q
MICRO_KERNEL 30 220 1450 512x8x1 micro_tailILi32E
MICRO_KERNEL 30 220 1320 256x8x1 micro_tailILi16E"""
        self.assertEqual(moe_gate.gate_times(data,160,"tail"),[190,145,132])
