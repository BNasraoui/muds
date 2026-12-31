import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest
from dataclasses import replace

import moe_tune as tune


class Tuning(unittest.TestCase):
    def test_three_way_down_groups_are_prompt_only(self):
        p=replace(tune.BASE,cpu_q4=5)
        row={"cpu_q4":5,"input":10,"ids":[4,9,151645],
             "down_prompt":{"total":2080,"hot":440},"down_decode":{"total":416,"hot":90},
             "q4_prompt":[101,400,800],"q4_triples":99,"q4_decode":290}
        tune.q4_coverage(p,row)
        for bad in ({"q4_triples":98},{"q4_triples":0},{"cpu_q4":4}):
            with self.assertRaises(ValueError):
                tune.q4_coverage(replace(p,cpu_q4=bad.get("cpu_q4",5)),{**row,**bad})

    def test_warp_policy_needs_staged_down_on_all_tail_layers(self):
        p=replace(tune.BASE,gate=2,tail=2,dense=1,cta=5)
        row={"ids":[1,2,3],"cta":5,"cta_launches":2*(167+22),"dense":1,
             "dense_launches":290,"dense_checked":2*(48*(4096+512+2048)+151936)}
        self.assertTrue(tune.valid_cta(p))
        self.assertFalse(tune.valid_cta(replace(p,tail=1)))
        tune.cta_coverage(p,row)
        tune.dense_coverage(p,row,True)
        with self.assertRaises(ValueError):
            tune.cta_coverage(p,dict(row,cta_launches=334))

    def test_bridge_covers_activations_ids_weights_and_uploads(self):
        p=replace(tune.BASE,merge=2,bridge=1)
        row={"input":32,"ids":[4,5,151645],"bridge":1,"bridged":52,
             "bridge_checked":52*(2048+8+8+2048)}
        tune.bridge_coverage(p,row,True)
        for bad in ({"bridge":0},{"bridged":26},{"bridge_checked":52*4096}):
            with self.assertRaises(ValueError):
                tune.bridge_coverage(p,{**row,**bad},True)
        full=replace(p,bridge=2)
        tune.bridge_coverage(full,dict(row,bridge=2,bridged=34*26,bridge_checked=0),False)
        self.assertNotIn(replace(full,merge=1),tune.neighbors(full,8,4))

    def test_merge_audits_each_handoff_including_short_prompt_tails(self):
        row={"input":129,"ids":[5,7,151645],"merge":2,"merged":131*26,"merge_checked":131*26*2048}
        policy=replace(tune.BASE,merge=2)
        tune.merge_coverage(policy,row,True)
        for bad in ({"merge":0},{"merged":130*26},{"merge_checked":0}):
            with self.assertRaises(ValueError):
                tune.merge_coverage(policy,{**row,**bad},True)
        tune.merge_coverage(replace(policy,merge=1),dict(row,merge=1,merged=52,merge_checked=0),False)

    def test_down_reuse_can_only_group_host_misses_in_q4_layers(self):
        p=replace(tune.BASE,cpu_q4=4)
        row={"cpu_q4":4,"input":10,"ids":[4,9,151645],
             "down_prompt":{"total":2080,"hot":440},"down_decode":{"total":416,"hot":90},
             "q4_prompt":[200,400,800],"q4_decode":290}
        tune.q4_coverage(p,row)
        for bad in ({"q4_prompt":[200,400,802]},{"q4_prompt":[200,400,1040]},
                    {"q4_decode":326},{"q4_decode":277},{"cpu_q4":2}):
            with self.assertRaises(ValueError):
                tune.q4_coverage(p,{**row,**bad})
        with self.assertRaises(ValueError):
            tune.q4_coverage(replace(p,cpu_q4=2),dict(row,cpu_q4=2))

    def test_topology_uses_allowed_cpus_and_separates_siblings(self):
        cores=tune.cpu_order([(0,0,0),(1,0,0),(2,1,0),(3,1,0),(4,0,1)],{1,2,3,4})
        self.assertEqual(cores,([1,2,4,3],3))
        for p in tune.neighbors(tune.BASE,4,3):
            self.assertLessEqual(p.threads,4)

    def test_disqualify_changed_even_if_fastest(self):
        fast=replace(tune.BASE,tile=8)
        near=replace(tune.BASE,tile=32)
        times={tune.BASE:[100,100],fast:[65,65],near:[99,100]}
        self.assertEqual(tune.choose(tune.BASE,times,{fast}),tune.BASE)
        self.assertEqual(tune.choose(tune.BASE,times,set()),fast)
        with self.assertRaises(ValueError):
            tune.choose(tune.BASE,times,{tune.BASE})

    def test_gpu_greedy_requires_all_ids_including_stop(self):
        greedy=replace(tune.BASE,gpu_greedy=True)
        self.assertIn(greedy,tune.neighbors(tune.BASE,8,4))
        self.assertEqual(tune.environment(greedy,{})["MOE_GREEDY"],"1")
        row={"ids":[2,3,151645],"gpu_greedy":True,"reductions":3,"greedy_checked":3}
        tune.greedy_coverage(greedy,row,True)
        for change in ({"greedy_checked":2},{"reductions":2},{"gpu_greedy":False}):
            with self.assertRaises(ValueError):
                tune.greedy_coverage(greedy,{**row,**change},True)
        with self.assertRaises(ValueError):
            tune.greedy_coverage(greedy,row,False)

    def test_promotion_requires_both_orderings_and_audit(self):
        alt=replace(tune.BASE,pin=True)
        win={tune.BASE:[100,100],alt:[90,95]}
        self.assertEqual(tune.promote(alt,win,set(),True),alt)
        self.assertEqual(tune.promote(alt,win,{alt},True),tune.BASE)
        self.assertEqual(tune.promote(alt,win,set(),False),tune.BASE)
        self.assertEqual(tune.promote(alt,{**win,alt:[80,101]},set(),True),tune.BASE)

    def test_refuse_stale_or_oversized_runtime(self):
        device={"ram_mib":15922,"available_mib":13000,"vram_mib":8192,"free_mib":7947,"cpu":"a"}
        tune.compatible(device,dict(device,free_mib=7930),7843)
        for change in ({"free_mib":7800},{"available_mib":5100},{"cpu":"b"}):
            with self.assertRaises(ValueError):
                tune.compatible(device,dict(device,**change),7843)
