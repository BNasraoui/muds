import unittest

import moe_gate
import moe_tune as tune


class Gate(unittest.TestCase):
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
