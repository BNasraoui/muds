import unittest
from dataclasses import replace

import moe_tune as tune


class Tuning(unittest.TestCase):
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
