import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_map


class Mapping(unittest.TestCase):
    def test_reclaimed_pages_pay_for_down_slots_before_pairs(self):
        h={"map":"plan160.json","split_slots":17,"extra_down":7}
        log="MICRO_PAGES 160 cold, 272629760 host bytes, 3 extra pairs"
        self.assertEqual(moe_map.page_count(h,log,160,7),3)
        for n in (0,6,8):
            with self.assertRaises(ValueError):
                moe_map.page_count(h,log,160,n)
        with self.assertRaises(ValueError):
            moe_map.page_count(h,log.replace("272629760","270532608"),160,7)

    def test_page_launcher_pins_the_page_server_not_the_unrelated_split_binary(self):
        libs={"libggml":"original","out/moe-split-server":"a"}
        current={"runtime":libs,"free_mib":7970,"available_mib":10000}
        prior={**current,"runtime":{**libs,"out/moe-split-server":"b",moe_map.PAGES:"frozen"}}
        moe_map.check_launch(prior,current,"frozen")
        with self.assertRaises(ValueError):
            moe_map.check_launch(prior,current,"rebuilt")
        with self.assertRaises(ValueError):
            moe_map.check_launch(prior,dict(current,runtime={**libs,"libggml":"other"}),"frozen")
        with self.assertRaises(ValueError):
            moe_map.check_launch(prior,dict(current,free_mib=7700),"frozen")
        self.assertEqual(current["runtime"]["out/moe-split-server"],"a")

    def test_retest_requires_the_identical_frozen_plan_and_an_independent_audit(self):
        plan={"pairs":[[3,5,7]],"cold":[[42,17]]}
        hw={"runtime":{moe_map.PAGES:"measured"}}
        moe_map.check_retest(hw,plan,plan,False)
        for bad in [dict(plan,cold=[[42,18]]),dict(plan,pairs=[[5,3,7]])]:
            with self.assertRaises(ValueError):
                moe_map.check_retest(hw,bad,plan,False)
        with self.assertRaises(ValueError):
            moe_map.check_retest(hw,plan,plan,True)
        with self.assertRaises(ValueError):
            moe_map.check_retest({"runtime":{}},plan,plan,False)

    def test_a_failed_boundary_audit_can_only_replay_as_rejected(self):
        error="Micro GPU gate: unexpected routed page coverage\n"
        times={0:[110,110],160:[100,101]}
        self.assertEqual(moe_map.decision(160,times,error),0)
        self.assertEqual(moe_map.decision(160,times,None),160)
        for bad in ("","unrelated\n",error+"more diagnostics"):
            with self.assertRaises(ValueError):
                moe_map.decision(160,times,bad)

    def test_pages_transfer_freezes_the_development_choice(self):
        times={0:[100,110],80:[101,112],160:[99,104]}
        self.assertEqual(moe_map.transfer_order(times),[0,160,160,0])
        self.assertEqual(moe_map.transfer_order({**times,160:[99,109]}),[])

    def test_only_complete_host_pages_fund_extra_gpu_pairs(self):
        h={"map":"out/moe-pages/plan160.json","split_slots":22}
        log="MICRO_PAGES 160 cold, 301989888 host bytes, 8 extra pairs"
        self.assertEqual(moe_map.page_count(h,log,160),8)
        for bad in [log.replace("301989888","301989889"),log.replace("8 extra","9 extra"),
                    log.replace("301989888","268435456"),log.replace("160","80")]:
            with self.assertRaises(ValueError):
                moe_map.page_count(h,bad,160)

    def test_map_requires_expected_profile_and_confirmed_cpu_preference(self):
        h={"map":"out/moe-map/plan160.json","split_slots":24}
        line="MICRO_MAP 160 cold, 357000000 bytes CPU preferred, 1000000000 free before, 998000000 after"
        moe_map.validate_map(h,line,160)
        for bad in [line.replace("160","80"),line.replace("357","344"),line+"\n"+line,""]:
            with self.assertRaises(ValueError):
                moe_map.validate_map(h,bad,160)
        with self.assertRaises(ValueError):
            moe_map.validate_map(dict(h,split_slots=19),line,160)
        moe_map.validate_map({"map":"","split_slots":14},"",0)
