import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_joined


class Joined(unittest.TestCase):
    def test_matched_wave_map_must_leave_extra_room_without_buying_another_slot(self):
        h={"joined_slots":25,"split_slots":12,"extra_down":9,"map":"folder/plan368.json",
           "result_mib":3,"planes":5,"gpu_free_ready":64<<20}
        def check(mib):
            return moe_joined.layout(h,f"MICRO_JOINED 368 cold, {mib<<20} host bytes, 25 slots",368)
        self.assertEqual(check(700),25)
        for bad in (668,724):
            with self.assertRaises(ValueError):
                check(bad)

    def test_answer_checks_reject_incorrect_values_and_missing_fields(self):
        self.assertEqual(moe_joined.answers([
            {"task":"bakery","text":"252 - 96 - 85 = 71"},
            {"task":"classes","text":'{"Pottery":7,"Dance":6}'},
            {"task":"garden","text":"285 - 38 + 47 = 295"},
            {"task":"rainfall","text":'{"Wednesday":12,"Tuesday":0,"Monday":10}'}
        ]),{"bakery":True,"classes":False,"garden":False,"rainfall":True})

    def test_wave_cannot_consume_more_than_nine_slots_per_layer(self):
        row={"uploads":235,"down_uploads":235,"early_hits":1410,
             "down_prompt":{"predicted":705,"launches":26}}
        with self.assertRaises(ValueError):
            moe_joined.check_wave(row,9)
        moe_joined.check_wave({**row,"uploads":234,"down_uploads":234},9)
        with self.assertRaises(ValueError):
            moe_joined.check_wave({**row,"uploads":234,"down_uploads":234,"early_hits":1402},9)

    def test_prompt_tradeoff_charges_the_transfer_for_each_added_expert(self):
        # 12 fixed, 13 and 14 have three or more hits, 15 has only two.
        groups=[[0,13,14,15],[0,13,14,15],[0,13,14,16],[0,13,16,17]]
        profile=list(range(128))
        self.assertEqual(moe_joined.prompt_cost(groups,profile,1),(8,4,1))
        self.assertEqual(moe_joined.prompt_cost(groups,profile,5),(5,3,2))

    def test_transfer_uses_exact_servers_and_audit_includes_boundaries(self):
        servers={name:str(i) for i,name in enumerate(moe_joined.SERVERS)}
        with self.assertRaisesRegex(ValueError,"server"):
            moe_joined.frozen(servers,{**servers,moe_joined.SERVERS[1]:"rebuilt"})
        items,refs=moe_joined.with_edges([{"task":"last"}],[{"task":"last"}])
        self.assertEqual([r["input"] for r in refs[:-1]],[31,32,128,129,135,136])
        self.assertEqual([r["task"] for r in refs],[r["task"] for r in items])
        self.assertEqual(items[-1]["task"],"last")

    def test_capacity_charges_padding_and_q5(self):
        h={"joined_slots":24,"split_slots":12,"extra_down":9,"map":"folder/plan352.json",
           "result_mib":3,"planes":5,"gpu_free_ready":64<<20}
        log="MICRO_JOINED 352 cold, 671088640 host bytes, 24 slots\n"
        self.assertEqual(moe_joined.layout(h,log),24)
        for invalid in (log.replace("671088640","335544320"),log*2,log.replace("352","350")):
            with self.assertRaises(ValueError):
                moe_joined.layout(h,invalid)

    def test_must_return_one_down_per_pair(self):
        row={"decode_hot":16,"split_hot":32,"uploads":1,"down_uploads":1,"early_hits":8,
             "pair_changes":2,"down_changes":2,"predicted":4,"launches":2,
             "down_prompt":{"hot":8,"predicted":4},"down_decode":{"hot":8,"predicted":2,"launches":2}}
        moe_joined.pairing(row)
        for bad in ({"decode_hot":14},{"early_hits":6},{"down_changes":1},{"predicted":2}):
            with self.assertRaises(ValueError):
                moe_joined.pairing({**row,**bad})
