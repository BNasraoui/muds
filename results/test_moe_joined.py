import unittest

import moe_joined


class Joined(unittest.TestCase):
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
