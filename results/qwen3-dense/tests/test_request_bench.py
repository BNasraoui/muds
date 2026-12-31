import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import accelerate
import check_requests
import request_bench


class Requests(unittest.TestCase):
    def test_long_server_uses_the_same_draft_and_cap(self):
        self.assertEqual(accelerate.engine(["--long","--flash"]),"flash_server_long")
        self.assertEqual(accelerate.engine(["--flash"]),"flash_server")
        with self.assertRaises(ValueError):
            accelerate.engine(["--long"])
        self.assertEqual(str(request_bench.draft_path("flash_server_long",{"COMPACT":"1"})),
                         "out/dflash-b16.q4")
        self.assertEqual(str(request_bench.draft_path("accelerated",{})),"out/Qwen3-0.6B-Q8_0.gguf")
        self.assertEqual(request_bench.request({"task_id":"A","prompt":"def a():"})["cap"],384)

    def test_interval_preserves_whole_request_weights_and_excludes_stops(self):
        rows = [{"ids":[4,5,0],"eog":True,"elapsed_ns":100_000_000},
                {"ids":[8,9,10],"eog":False,"elapsed_ns":500_000_000}]
        self.assertEqual(check_requests.task_interval(rows),[6.,20.])
        self.assertEqual(check_requests.task_interval(rows[1:]),[6.,6.])

    def test_draft_vocabulary_charges_padded_positions(self):
        row = {"passes":3,"draft_positions":40,"draft_rows":40*2016,"shortlist":512,
               "draft_block":16,"width":15}
        self.assertEqual(check_requests.draft_head_macs(row),40*2016*4096)
        for invalid in ({"draft_rows":40*151952},{"draft_positions":39},
                        {"draft_rows":40*512},{"draft_positions":56},{"draft_rows":1}):
            with self.assertRaises(ValueError):
                check_requests.draft_head_macs(row|invalid)

    def test_perfect_proposal_bound_cannot_pool_short_tails(self):
        rows = [{"ids":list(range(11)),"opening":1,"decode_ns":200},
                {"ids":list(range(6)),"opening":0,"decode_ns":150}]
        result = accelerate.frontier(rows,500,300)
        self.assertEqual(result[8]["passes"],3)
        self.assertEqual(result[8]["allowed_ns"],50)
        self.assertEqual(result[16]["passes"],2)
        self.assertEqual(result[16]["allowed_ns"],75)

    def test_query_elision_keeps_all_verification_queries(self):
        row = {"input":128,"reused":0,"accepted":2,"rejected":1,"proposals":0,"opening":2}
        # Two prompt chunks plus the four positions retained together for
        # verification. The last prompt chunk has 63 live, 64 scheduled.
        a = check_requests.scheduled(row)
        b = check_requests.scheduled(row|{"tail":True})
        self.assertEqual(a-b,128*4096**2)
        self.assertEqual(check_requests.scheduled(row|{"input":1,"tail":True}),
                         check_requests.scheduled(row|{"input":1}))

    def test_shared_tail_only_pads_aligned_projections(self):
        # Seven inputs and six live queries. The last QKV uses its own
        # non-panel bank, so it does not incur the extra panel lanes.
        row={"input":2,"reused":0,"accepted":0,"rejected":5,"opening":0,"proposals":0,"tail":True}
        delta=check_requests.scheduled(row|{"shared_tail":True})-check_requests.scheduled(row)
        ffn=4096*(4096+3*12288)
        self.assertEqual(delta,35*(4096*6144+ffn)+2*ffn)
        row.update(input=64,rejected=0)
        self.assertEqual(check_requests.scheduled(row|{"shared_tail":True}),check_requests.scheduled(row))

    def test_branch_occupancy_checks(self):
        r = {"passes":8,"forks":5,"alternate":2,"proposals":12,"tree":8,
             "accepted":7,"rejected":7,"opening":1}
        self.assertEqual(check_requests.opening_size(r),2)
        for diff in ({"alternate":6},{"forks":9},{"tree":0},{"proposals":9}):
            with self.assertRaises(ValueError):
                check_requests.opening_size(r|diff)
        siblings = r|{"paths":3,"branches":8,"secondary":2,"proposals":14,"rejected":9}
        self.assertEqual(check_requests.opening_size(siblings),2)
        for diff in ({"secondary":3},{"branches":4},{"branches":9},{"paths":1},{"secondary":-1}):
            with self.assertRaises(ValueError):
                check_requests.opening_size(siblings|diff)

    def test_draft_selection_is_explicit(self):
        self.assertEqual(check_requests.draft_file(["--flash","--compact"]),"dflash-b16.q4")
        self.assertEqual(check_requests.draft_file(["--flash"]),"dflash-b16.q8")
        self.assertEqual(check_requests.draft_file(["--flash","--distilled","--compact"]),
                         "distilled-b16.q4")
        self.assertEqual(check_requests.draft_file(["--flash","--onpolicy","--compact"]),
                         "onpolicy-b16.q4")
        with self.assertRaises(ValueError):
            check_requests.draft_file(["--flash","--distilled","--onpolicy"])
        self.assertIsNone(check_requests.draft_file([]))
        with self.assertRaises(ValueError):
            check_requests.draft_file(["--compact"])

    def test_fused_opening_is_charged_even_when_rejected(self):
        row = {"input":64,"reused":0,"ids":list(range(30)),"passes":19,"accepted":10,
               "opening":2,"proposals":12,"rejected":13}
        # 2 opening matches + 8 later matches. Four later rejects leave
        # nine rejected opening proposals, for 11 speculative inputs.
        self.assertEqual(check_requests.opening_size(row),11)
        self.assertGreater(check_requests.scheduled(row),check_requests.prefill_macs(64))
        with self.assertRaises(ValueError):
            check_requests.opening_size(dict(row,proposals=7))

    def test_double_needs_half_the_wall_time_in_each_mode(self):
        rows = [{"task":"A","elapsed_ns":80},{"task":"B","elapsed_ns":19}]
        faster = [{"task":"A","elapsed_ns":35},{"task":"B","elapsed_ns":14}]
        r = accelerate.speedup(100,rows,51,faster)
        self.assertLess(r["ratio"],2)
        self.assertFalse(r["doubled"])
        self.assertEqual(r["budget_ns"],50)
        self.assertTrue(accelerate.speedup(100,rows,50,faster)["doubled"])
        with self.assertRaises(ValueError):
            accelerate.speedup(100,rows,50,faster[::-1])

    def test_pairing_rejects_missing_or_mixed_configurations(self):
        row = {"width":15,"shortlist":32768,"copy":1,"draft4":0,"grouped":False,"tuned":True,
               "paired_attention":True,"gap":1.2}
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,width=7)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,simt=1)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,carry=16)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,shuffle=True)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,lexicon="foo")])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,stage=True)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,panel=True)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,reprice=True)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,fuse=True)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,panels=3)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,vocab=True)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,paths=3)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,context_panel=True)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,mapped_panel=True)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,adaptive_verify=True)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,dict(row,context_limit=2048)])
        with self.assertRaises(ValueError):
            accelerate.configuration([row,{}])
        self.assertEqual(accelerate.configuration([row,row]),row)

    def test_skipping_tokens_only_saves_whole_projection_tiles(self):
        # Tokens 9..16 all use a full tile. Token 65 starts a single-row
        # chunk, and only the final real position uses the last FFN.
        macs = check_requests.prefill_macs
        self.assertEqual(macs(9),macs(16))
        self.assertEqual(macs(1),36*4096*(6144+4096+3*12288))
        self.assertEqual(macs(65)-macs(64),macs(1)-4096*(4096+3*12288))
        self.assertEqual(macs(70)-macs(64),6*(macs(65)-macs(64)))

    def test_estimate_uses_the_same_device_as_the_greedy_run(self):
        gpu = {"device":"GTX 1070","memory_khz":4004000,"bus_bits":256,
               "target":"model.gguf","draft":"/benchmark/draft.gguf"}
        run = dict(gpu,draft="out/draft.gguf")
        check_requests.same_setup(gpu,run)
        for k,v in [("memory_khz",3000000),("target","other.gguf")]:
            with self.assertRaises(ValueError):
                check_requests.same_setup(gpu,dict(run,**{k:v}))
        with self.assertRaises(ValueError):
            check_requests.same_setup(gpu,dict(run,draft="other.gguf"))
        check_requests.same_setup(gpu,dict(run,draft="out/dflash-b16.q8"),"dflash-b16.q8")

    def test_agreeing_verdicts_must_also_match_the_original_test(self):
        verdict = {"task":"HumanEval/0","greedy":"pass","measured":"pass"}
        saved = {"task":"HumanEval/0","dense":"AssertionError"}
        with self.assertRaises(ValueError):
            check_requests.same_verdict(verdict,saved)

    def test_aggregate_cannot_omit_the_time_between_requests(self):
        header = {"wall_ns":600_000_000,"cold_ns":1_000_000_000,"load_ns":400_000_000}
        row = {"ids":[1,2,3],"eog":True,"input":50,"reused":0,"elapsed_ns":290_000_000}
        stats = check_requests.aggregate(header,[row,row])
        self.assertAlmostEqual(stats["wall_tps"],4/.6)
        self.assertAlmostEqual(stats["cold_tps"],4)
        self.assertEqual(stats["gap_ns"],20_000_000)
        with self.assertRaises(ValueError):
            check_requests.aggregate(dict(header,wall_ns=550_000_000),[row,row])

    def test_wall_time_not_kernel_time_and_no_prompt_credit(self):
        rows = [{"ids":[2,3,4,5],"eog":True,"input":50,"reused":0,"elapsed_ns":100_000_000},
                {"ids":[9,8,7],"eog":False,"input":80,"reused":40,"elapsed_ns":50_000_000}]
        stats = request_bench.rates(rows,50_000_000)
        self.assertEqual(stats["tps"],40)
        self.assertEqual(stats["with_load_tps"],30)
        self.assertEqual(stats["processed"],90)
        self.assertEqual(stats["visible"],6)

    def test_fresh_mode_disallows_any_prefix(self):
        row = {"input":6,"reused":1,"draft_reused":0,"elapsed_ns":20,
               "tokenize_ns":1,"prefill_ns":10,"decode_ns":6,"render_ns":1}
        with self.assertRaises(ValueError):
            request_bench.validate(row,"fresh")
        request_bench.validate(row,"prefix")
        with self.assertRaises(ValueError):
            request_bench.validate(dict(row,elapsed_ns=17),"prefix")


if __name__=="__main__":
    unittest.main()
