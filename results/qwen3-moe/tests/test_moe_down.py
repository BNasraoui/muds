import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import moe_down


class Down(unittest.TestCase):
    def test_extra_slots_cannot_exceed_eight_selected_down_jobs(self):
        row={"input":128,"ids":[1,151645],"down":"overlap","down_uploads":0,
             "down_prompt":{"total":128*208,"hot":1024,"predicted":0,"launches":1,"checked":0},
             "down_decode":{"total":208,"hot":208,"predicted":0,"launches":26,"checked":0}}
        moe_down.coverage(row,"overlap",False,extra_down=7)
        with self.assertRaises(ValueError):
            moe_down.coverage(row,"overlap",False)
        for key,change in (("down_prompt",{"hot":1025}),("down_decode",{"launches":25})):
            with self.assertRaises(ValueError):
                moe_down.coverage({**row,key:dict(row[key],**change)},"overlap",False,extra_down=7)

    def test_down_audit_covers_small_tail_and_cpu_misses(self):
        prompt={"total":128*208,"hot":3100,"predicted":1900,"launches":26,"checked":128*208*2048}
        decode={"total":208,"hot":46,"predicted":32,"launches":22,"checked":208*2048}
        row={"input":135,"ids":[8,151645],"down":"both","down_uploads":78,
             "down_prompt":prompt,"down_decode":decode}
        moe_down.coverage(row,"both",True)
        moe_down.coverage(dict(row,down="overlap"),"overlap",True)
        for bad in ({"total":207},{"checked":46*2048},{"launches":27},{"hot":0},
                    {"predicted":47},{"hot":130,"launches":20}):
            with self.assertRaises(ValueError):
                moe_down.coverage(dict(row,down_decode=dict(decode,**bad)),"both",True)
        for mode in ("fixed","prompt","off","tiles"):
            with self.assertRaises(ValueError):
                moe_down.coverage(dict(row,down=mode),mode,True)
        with self.assertRaises(ValueError):
            moe_down.coverage(row,"both",False)
        with self.assertRaises(ValueError):
            moe_down.coverage(dict(row,down_uploads=0),"both",True)

    def test_select_on_entire_time_not_hits_or_decode(self):
        data={"off":100,"tiles":88,"fixed":99,"prompt":93,"both":90}
        self.assertEqual(moe_down.order(data),["off","tiles","both","both","tiles","off"])
        data["fixed"]=86
        self.assertEqual(moe_down.order(data),["off","tiles","fixed","fixed","tiles","off"])

    def test_predictions_must_be_used_on_the_prompt_before_decode(self):
        row={"input":32,"ids":[1,151645],"down":"prompt","down_uploads":78,
             "down_prompt":{"total":32*208,"hot":234,"predicted":234,"launches":26,"checked":0},
             "down_decode":{"total":208,"hot":0,"predicted":0,"launches":0,"checked":0}}
        moe_down.coverage(row,"prompt",False)
        for bad in ({"hot":233,"predicted":233},{"launches":25},{"predicted":230}):
            with self.assertRaises(ValueError):
                moe_down.coverage(dict(row,down_prompt=dict(row["down_prompt"],**bad)),"prompt",False)
