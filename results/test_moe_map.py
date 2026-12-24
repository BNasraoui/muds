import unittest

import moe_map


class Mapping(unittest.TestCase):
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
