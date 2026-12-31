import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

from recurrence import shared


class RecurrenceTests(unittest.TestCase):
    def test_only_residual_sites_vote_and_fused_inputs_vote_once(self):
        rows = [{"kind": k, "input": {"top32": cols}} for k,cols in
                [("q",[1,3]), ("k",[1,3]), ("v",[1,3]), ("o",[5,4]),
                 ("gate",[3,2]), ("up",[3,2]), ("down",[5,4]), ("head",[5,4])]]
        self.assertEqual(shared(rows), [(3,2),(1,1),(2,1)])


if __name__ == "__main__":
    unittest.main()
