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
