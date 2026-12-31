import sys as _sys
from pathlib import Path as _Path
_res = _Path(__file__).resolve().parents[2]
for _p in (_res / 'qwen3-moe/scripts', _res / 'qwen3-dense/scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import unittest

import rank_replay


class Ranks(unittest.TestCase):
    def test_tree_includes_root_and_only_reachable_branches(self):
        # The first position is a tie. Both continuations are much
        # likelier than a third first-position alternative.
        scores=[[0,0,9],[0,8,9]]
        tree=rank_replay.tree(scores,1,5)
        self.assertEqual(tree,{(),(0,),(1,),(0,0),(1,0)})
        self.assertEqual(rank_replay.tree(scores,1,1),{()})

    def test_match_stops_at_first_missed_edge(self):
        tree={(),(0,),(1,),(1,0),(1,0,0)}
        self.assertEqual(rank_replay.accepted(tree,[1,0,0]),3)
        self.assertEqual(rank_replay.accepted(tree,[1,1,0]),1)
        self.assertEqual(rank_replay.accepted(tree,[16,0,0]),0)

    def test_last_target_token_is_never_a_draft_match(self):
        # Two speculative starting points plus one final target-only
        # point. One match consumes two tokens and leaves a final pass.
        task=[([0,1],[[0,8],[0,8]]),([1],[[0,8]])]
        self.assertEqual(rank_replay.passes(task,1,2),2)
        self.assertEqual(rank_replay.passes(task,1,1),3)
        self.assertEqual(rank_replay.passes(task,1,5),1)
