"""Host-side proposal controls. Real logits are checked by experimental.recall."""

import unittest
from types import SimpleNamespace

from .pipeline import LAST_PROMPT_WINNER, score_flags, validate_recall


class Recall(unittest.TestCase):
    @staticmethod
    def error(message):
        raise ValueError(message)

    def test_opt_in(self):
        args = SimpleNamespace(mtp=True, draft_recall=False, draft_vocab=None)
        validate_recall(self, args)
        self.assertEqual(args.draft_vocab, 248320)
        args.draft_vocab = None
        args.draft_recall = True
        validate_recall(self, args)
        self.assertEqual(args.draft_vocab, 8192)

    def test_reject_invalid_settings(self):
        for width, mtp, cache in [
            (255, True, False),
            (65537, True, False),
            (8192, False, False),
            (8192, True, True),
        ]:
            args = SimpleNamespace(
                mtp=mtp, draft_recall=True, draft_vocab=width, prefix_cache=cache
            )
            with self.assertRaises(ValueError):
                validate_recall(self, args)

    def test_draft_tail_is_not_a_target_flag(self):
        e = SimpleNamespace(draft_tail=True, draft_recall=True, min_gap=1)
        self.assertEqual(score_flags(e, True, False), 8)
        self.assertEqual(score_flags(e, True, True), 8 | 4 | 2)
        self.assertEqual(score_flags(e, False, False), 0)
        self.assertEqual(score_flags(e, False, True), 4 | 1)

    def test_scoring(self):
        for enabled, bit in [(True, 4), (False, 0)]:
            e = SimpleNamespace(draft_recall=enabled, min_gap=1)
            self.assertEqual(score_flags(e, True, False), 0)
            self.assertEqual(score_flags(e, False, True), 1 | bit)
            self.assertEqual(score_flags(e, True, True), 2 | bit)
            self.assertEqual(score_flags(e, False, LAST_PROMPT_WINNER), 3 | bit)
            e.min_gap = 0
            self.assertEqual(score_flags(e, True, True), 1 | bit)


if __name__ == "__main__":
    unittest.main()
