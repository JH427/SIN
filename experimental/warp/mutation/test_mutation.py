import unittest

from .policy import Mutation, continuation
from .report import audit, records


class Bytes:
    def decode(self, t):
        return bytes([t])

    def encode(self, s):
        return list(s.encode())


class TestMutation(unittest.TestCase):
    def test_recurring(self):
        rule = Mutation(range(48, 58), Bytes())
        history = (
            b"def transform(x): return x + xx + x2 + x\nNext:\ndef transform(item): "
        )
        self.assertTrue(
            continuation(history).startswith(b"return item + xx + x2 + item")
        )
        self.assertEqual(rule.proposal(list(history), 10), list(b"return ite"))
        self.assertEqual(rule.used, 1)
        self.assertTrue(
            continuation(history + b"return item + ").startswith(b"xx + x2 + item")
        )
        self.assertEqual(rule.proposal(list(history), 0), [])

    def test_abstain(self):
        self.assertIsNone(continuation(b"change from 19 to 20. change from 18 to 20."))
        self.assertIsNone(
            continuation(
                b"int transform(x) = old;#int transform(x) = other;@int transform(y) = "
            )
        )
        self.assertIsNone(continuation(b"once only, never repeated"))

    def test_receipts(self):
        for name, new, n in [("screen", False, 20), ("transfer", True, 12)]:
            rows = list(records(name))
            self.assertEqual(len(audit(iter(rows), new)), n)
            with self.assertRaises(ValueError):
                audit(iter(rows[:-1]), new)
            rows[3]["counts"][1] += 1
            with self.assertRaises(ValueError):
                audit(iter(rows), new)
