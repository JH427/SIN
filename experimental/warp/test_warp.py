"""CPU invariants for the experimental WARP references."""

import json
import unittest
from collections import Counter
from itertools import pairwise, permutations
from xml.etree import ElementTree

from . import crucible, crucible_report, ghost
from .forgelink import __main__ as link
from .forgelink import report as link_report
from .fractal import resolve
from .ignition import ARMS, order
from .learned import __main__ as learned
from .learned import report as pilot
from .live import __main__ as live
from .live import report as live_report
from .live.verify import oracle
from .pool import __main__ as pool
from .pool import report as pools
from .sieve_buckets import bucket
from .titan2 import __main__ as titan2
from .titan2 import report as census
from .tree import Plan, score


class WarpTests(unittest.TestCase):
    def test_forgelink_edit(self):
        config = "workers = 4\nbuffer = 128\n"
        self.assertEqual(
            link.replace(config, "workers", "32\ntrailing"),
            "workers = 32\nbuffer = 128\n",
        )
        for line in ("12", "0.5\n", "+1\n", "12345\n", "1;exit\n", "-1\n"):
            self.assertIsNone(link.replace(config, "workers", line))
        self.assertIsNone(link.replace(config + config, "workers", "2\n"))
        self.assertIsNone(link.replace(config, "unknown", "2\n"))
        self.assertIsNone(link.replace(config, "retries", "2\n"))
        data = link_report.summary()
        self.assertEqual(data["pinned"]["hits"], 18)
        self.assertEqual(data["unique_edits"], 15)
        svg = link_report.chart(data)
        ElementTree.fromstring(svg)
        self.assertEqual(
            svg,
            (link_report.RECORDS.parents[3] / "assets" / "forgelink.svg").read_text(),
        )

    def test_route_census(self):
        ids = list(range(8)) * 130
        trial = ids.copy()
        trial[0], trial[1] = trial[1], trial[0]
        trial[-1] = 42
        self.assertEqual(
            titan2.compare(ids, trial), {"ordered": 2, "sets": 1, "first": [1, 1]}
        )
        with self.assertRaises(ValueError):
            titan2.compare(ids, trial[:-1])
        result = census.summary()
        self.assertEqual(result["control"]["guard"][0]["first"], [4, 51])
        self.assertEqual(result["new"]["stripe"]["ordered"], 0)
        self.assertGreater(result["new"]["guard0"]["sets"], 0)

    def test_live_controls(self):
        texts = {s for entries in live.CASES.values() for s in entries}
        self.assertEqual(len(texts), 12)
        for split in (learned.TRAIN, learned.TEST, pool.CASES):
            self.assertTrue(
                texts.isdisjoint(s for entries in split.values() for s in entries)
            )
        for i in range(12):
            self.assertEqual(set(live.order(i, 1)), set(live.ARMS))
            self.assertEqual(live.order(i, 2), live.order(i, 1)[::-1])
        # Signed zero ties must use the smaller token ID. A high-scoring
        # non-prefix ID and a duplicate history ID each displace one row.
        scores = [-0.0, 0.0] * (live.V // 2)
        scores[-1] = 1.0
        self.assertEqual(
            oracle(scores, [1, 80000, 80000]), [*range(live.K - 2), 80000, live.V - 1]
        )
        result = live_report.report(live_report.records())["all"]
        self.assertEqual(set(result), set(live.ARMS))
        for metrics in result.values():
            self.assertEqual(metrics["checks"] + metrics["hits"], 12 * 47)

    def test_pool_order(self):
        fronts = pool.pools([17, 4, 4], [[6, 4, 17], [8]], [4, 7, 3])
        self.assertEqual(list(pool.positions(fronts[2])), [4, 17, 6, 8])
        for front in fronts:
            # Compare implicit numeric fill and rank with explicit materialization.
            index = pool.positions(front)
            full = list(dict.fromkeys([*front, *range(300)]))
            self.assertEqual(
                pool.ranks(index, range(300)), [full.index(i) for i in range(300)]
            )
        self.assertEqual(pool.coverage([1023, 1024, 0, 2048])[:3], [1, 3, 4])
        self.assertEqual(pool.coverage([65536, 0, 1, 2]), [0] * 7)

    def test_pool_records(self):
        prompts = {x for items in pool.CASES.values() for x in items}
        self.assertEqual(len(prompts), 120)
        for split in (learned.TRAIN, learned.TEST):
            self.assertTrue(prompts.isdisjoint(t for _, _, t in learned.prompts(split)))
        result = pools.report(pools.read(), reps=0)
        self.assertEqual(result["pooled"]["max"], 15360)
        self.assertEqual(
            pools.chart(result),
            (pools.RECORDS.parents[3] / "assets" / "ghost-pool.svg").read_text(),
        )

    def test_learned_evidence(self):
        logs = list(map(json.loads, pilot.RECORDS.read_text().splitlines()))
        result = pilot.summarize(pilot.read(logs))["all"]
        self.assertEqual(result["roots"], 528)
        self.assertLessEqual(result["prefix"]["learned"], result["ceiling"])
        with self.assertRaises(ValueError):
            pilot.read(logs[:-1])
        next(r for r in logs if r["phase"] == "quality")["ceiling"] = -1
        with self.assertRaises(ValueError):
            pilot.read(logs)

    def test_learned_contract(self):
        train, test = [
            [text for _, _, text in learned.prompts(split)]
            for split in (learned.TRAIN, learned.TEST)
        ]
        self.assertEqual((len(train), len(test), len(set(train + test))), (36, 12, 48))
        labels = [[90, 3, 3, 1, 2], [80, 3, 2, 1, 4]]
        self.assertEqual(learned.shortlist(labels), [3, 1, 2, 4])
        self.assertEqual(learned.modes(labels)[80], [3, 2, 1, 4])
        self.assertEqual(learned.matches([], [17]), 0)
        self.assertEqual(learned.matches([1, 2], [1, 8, 7]), 1)
        self.assertEqual(learned.matches([1, 2], [1, 2, 7]), 2)

    def test_ghost_prefix_only(self):
        # Four future IDs are required, but only from an earlier occurrence.
        # A current repeated ID may be the final (already known) source ID.
        self.assertEqual(ghost.retrieve([1, 2, 3, 4, 2], [[1]] * 4), ({}, []))
        choices, paths = ghost.retrieve([1, 2, 3, 4, 5, 2], [[1]] * 5)
        self.assertEqual(paths, [[3, 4, 5, 2]])
        self.assertEqual(choices["feature"], paths[0])
        self.assertEqual(ghost.accepted(paths[0], [3, 9, 5, 2]), 1)
        self.assertEqual(ghost.accepted(paths[0], paths[0]), 4)
        with self.assertRaises(ValueError):
            ghost.retrieve([1, 2], [[1], [1]])
        for vector in ([0], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                ghost.unit(vector)

    def test_ghost_alignment_and_ties(self):
        history = [8, 7, 1, 2, 3, 4, 6, 7, 5, 4, 3, 2, 8, 7]
        features = [[1, 0]] * (len(history) - 1)
        choices, _ = ghost.retrieve(history, features)
        self.assertEqual(choices["suffix"], [1, 2, 3, 4])
        self.assertEqual(choices["recent"], [5, 4, 3, 2])
        self.assertEqual(choices["feature"], choices["recent"])
        features[6] = [0, 1]  # input immediately BEFORE the second seven
        choices, _ = ghost.retrieve(history, features)
        self.assertEqual(choices["feature"], [1, 2, 3, 4])

    def test_crucible_balance(self):
        turns = [crucible.order(i) for i in range(1, 5)]
        for column in zip(*turns, strict=True):
            self.assertCountEqual(column, crucible.ARMS)
        self.assertCountEqual(
            [pair for turn in turns for pair in pairwise(turn)],
            permutations(crucible.ARMS, 2),
        )

    def test_crucible_evidence(self):
        rows = list(map(json.loads, crucible_report.RECORDS.read_text().splitlines()))
        result = crucible_report.summarize(rows)
        self.assertEqual(set(result["projection_ms"]), set(range(1, 7)))
        self.assertEqual(len(result["calls"]), 4)
        self.assertLess(result["coarse"]["winners"], 210)
        ElementTree.fromstring(crucible_report.chart(result))
        for broken in (rows[:-1], rows + [rows[-1]]):
            with self.assertRaises(ValueError):
                crucible_report.summarize(broken)
        # Exclude the first round from time estimates, not from identity checks.
        first = next(row for row in rows if row.get("case") == "cache")
        first["wall_ms"] *= 20
        self.assertEqual(result, crucible_report.summarize(rows))
        first["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            crucible_report.summarize(rows)

    def test_shortlist_partition(self):
        for striped in (False, True):
            seen = bytearray(248320)
            for block in range(256):
                for wave in range(8):
                    seed = block * 256 + wave * (1 if striped else 32)
                    ids = bucket(seed, striped)
                    self.assertIn(len(ids), (96, 128))
                    self.assertEqual(ids, bucket(ids[-1], striped))
                    self.assertTrue(all(token % 65536 // 256 == block for token in ids))
                    for token in ids:
                        seen[token] += 1
            self.assertEqual(seen, b"\1" * 248320)
        for bad in (-1, 248320, False):
            with self.assertRaises(ValueError):
                bucket(bad)

    def test_tree_rows_and_live_bonus(self):
        plan = Plan([[1, 2, 3], [1, 2, 4], [1, 2, 4, 2], [1, 2, 3]])
        self.assertEqual(plan.parents, [-1, 0, 1, 1, 3])
        self.assertEqual(plan.leaves, [2, 3, 4, 2])
        self.assertEqual(plan.paths[4], [0, 1, 3, 4])
        wins = [2, 4, 888, 2, 77]
        self.assertEqual(plan.select(wins, 8, set()), (4, [2, 4, 2, 77]))
        self.assertEqual(plan.select(wins, 8, {4}), (1, [2, 4]))
        self.assertEqual(plan.select(wins, 1, set()), (0, [2]))
        self.assertEqual(plan.select([42] * 5, 8, set()), (0, [42]))

    def test_tree_guards(self):
        for bad in (
            [],
            [[]],
            [[1], [2]],
            [[True]],
            [[-1]],
            [[248320]],
            [list(range(16))],
        ):
            with self.assertRaises(ValueError):
                Plan(bad)
        plan = Plan([list(range(15))])
        self.assertEqual(plan.depth, 15)
        with self.assertRaises(ValueError):
            plan.select([], 1, set())
        with self.assertRaises(ValueError):
            score(type("E", (), {"history": range(2048)})(), plan, 2034, 0)

    def test_tree_matches_replay(self):
        for split in range(1, 5):
            a = list(range(5))
            b = a[:split] + list(range(10, 15 - split))
            for branches in ([a, b], [b, a]):
                plan = Plan(branches)
                for chosen in branches:
                    wins = [99] * plan.n
                    for i in range(len(chosen) - 1):
                        wins[plan.paths[plan.leaves[branches.index(chosen)]][i]] = (
                            chosen[i + 1]
                        )
                    pairs = [
                        (path[1:], [wins[j] for j in plan.paths[last]])
                        for path, last in zip(branches, plan.leaves, strict=True)
                    ]
                    for budget in range(1, 7):
                        last, out = plan.select(wins, budget, set())
                        self.assertEqual(out, resolve(pairs, budget, set()))
                        self.assertEqual(
                            [plan.tokens[i] for i in plan.paths[last]], [0, *out[:-1]]
                        )

    def test_balanced_orders(self):
        turns = [order(i) for i in range(1, 5)]
        for row in [*turns, *zip(*turns, strict=True)]:
            self.assertCountEqual(row, ARMS)
        self.assertEqual(
            Counter(pair for row in turns for pair in pairwise(row)),
            Counter(permutations(ARMS, 2)),
        )

    def test_branch_selection(self):
        paths = [([2, 4], [3, 4, 99]), ([3, 5], [3, 5, 7])]
        for plan in (paths, paths[::-1]):
            self.assertEqual(resolve(plan, 9, set()), [3, 5, 7])
            self.assertEqual(resolve(plan, 1, set()), [3])
            self.assertEqual(resolve(plan, 9, {5}), [3, 5])
            self.assertEqual(resolve(plan, 9, {3}), [3])
        self.assertEqual(resolve(paths[:1], 9, set()), [3])

    def test_shared_prefix(self):
        paths = [([2, 4], [2, 5, 99]), ([2, 5], [2, 5, 7])]
        self.assertEqual(resolve(paths, 9, set()), [2, 5, 7])
        with self.assertRaises(ValueError):
            resolve(paths + [([2], [2, 6])], 9, set())
        with self.assertRaises(ValueError):
            resolve([([2], [2])], 2, set())

    def test_every_rejection_depth(self):
        draft = list(range(1, 16))
        for k in range(16):
            answers = draft[:k] + [42] * (16 - k)
            self.assertEqual(resolve([(draft, answers)], 16, set()), draft[:k] + [42])


if __name__ == "__main__":
    unittest.main()
