"""No hardware required; receipt order is part of the experiment."""

import json
import unittest
from pathlib import Path

from .cases import cases
from .report import ROOT, SIZES, edge, pairs, read


class QualificationTests(unittest.TestCase):
    def test_fixtures(self):
        prompts = ROOT.joinpath("language.txt").read_text().splitlines()
        for cohort in ("structured", "code"):
            items, count = cases(cohort)
            self.assertEqual((len(items), count), SIZES[cohort])
            prompts.extend(items)
        self.assertEqual(len(set(prompts)), 90)
        self.assertTrue(all(x.strip() for x in prompts))
        paths = json.loads((ROOT / "modules.json").read_text())
        self.assertEqual(len(set(paths.values())), 200)
        for name, value in paths.items():
            self.assertFalse(Path(name).is_absolute())
            self.assertNotIn("..", Path(name).parts)
            self.assertRegex(value, "^[0-9a-f]{64}$")

    def test_bad_receipts(self):
        trials = list(read(ROOT / "language.jsonl"))[:12]
        self.assertEqual(len(next(pairs(iter(trials), 1, 32))), 5)
        for variant in [trials[1:], trials[:-1], trials + trials[:1], trials[::-1]]:
            with self.assertRaises(ValueError):
                list(pairs(iter(variant), 1, 32))
        for patch in [
            {"wall": float("nan")},
            {"digest": "0" * 64},
            {"counters": [0, 0, 1, 0]},
            {"n": 0},
            {"turn": 0},
        ]:
            with self.assertRaises(ValueError):
                list(pairs(iter([*trials[:-1], trials[-1] | patch]), 1, 32))

    def test_trajectories(self):
        self.assertEqual(edge()["logits"], 127139840)

    def test_gate(self):
        from .gate import evaluate

        results = [
            {
                "name": name,
                "wall": {
                    "speed": True,
                    "protected_median": True,
                    "protected_p95": True,
                },
            }
            for name in SIZES
        ]
        self.assertTrue(evaluate(results)["general_screen"])
        with self.assertRaises(ValueError):
            evaluate(results[:-1])
        for field in ["speed", "protected_median", "protected_p95"]:
            results[-1]["wall"][field] = False
            self.assertFalse(evaluate(results)["general_screen"])
            results[-1]["wall"][field] = True
        del results[-1]["wall"]["protected_p95"]
        self.assertFalse(evaluate(results)["general_screen"])

    def test_chart(self):
        from xml.etree import ElementTree

        from .chart import chart

        svg = chart()
        ElementTree.fromstring(svg)
        self.assertEqual(
            svg, (ROOT.parents[2] / "assets/warp-qualification.svg").read_text()
        )
