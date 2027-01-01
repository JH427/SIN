"""Offline regression checks; no ROCm runtime, Git or model needed."""

import hashlib
import json
import unittest

from . import __main__ as stack
from . import gpu


class GPUPlanTests(unittest.TestCase):
    def test_wire(self):
        for parent in stack.examples().values():
            lines = gpu.encode(parent).splitlines()
            n, slots = map(int, lines[0].split())
            self.assertEqual(n, len(parent))
            self.assertEqual(len(lines), n + 1)
            rows = [list(map(int, x.split())) for x in lines[1:]]
            self.assertEqual(tuple(x[0] for x in rows), parent)
            self.assertEqual(sorted(x[1] for x in rows), list(range(n)))
            live = [-2] * slots
            for _, row, src, dst in rows:
                self.assertTrue(-1 <= src < slots and 0 <= dst < slots)
                self.assertEqual(-1 if src == -1 else live[src], parent[row])
                live[dst] = row

    def test_reject_invalid_records(self):
        valid = ["time 1 2 3 4"] * 6 + ["commit 0 1", "commit 1 2"]
        for idx, change in [
            (0, "time nan 1 2 3"),
            (4, "time 1 2 3"),
            (6, "commit 0 2"),
            (7, "commit 0 1"),
        ]:
            rows = valid.copy()
            rows[idx] = change
            with self.assertRaises(ValueError):
                gpu.receipt("pair", (-1, 0), iter(rows))
        with self.assertRaises(StopIteration):
            gpu.receipt("pair", (-1, 0), iter(valid[:-1]))

    def test_saved_run(self):
        meta, *rows = map(json.loads, (gpu.HERE / "gpu.jsonl").read_text().splitlines())
        self.assertEqual(meta["target"], "gfx1151")
        self.assertEqual(meta["fields"], list(gpu.FIELDS))
        self.assertTrue(meta["fault_detected"] and meta["all_exact"])
        self.assertEqual(
            meta["reference_sha256"],
            hashlib.sha256(gpu.reference().encode()).hexdigest(),
        )
        self.assertEqual(
            meta["proof_sha256"],
            hashlib.sha256((gpu.HERE / "proof.hip").read_bytes()).hexdigest(),
        )
        fixtures = stack.examples()
        self.assertEqual([r["shape"] for r in rows], list(fixtures))
        for row in rows:
            parent = fixtures[row["shape"]]
            depths = []
            for p in parent:
                depths.append(1 if p == -1 else depths[p] + 1)
            lines = ["time " + " ".join(map(str, t)) for t in row["trials"]]
            lines.extend(f"commit {i} {d}" for i, d in enumerate(depths))
            self.assertEqual(row, gpu.receipt(row["shape"], parent, iter(lines)))
            self.assertEqual(
                row["stack_bytes"],
                (120 + 2 * row["slots"]) * 2**20 + len(parent) * 744960,
            )
            self.assertEqual(row["all_replay_updates"], 30 * sum(depths))
        self.assertEqual(sum(r["commits"] for r in rows), 67)
        self.assertEqual(sum(r["state_bytes_per_phase"] for r in rows), 67 * 60 * 2**20)


if __name__ == "__main__":
    unittest.main()
