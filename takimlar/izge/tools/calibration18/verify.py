"""Recompute Barn-v1 calibration totals without loading any images."""
import json
from pathlib import Path
import unittest


def summarize(rows):
    seen = set()
    totals = [0] * 5
    for key, primary, blind, matched, agreed, credit in rows:
        counts = (primary, blind, matched, agreed, credit)
        if key in seen or any(type(v) is not int or v < 0 for v in counts):
            raise ValueError("Duplicate calibration or invalid count")
        if not agreed <= matched <= min(primary, blind) or credit:
            raise ValueError("Invalid pairing or production credit")
        seen.add(key)
        for i, value in enumerate((matched, agreed, matched - agreed,
                                   primary - matched, blind - matched)):
            totals[i] += value
    return totals


class Audit(unittest.TestCase):
    def test_snapshot(self):
        data = json.loads(Path(__file__).with_name("counts.json").read_text())
        self.assertEqual(summarize(data["rows"]), data["totals"])

    def test_unmatched(self):
        self.assertEqual(summarize([[1, 3, 4, 2, 1, 0]]), [2, 1, 1, 1, 2])

    def test_reject(self):
        row = [1, 3, 4, 2, 1, 0]
        for rows in ([row, row], [[1, 2, 1, 2, 1, 0]], [[1, 3, 4, 2, 1, 1]],
                     [[1, 2, 2, 1, 2, 0]], [[1, 2, 2, -1, 0, 0]]):
            with self.assertRaises(ValueError):
                summarize(rows)


if __name__ == "__main__":
    unittest.main()
