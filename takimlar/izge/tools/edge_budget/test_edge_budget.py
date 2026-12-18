import unittest
import edge_budget as api


class Checks(unittest.TestCase):
    def test_boundary(self):
        self.assertEqual(
            api.summarize({"a": 0, "b": 1}, {"b": (520, 1), "a": (500, 1)}),
            dict(n=2, p50_ms=510, p95_ms=519, on_time=1, matched=1),
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            api.summarize({1: 1}, {1: (-1, 1)})
