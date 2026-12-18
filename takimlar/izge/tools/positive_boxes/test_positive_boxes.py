import unittest
import positive_boxes as api


class Checks(unittest.TestCase):
    def test_denominator(self):
        p = ("positive", [0, 1, 2, -1])
        self.assertEqual(
            api.positive_loss([p, ("ignore", [999] * 4), ("unlabeled", [])]), 0.625
        )

    def test_empty(self):
        self.assertIsNone(api.positive_loss([("ignore", [])]))

    def test_unresolved(self):
        with self.assertRaises(ValueError):
            api.positive_loss([("collision", [0] * 4)])
