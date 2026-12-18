import unittest
import teacher_support as api


class Checks(unittest.TestCase):
    def test_cells(self):
        self.assertEqual(
            api.weights([("a", 1, 0), ("a", 1, 1), ("b", 1, 0), ("a", 0, 1)]),
            [0.75, 1.25, 1, 1],
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            api.weights([("a", 0, float("nan"))])
