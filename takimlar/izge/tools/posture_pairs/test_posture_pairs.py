import unittest
import posture_pairs as api


class Checks(unittest.TestCase):
    def test_persistence(self):
        a = dict(p=0, q=1)
        b = dict(p=1, q=0)
        c = dict(q=1, p=1)
        self.assertEqual(api.compare(a, b, c, c, c), (2, 1, 1))

    def test_alignment(self):
        with self.assertRaises(ValueError):
            api.compare({"a": 1}, {}, {}, {}, {})
