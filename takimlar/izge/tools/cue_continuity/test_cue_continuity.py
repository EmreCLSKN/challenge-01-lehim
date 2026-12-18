import unittest
import cue_continuity as api


class Checks(unittest.TestCase):
    def test_missing(self):
        self.assertEqual(api.spans([(i, 300 * i, 1) for i in (1, 2, 4, 5)]), [300, 300])

    def test_overlap(self):
        self.assertEqual(api.spans([(1, 0, 1), (2, 300, 2), (3, 600, 1)]), [0, 0])

    def test_duplicate(self):
        self.assertEqual(api.spans([(1, 0, 1), (1, 300, 1), (2, 600, 1)]), [0, 0])
