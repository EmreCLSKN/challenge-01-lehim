import unittest
import split_audit as api


class Checks(unittest.TestCase):
    row = dict(kind="original", split="train", key="a", group="g", accepted=True)

    def test_dedup(self):
        self.assertEqual(
            api.audit([self.row, self.row, dict(kind="review"), dict(kind="revision")]),
            (1, 1),
        )

    def test_leak(self):
        with self.assertRaises(ValueError):
            api.audit([self.row, dict(self.row, key="b", split="test")])

    def test_hold(self):
        self.assertEqual(api.audit([dict(self.row, accepted=False)]), (1, 0))
