"""Dogrudan tasi/takas onerilerinde ikinci nesil belirsizlik ve sekil korumasi birim testleri."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core import Code, _cell_shape, _shape_gap, compare, prepare  # noqa: E402


def _basis(dim: int) -> np.ndarray:
    v = np.zeros(31, dtype=np.float32)
    v[dim] = 1.0
    return v


def _mix(a: np.ndarray, b: np.ndarray, cos_dist: float) -> np.ndarray:
    c = 1.0 - float(cos_dist)
    s = math.sqrt(max(0.0, 1.0 - c * c))
    v = c * a + s * b
    return (v / np.linalg.norm(v)).astype(np.float32)


def _blank_board() -> np.ndarray:
    return np.full((288, 384, 3), 236, dtype=np.uint8)


def _draw_slot(board: np.ndarray, slot: int, kind: str, *, dx: int = 0, dy: int = 0, angle: float = 0.0, light: float = 1.0) -> None:
    r, c = divmod(slot, 4)
    tile = np.full((96, 96, 3), 236, dtype=np.uint8)
    img = np.zeros((96, 96, 3), dtype=np.uint8)
    mask = np.zeros((96, 96), dtype=np.uint8)
    if kind == "bar":
        cv2.rectangle(img, (24, 41), (72, 55), (45, 55, 170), -1)
        cv2.rectangle(mask, (24, 41), (72, 55), 255, -1)
    elif kind == "ring":
        cv2.circle(img, (48, 48), 24, (45, 55, 170), -1, cv2.LINE_AA)
        cv2.circle(mask, (48, 48), 24, 255, -1, cv2.LINE_AA)
        cv2.circle(img, (48, 48), 14, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(mask, (48, 48), 14, 0, -1, cv2.LINE_AA)
    else:
        cv2.circle(img, (48, 48), 10, (45, 55, 170), -1, cv2.LINE_AA)
        cv2.circle(mask, (48, 48), 10, 255, -1, cv2.LINE_AA)
    rot = cv2.getRotationMatrix2D((48, 48), angle, 1.0)
    rot[:, 2] += np.array([dx, dy], dtype=np.float32)
    wb = cv2.warpAffine(img, rot, (96, 96), borderValue=(0, 0, 0))
    wm = cv2.warpAffine(mask, rot, (96, 96), borderValue=0).astype(np.float32) / 255.0
    out = tile.astype(np.float32) * (1.0 - wm[:, :, None]) + wb.astype(np.float32) * wm[:, :, None]
    out = np.clip(out * light, 0, 255).astype(np.uint8)
    board[r * 96 : (r + 1) * 96, c * 96 : (c + 1) * 96] = out


class DirectActionSafetyTests(unittest.TestCase):
    def test_ambiguous_similar_extra_never_proposes_false_relocation(self):
        occ_ref = np.array([True, True, False] + [False] * 9, dtype=bool)
        f_ref = np.stack([_basis(i) for i in range(12)], axis=0)
        ref = Code(occ_ref, f_ref)

        # A1 missing, A3 extra with a different part at d=0.14 (> 0.08)
        occ_now = np.array([False, True, True] + [False] * 9, dtype=bool)
        f_now = f_ref.copy()
        f_now[2] = _mix(_basis(0), _basis(20), 0.14)
        res = compare(ref, Code(occ_now, f_now))
        self.assertFalse(any("taşıyın" in a for a in res["actions"]))
        self.assertIn("A1 gözüne eksik parçayı ekleyin.", res["actions"])
        self.assertIn("A3 gözündeki fazla parçayı çıkarın.", res["actions"])

    def test_extra_near_tie_with_ok_slot_blocks_false_relocation(self):
        occ_ref = np.array([True, True, False] + [False] * 9, dtype=bool)
        f_ref = np.stack([_basis(i) for i in range(12)], axis=0)
        # Slot A2 (ok) is visually close to slot A1 (missing) at d=0.12
        f_ref[1] = _mix(_basis(0), _basis(1), 0.12)
        ref = Code(occ_ref, f_ref)

        occ_now = np.array([False, True, True] + [False] * 9, dtype=bool)
        f_now = f_ref.copy()
        # Extra part in A3 sits at d=0.05 from ref[A1] and d=0.07 from ok-slot ref[A2] (1.5 * 0.05 > 0.07)
        f_now[2] = _mix(_basis(0), _basis(1), 0.05)
        res = compare(ref, Code(occ_now, f_now))
        self.assertFalse(any("taşıyın" in a for a in res["actions"]))

    def test_tight_true_match_not_vetoed_by_distant_ok_slot(self):
        occ_ref = np.array([True, True, True, False] + [False] * 8, dtype=bool)
        f_ref = np.stack([_basis(i) for i in range(12)], axis=0)
        # OK slot A3 sits at d=0.035 from A1, while true swap A1<->A2 has d=0.005 (7x closer!)
        f_ref[2] = _mix(_basis(0), _basis(2), 0.035)
        ref = Code(occ_ref, f_ref)

        f_now = f_ref.copy()
        f_now[0] = _mix(_basis(1), _basis(20), 0.005)
        f_now[1] = _mix(_basis(0), _basis(21), 0.005)
        res = compare(ref, Code(occ_ref, f_now))
        self.assertEqual(res["actions"], ["A1 ile A2 parçalarının yerini değiştirin."])

    def test_ambiguous_similar_wrong_pair_never_proposes_false_swap(self):
        occ = np.array([True, True] + [False] * 10, dtype=bool)
        f_ref = np.stack([_basis(i) for i in range(12)], axis=0)
        ref = Code(occ, f_ref)

        f_now = f_ref.copy()
        # Two distinct wrong parts at d=0.15 (> 0.14) -> must fall back to manual compare
        f_now[0] = _mix(_basis(1), _basis(21), 0.15)
        f_now[1] = _mix(_basis(0), _basis(22), 0.15)
        res = compare(ref, Code(occ, f_now))
        self.assertFalse(any("yerini değiştirin" in a for a in res["actions"]))
        self.assertEqual(
            res["actions"],
            ["A1 parçasını referansla karşılaştırın.", "A2 parçasını referansla karşılaştırın."],
        )

    def test_three_cycle_recovered_but_open_chain_never_closed(self):
        occ = np.array([True, True, True, True] + [False] * 8, dtype=bool)
        f_ref = np.stack([_basis(i) for i in range(12)], axis=0)
        # OK slot A4 at d=0.04 from A1 prevents permutation_cycles (3*d+0.03), but closed 3-cycle recovers cleanly
        f_ref[3] = _mix(_basis(0), _basis(3), 0.04)
        ref = Code(occ, f_ref)

        f_now = f_ref.copy()
        f_now[1] = _mix(_basis(0), _basis(20), 0.01)
        f_now[2] = _mix(_basis(1), _basis(21), 0.01)
        f_now[0] = _mix(_basis(2), _basis(22), 0.01)
        res = compare(ref, Code(occ, f_now))
        self.assertEqual(
            res["actions"],
            ["A1 ile A2 parçalarının yerini değiştirin.", "A2 ile A3 parçalarının yerini değiştirin."],
        )

        # Break the cycle (open chain: slot A1 gets unrelated part) -> zero swaps proposed
        f_open = f_now.copy()
        f_open[0] = _basis(25)
        res_open = compare(ref, Code(occ, f_open))
        self.assertFalse(any("yerini değiştirin" in a for a in res_open["actions"]))

    def test_true_unambiguous_relocation_preserved(self):
        occ_ref = np.array([True, True, False] + [False] * 9, dtype=bool)
        f_ref = np.stack([_basis(i) for i in range(12)], axis=0)
        ref = Code(occ_ref, f_ref)

        occ_now = np.array([False, True, True] + [False] * 9, dtype=bool)
        f_now = f_ref.copy()
        f_now[2] = _mix(_basis(0), _basis(20), 0.04)
        res = compare(ref, Code(occ_now, f_now))
        self.assertEqual(res["actions"], ["A3 parçasını A1 gözüne taşıyın."])

    def test_cell_shape_invariant_to_shift_rotation_lighting_and_rejects_distinct_shape(self):
        b_ref = _blank_board()
        _draw_slot(b_ref, 0, "bar")
        ink_ref = (1.0 - prepare(b_ref))[0]
        sh_ref = _cell_shape(ink_ref, 0)

        # Same bar shifted (+6, -5), rotated 135 deg, darkened 0.65x -> must stay well inside move thresholds
        b_same = _blank_board()
        _draw_slot(b_same, 2, "bar", dx=6, dy=-5, angle=135.0, light=0.65)
        ink_same = (1.0 - prepare(b_same))[0]
        uw1_same, srad_same = _shape_gap(sh_ref, _cell_shape(ink_same, 2))
        self.assertLess(uw1_same, 0.026)
        self.assertLess(srad_same, 0.016)

        # Distinct ring part with artificially close embedding -> shape guard must reject false relocation
        b_diff = _blank_board()
        _draw_slot(b_diff, 2, "ring")
        ink_diff = (1.0 - prepare(b_diff))[0]

        occ_ref = np.array([True, False, False] + [False] * 9, dtype=bool)
        occ_now = np.array([False, False, True] + [False] * 9, dtype=bool)
        f_ref = np.stack([_basis(i) for i in range(12)], axis=0)
        f_now = f_ref.copy()
        f_now[2] = _mix(_basis(0), _basis(20), 0.02)

        res_same = compare(Code(occ_ref, f_ref, ink_ref), Code(occ_now, f_now, ink_same))
        self.assertEqual(res_same["actions"], ["A3 parçasını A1 gözüne taşıyın."])

        res_diff = compare(Code(occ_ref, f_ref, ink_ref), Code(occ_now, f_now, ink_diff))
        self.assertFalse(any("taşıyın" in a for a in res_diff["actions"]))


if __name__ == "__main__":
    unittest.main()
