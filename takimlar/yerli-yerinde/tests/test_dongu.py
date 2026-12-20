"""Permutation cycle detection, ordered k-1 swap plans, and simulation checks."""
import itertools
from pathlib import Path
import re
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core import (  # noqa: E402
    Code,
    Engine,
    GRID,
    compare,
    cycle_swaps,
    demo,
    permutation_cycles,
    reciprocal_swaps,
)

SWAP_RE = re.compile(r"^([A-C][1-4]) ile ([A-C][1-4]) parçalarının yerini değiştirin\.$")
MOVE_RE = re.compile(r"^([A-C][1-4]) parçasını ([A-C][1-4]) gözüne taşıyın\.$")


def split_blocks(grid):
    return grid.reshape(3, 192, 4, 192, 3).transpose(0, 2, 1, 3, 4).reshape(12, 192, 192, 3)


def join_blocks(blocks):
    return blocks.reshape(3, 4, 192, 192, 3).transpose(0, 2, 1, 3, 4).reshape(576, 768, 3)


def permute_slots(items, cycles):
    """Apply cycles c0 -> c1 -> ... -> c_{k-1} -> c0 (item from c_t moves to c_{(t+1)%k})."""
    out = list(items)
    for cycle in cycles:
        k = len(cycle)
        for t in range(k):
            out[cycle[(t + 1) % k]] = items[cycle[t]]
    return out


def permute_blocks(blocks, cycles):
    out = blocks.copy()
    for cycle in cycles:
        k = len(cycle)
        for t in range(k):
            out[cycle[(t + 1) % k]] = blocks[cycle[t]]
    return out


def simulate_actions(board, actions):
    """Apply parsed Turkish swap/move actions in exact order on a copy of board."""
    state = list(board)
    for text in actions:
        m_swap = SWAP_RE.match(text)
        if m_swap:
            a = GRID.index(m_swap.group(1))
            b = GRID.index(m_swap.group(2))
            state[a], state[b] = state[b], state[a]
            continue
        m_move = MOVE_RE.match(text)
        if m_move:
            src = GRID.index(m_move.group(1))
            dst = GRID.index(m_move.group(2))
            if state[src] is None or state[dst] is not None:
                raise AssertionError(f"Geçersiz taşıma adımı: {text}")
            state[dst], state[src] = state[src], None
            continue
        raise AssertionError(f"Simüle edilemeyen eylem: {text}")
    return state


def apply_actions_to_blocks(blocks, actions):
    out = blocks.copy()
    for text in actions:
        m_swap = SWAP_RE.match(text)
        if m_swap:
            a = GRID.index(m_swap.group(1))
            b = GRID.index(m_swap.group(2))
            out[[a, b]] = out[[b, a]]
            continue
        m_move = MOVE_RE.match(text)
        if m_move:
            src = GRID.index(m_move.group(1))
            dst = GRID.index(m_move.group(2))
            out[[dst, src]] = out[[src, dst]]
            continue
        raise AssertionError(f"Bloklara uygulanamayan eylem: {text}")
    return out


def unit_rows(n=12):
    return np.eye(n, dtype=np.float32)


class OnnxCycleChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Engine("opencv")
        cls.ref, cls.cur = demo("ok")
        cls.ref_code = cls.net.encode(cls.ref)
        cls.blocks = split_blocks(cls.cur)
        cls.occupied = [i for i, occ in enumerate(cls.ref_code.occupied) if occ]
        cls.empty = [i for i, occ in enumerate(cls.ref_code.occupied) if not occ]
        cls.ref_board = [i if occ else None for i, occ in enumerate(cls.ref_code.occupied)]

    def test_all_330_three_cycles_and_simulation(self):
        self.assertEqual(len(self.occupied), 11)
        total = 0
        reencode_checked = 0
        for a, b, c in itertools.combinations(self.occupied, 3):
            for cycle in ((a, b, c), (a, c, b)):
                total += 1
                tiles = permute_blocks(self.blocks, [cycle])
                board = permute_slots(self.ref_board, [cycle])
                result = compare(self.ref_code, self.net.encode(join_blocks(tiles)))

                wrong_slots = {
                    GRID.index(cell["slot"])
                    for cell in result["cells"]
                    if cell["state"] == "wrong"
                }
                non_ok = {
                    GRID.index(cell["slot"])
                    for cell in result["cells"]
                    if cell["state"] != "ok"
                }
                self.assertFalse(result["ok"])
                self.assertEqual(non_ok, set(cycle))
                self.assertEqual(wrong_slots, set(cycle))
                self.assertEqual(len(result["actions"]), 2)

                first_slot = min(GRID[i] for i in cycle)
                self.assertTrue(
                    result["actions"][0].startswith(f"{first_slot} ile "),
                    f"İlk adım alfabetik ilk gözle başlamalı: {result['actions']}",
                )
                solved = simulate_actions(board, result["actions"])
                self.assertEqual(solved, self.ref_board)
                self.assertNotEqual(
                    simulate_actions(board, list(reversed(result["actions"]))),
                    self.ref_board,
                )

                if total % 27 == 1:
                    fixed_blocks = apply_actions_to_blocks(tiles, result["actions"])
                    recheck = compare(self.ref_code, self.net.encode(join_blocks(fixed_blocks)))
                    self.assertTrue(recheck["ok"])
                    self.assertEqual(recheck["actions"], [])
                    reencode_checked += 1

        self.assertEqual(total, 330)
        self.assertGreaterEqual(reencode_checked, 12)

    def test_all_66_pair_exchanges_and_relocations_simulated(self):
        total = 0
        for i, j in itertools.combinations(range(len(GRID)), 2):
            total += 1
            tiles = permute_blocks(self.blocks, [(i, j)])
            board = permute_slots(self.ref_board, [(i, j)])
            result = compare(self.ref_code, self.net.encode(join_blocks(tiles)))
            self.assertFalse(result["ok"])
            self.assertEqual(len(result["actions"]), 1)
            self.assertEqual(simulate_actions(board, result["actions"]), self.ref_board)
        self.assertEqual(total, 66)

    def test_four_plus_and_disjoint_cycles_on_onnx(self):
        occ = self.occupied
        cases = [
            ("4-cycle", [(occ[0], occ[2], occ[5], occ[8])], 3),
            ("5-cycle", [(occ[1], occ[4], occ[7], occ[10], occ[2])], 4),
            ("11-cycle", [tuple(occ)], 10),
            ("disjoint-3+2", [(occ[0], occ[3], occ[6]), (occ[1], occ[8])], 3),
            ("disjoint-3+3", [(occ[0], occ[2], occ[4]), (occ[5], occ[7], occ[10])], 4),
        ]
        for label, cycles, expected_swaps in cases:
            with self.subTest(case=label):
                tiles = permute_blocks(self.blocks, cycles)
                board = permute_slots(self.ref_board, cycles)
                result = compare(self.ref_code, self.net.encode(join_blocks(tiles)))
                self.assertFalse(result["ok"])
                self.assertEqual(len(result["actions"]), expected_swaps)
                self.assertEqual(simulate_actions(board, result["actions"]), self.ref_board)
                fixed_blocks = apply_actions_to_blocks(tiles, result["actions"])
                recheck = compare(self.ref_code, self.net.encode(join_blocks(fixed_blocks)))
                self.assertTrue(recheck["ok"])

        # 3-cycle + empty-slot relocation simultaneously
        empty_slot = self.empty[0]
        moved_slot = occ[9]
        cyc = (occ[0], occ[2], occ[4])
        tiles = permute_blocks(self.blocks, [cyc, (moved_slot, empty_slot)])
        board = permute_slots(self.ref_board, [cyc, (moved_slot, empty_slot)])
        result = compare(self.ref_code, self.net.encode(join_blocks(tiles)))
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["actions"]), 3)
        self.assertEqual(simulate_actions(board, result["actions"]), self.ref_board)
        fixed_blocks = apply_actions_to_blocks(tiles, result["actions"])
        self.assertTrue(compare(self.ref_code, self.net.encode(join_blocks(fixed_blocks)))["ok"])


class CycleUnitChecks(unittest.TestCase):
    def test_non_closing_open_chain_rejected(self):
        # 0 -> 1 -> 2, while slot 0 holds an unseen foreign part (chain never closes)
        feats = np.eye(13, dtype=np.float32)
        occ = np.ones(12, dtype=bool)
        ref = Code(occ.copy(), feats[:12].copy())
        now_feats = feats[:12].copy()
        now_feats[1] = feats[0]
        now_feats[2] = feats[1]
        now_feats[0] = feats[12]  # foreign part
        now = Code(occ.copy(), now_feats)
        dist = np.clip(1.0 - ref.features @ now.features.T, 0.0, 2.0)

        self.assertEqual(permutation_cycles(dist, occ, occ), [])
        res = compare(ref, now)
        self.assertFalse(res["ok"])
        self.assertTrue(all("yerini değiştirin" not in a for a in res["actions"]))
        self.assertEqual(len(res["actions"]), 3)
        self.assertTrue(all("referansla karşılaştırın" in a for a in res["actions"]))

    def test_cycle_with_empty_slot_rejected_and_relocation_preserved(self):
        feats = unit_rows(12)
        ref_occ = np.ones(12, dtype=bool)
        ref_occ[9] = False
        now_occ = ref_occ.copy()
        # Slot 0's part goes to slot 1, slot 1's part goes to empty slot 9, slot 0 becomes empty
        now_occ[0] = False
        now_occ[9] = True
        now_feats = feats.copy()
        now_feats[1] = feats[0]
        now_feats[9] = feats[1]
        ref = Code(ref_occ, feats)
        now = Code(now_occ, now_feats)
        dist = np.clip(1.0 - ref.features @ now.features.T, 0.0, 2.0)

        self.assertEqual(permutation_cycles(dist, ref_occ, now_occ), [])
        res = compare(ref, now)
        self.assertTrue(all("yerini değiştirin" not in a for a in res["actions"]))

        # Simple 1-part relocation into an empty slot must still work
        occ_before = np.zeros(12, dtype=bool)
        occ_before[0] = True
        occ_after = np.zeros(12, dtype=bool)
        occ_after[5] = True
        moved_feats = feats.copy()
        moved_feats[5] = feats[0]
        rel = compare(Code(occ_before, feats), Code(occ_after, moved_feats))
        self.assertEqual(len(rel["actions"]), 1)
        self.assertIn("taşıyın", rel["actions"][0])
        board_before = [0 if i == 0 else None for i in range(12)]
        board_after = [0 if i == 5 else None for i in range(12)]
        self.assertEqual(simulate_actions(board_after, rel["actions"]), board_before)

    def test_ambiguous_duplicate_and_low_margin_rejected(self):
        occ = np.ones(12, dtype=bool)

        # 1) Duplicate/identical parts in a 3-cycle
        feats = unit_rows(12)
        feats[1] = feats[0]  # duplicate part
        ref = Code(occ.copy(), feats)
        now_feats = feats.copy()
        now_feats[1], now_feats[2], now_feats[0] = feats[0], feats[1], feats[2]
        now = Code(occ.copy(), now_feats)
        dist = np.clip(1.0 - ref.features @ now.features.T, 0.0, 2.0)
        self.assertEqual(permutation_cycles(dist, occ, occ), [])

        # 2) Low-margin competing candidate (d=0.05, competing=0.10 => 3*0.05+0.03=0.18 > 0.10)
        dist_low = np.ones((12, 12), dtype=np.float32)
        np.fill_diagonal(dist_low, 0.0)
        for u, v in ((0, 1), (1, 2), (2, 0)):
            dist_low[u, u] = 0.6
            dist_low[u, v] = 0.05
        dist_low[0, 2] = 0.10  # breaks margin on row 0
        self.assertEqual(permutation_cycles(dist_low, occ, occ), [])

        # 3) High edge distance (d=0.09 > 0.08) even with huge margin
        dist_far = np.ones((12, 12), dtype=np.float32)
        np.fill_diagonal(dist_far, 0.0)
        for u, v in ((0, 1), (1, 2), (2, 0)):
            dist_far[u, u] = 0.8
            dist_far[u, v] = 0.09
        self.assertEqual(permutation_cycles(dist_far, occ, occ), [])

    def test_two_disjoint_and_four_plus_cycles_deterministic_order(self):
        occ = np.ones(12, dtype=bool)
        feats = unit_rows(12)
        ref = Code(occ.copy(), feats)
        ref_board = list(range(12))

        for cycles in (
            [(7, 3, 10, 1)],  # rotated input -> should start at 1 (A2)
            [(11, 8, 5, 2, 9, 4)],  # 6-cycle -> should start at 2 (A3)
            [(9, 4, 6), (2, 11)],  # two disjoint cycles -> sorted by min slot (2 then 4)
            [(10, 5, 8, 3), (7, 1, 11)],  # disjoint 4-cycle + 3-cycle -> sorted (1 then 3)
        ):
            with self.subTest(cycles=cycles):
                now_feats = np.stack(permute_slots(list(feats), cycles), axis=0)
                board = permute_slots(ref_board, cycles)
                res = compare(ref, Code(occ.copy(), now_feats))
                expected_swaps = sum(len(c) - 1 for c in cycles)
                self.assertEqual(len(res["actions"]), expected_swaps)
                self.assertEqual(simulate_actions(board, res["actions"]), ref_board)

                # Verify deterministic alphabetical first-slot ordering across cycles
                dist = np.clip(1.0 - ref.features @ now_feats.T, 0.0, 2.0)
                found = permutation_cycles(dist, occ, occ)
                self.assertEqual([c[0] for c in found], sorted(min(c) for c in cycles))
                for cyc in found:
                    self.assertEqual(cyc[0], min(cyc))
                    self.assertEqual(len(cycle_swaps(cyc)), len(cyc) - 1)
                if len(cycles) == 1 and len(cycles[0]) >= 3:
                    self.assertNotEqual(
                        simulate_actions(board, list(reversed(res["actions"]))),
                        ref_board,
                    )

    def test_negative_and_boundary_cases(self):
        feats = unit_rows(12)
        # All empty
        empty_occ = np.zeros(12, dtype=bool)
        res_empty = compare(Code(empty_occ, feats), Code(empty_occ, feats))
        self.assertTrue(res_empty["ok"])
        self.assertEqual(res_empty["actions"], [])

        # Single occupied slot
        one_occ = np.zeros(12, dtype=bool)
        one_occ[4] = True
        dist_one = np.clip(1.0 - feats @ feats.T, 0.0, 2.0)
        self.assertEqual(permutation_cycles(dist_one, one_occ, one_occ), [])

        # Intact board
        full_occ = np.ones(12, dtype=bool)
        res_ok = compare(Code(full_occ, feats), Code(full_occ, feats))
        self.assertTrue(res_ok["ok"])
        self.assertEqual(res_ok["actions"], [])

        # Non-finite values in distance matrix
        bad_dist = np.full((12, 12), np.nan, dtype=np.float32)
        self.assertEqual(permutation_cycles(bad_dist, full_occ, full_occ), [])

        # Compatibility wrapper reciprocal_swaps yields only 2-cycles
        now_feats = np.stack(permute_slots(list(feats), [(0, 1, 2), (4, 7)]), axis=0)
        dist = np.clip(1.0 - feats @ now_feats.T, 0.0, 2.0)
        self.assertEqual(list(reciprocal_swaps(dist, full_occ, full_occ)), [(4, 7)])


if __name__ == "__main__":
    unittest.main()
