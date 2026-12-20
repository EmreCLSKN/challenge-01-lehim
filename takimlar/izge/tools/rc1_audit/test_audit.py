"""Regression tests use aggregates only. Run directly from any working directory."""

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import audit
import figures


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.data = audit.load()
        self.board = self.data["board"]["systems"]
        self.detectors = self.data["teacher"]["models"]

    def reject(self):
        with self.assertRaises(ValueError):
            audit.audit(self.data)

    def test_observed_delta_reverses_for_small_objects(self):
        result = audit.audit(self.data)
        self.assertEqual(result["ws10_minus_ws9"], {"matched": -89, "small": 4, "lying": -11})
        self.assertAlmostEqual(result["teacher"]["WS10"]["equal"]["recall"], 2088 / 2685)
        self.assertEqual(result["teacher"]["WS5"]["fixed"]["proxy"], 2024 / 3644)

    def test_time_scopes(self):
        results = audit.audit(self.data)["board"]
        self.assertEqual(results["D3"]["largest_stage_p95"], "posture")
        self.assertEqual(results["WS5"]["largest_stage_p95"], "detector")
        self.assertEqual(results["D3"]["over_ms"], {500: 62, 1000: 0})
        self.assertEqual(results["WS5"]["over_ms"], {500: 76, 1000: 0})
        for n in audit.SYSTEMS:
            self.assertNotEqual(results[n]["p95_ms"],
                                sum(self.board[n]["stages_ms"][s]["p95"] for s in audit.STAGES))

    def test_separate_replay_populations(self):
        result = audit.audit(self.data)["replay"]
        self.assertEqual(result["D3"]["already_cached"], 715)
        self.assertEqual(result["WS5"]["already_cached"], 631)
        self.assertEqual(result["D3"]["most_overlap_with_all_windows"], "3+3")
        self.assertEqual(result["WS5"]["most_overlap_with_all_windows"], "4+2")

    def test_floor_is_a_ratio_not_a_rounded_percentage(self):
        # 2024 / 3645 and 2024 / 3644 both round to 56% but only the latter qualifies.
        self.detectors["WS5"]["equal"].update(matched=2024, missed=661, unjudged=1621)
        self.reject()

    def test_inconsistent_misses(self):
        self.detectors["WS9"]["fixed"]["missed"] += 1
        self.reject()

    def test_small_waterfall(self):
        self.detectors["WS10"]["small_stages"]["below_score"] += 1
        self.reject()

    def test_boolean_counts(self):
        self.detectors["WS10"]["fixed"]["ignored"] = True
        self.reject()

    def test_bad_pyramid_resolution(self):
        self.data["graphs"]["WS5"]["output"][-1] += 1
        self.reject()

    def test_shifted_epoch(self):
        self.data["training"][4][0] = 6
        self.reject()

    def test_curve_order(self):
        self.detectors["WS5"]["curve"][-1][0] = 0
        self.reject()

    def test_crossed_percentiles(self):
        self.board["WS5"]["stages_ms"]["total"]["p50"] = 990
        self.reject()

    def test_nonfinite_time(self):
        self.board["D3"]["stages_ms"]["detector"]["p95"] = float("nan")
        self.reject()

    def test_deadline_vs_max(self):
        self.board["WS5"]["deadline_misses_1000"] = 1
        self.reject()

    def test_mask_denominator(self):
        self.board["D3"]["mask_status"]["not_selected"] -= 1
        self.reject()

    def test_equal_selection_budget(self):
        self.data["selection"]["D3"]["3+3"]["requests"] -= 1
        self.reject()

    def test_inconsistent_window_population(self):
        self.data["selection"]["WS5"]["4+2"]["windows"] += 1
        self.reject()

    def test_forbid_invented_measurements(self):
        for field in ("cpu_ms_all_tracks", "mask_iou", "identity_accuracy"):
            with self.subTest(field=field):
                self.data["playback"][field] = 0
                self.reject()
                self.data["playback"][field] = None

    def test_duplicate_json(self):
        with self.assertRaises(ValueError):
            json.loads('{"frames": 76, "frames": 67}', object_pairs_hook=audit.unique)

    def test_reproducible_figures_and_no_overwrite(self):
        result = audit.audit(self.data)
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "charts"
            figures.write(self.data, result, output)
            self.assertEqual(len(list(output.iterdir())), 5)
            for key, draw in figures.PLATES.items():
                raw = (output / f"rc1-{key}.svg").read_text(encoding="utf-8")
                self.assertEqual(raw, draw(self.data, result).finish())
                tags = {el.tag.split("}")[-1] for el in ET.fromstring(raw).iter()}
                self.assertLessEqual(tags, {"svg", "desc", "title", "g", "text", "rect",
                                            "polyline", "line", "circle"})
            with self.assertRaises(FileExistsError):
                figures.write(self.data, result, output)


if __name__ == "__main__":
    unittest.main()
