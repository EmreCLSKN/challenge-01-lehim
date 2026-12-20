"""Synthetic contract checks, no model files or farm data."""

import unittest
import tempfile
from pathlib import Path
import numpy as np
import inference as app


class Pose:
    def run(self, outputs, feeds):
        assert feeds["bgr"].shape == (7, 3, 112, 112)
        return [np.array([[0, 4], [4, 0]] + [[0, 0]] * 5, dtype=np.float32)]


class Segment:
    def run(self, outputs, feeds):
        z = np.full_like(feeds["gray"], -2)
        z[:, :, 10:54, 10:54] = 2
        return [z]


class Demo(unittest.TestCase):
    def test_all_regions(self):
        def boxes(frame):
            return [[i / 8, 0.1, i / 8 + 0.1, 0.4, 0.95] for i in range(7)]

        frame = np.zeros((540, 960, 3), np.uint8)
        tracker = app.Tracker()
        models = (boxes, Pose(), Segment())
        self.assertFalse(app.infer(frame, 0, tracker, models)["objects"])
        obs = app.infer(frame, 0.5, tracker, models)["objects"]
        self.assertEqual(
            [o["posture"] for o in obs], ["lying", "standing"] + ["unknown"] * 5
        )
        self.assertEqual(sum(o["mask_status"] == "accepted" for o in obs), 7)
        self.assertTrue(app.render(frame, obs).any())

    def test_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                app.load_models(Path(tmp))
            (Path(tmp) / "mask.onnx").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                app.load_models(Path(tmp))


if __name__ == "__main__":
    unittest.main()
