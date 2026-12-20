"""Synthetic contract checks. No weights, farm data or benchmark measurements."""

import unittest
import numpy as np
from run import Tracker, infer, Posture


class Segment:
    def run(self, outputs, feeds):
        gray = feeds["gray"]
        assert gray.shape == (1, 1, 64, 64)
        logits = np.full_like(gray, -2)
        logits[:, :, 10:50, 10:50] = 2
        return [logits]


class Replay(unittest.TestCase):
    def test_clip(self):
        frame = np.zeros((540, 960, 3), np.uint8)
        tracker = Tracker()
        boxes = [[i / 8, 0.1, i / 8 + 0.1, 0.4, 0.99 - i * 0.01] for i in range(7)]

        def detect(image):
            return boxes, []

        def classify(gray, regions):
            return [(1, 0.85) if i == 0 else (0, 0.84) for i in range(len(regions))]

        def step(t):
            return infer(frame, t, tracker, detect, classify, Segment())["objects"]

        self.assertEqual(step(0), [])
        objects = step(0.5)
        self.assertEqual(len(objects), 7)
        self.assertEqual(objects[0]["posture"], "lying")
        self.assertEqual(objects[1]["posture"], "unknown")
        self.assertEqual(sum(bool(o["contours"]) for o in objects), 6)
        self.assertEqual(objects[-1]["mask_status"], "not_selected")
        self.assertEqual([o["id"] for o in step(1)], [o["id"] for o in objects])
        boxes.clear()
        self.assertEqual(step(1.5), [])

    def test_crop(self):
        patch = Posture.patch(np.zeros((50, 100), np.uint8), [0, 0, 1, 1])
        self.assertEqual(patch.shape, (80, 80))
        self.assertEqual(patch[0, 0], 127)
        self.assertEqual(patch[40, 40], 0)


if __name__ == "__main__":
    unittest.main()
