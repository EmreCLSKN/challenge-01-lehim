"""Run with python -m unittest discover -s tests. No physical camera needed."""
import json
import itertools
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from app import create_server
from core import Code, Engine, GRID, MARKERS, align, compare, demo
from evaluate import stats


def frame(grid, skew=True):
    page = np.full((840, 1188, 3), 249, np.uint8)
    marker_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    for idx, (x, y) in MARKERS.items():
        tag = draw(marker_dict, idx, 80)
        page[y*4:y*4+80, x*4:x*4+80] = tag[:, :, None]
    page[90:750, 154:1034] = cv2.resize(grid, (880, 660))
    if not skew:
        return page
    h = cv2.getPerspectiveTransform(np.float32([[0,0], [1187,0], [1187,839], [0,839]]),
                                   np.float32([[65,45], [1110,86], [1150,785], [22,822]]))
    return cv2.warpPerspective(page, h, (1188,840), borderValue=(57, 58, 61))


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = Engine("opencv")

    def test_scenarios(self):
        for case, expected in [("ok", {}), ("swap", {"A2":"wrong", "B3":"wrong"}),
                               ("missing", {"A2":"missing"}), ("extra", {"C2":"extra"}),
                               ("wrong", {"B3":"wrong"}),
                               ("mixed", {"A2":"missing", "B3":"wrong", "C2":"extra"})]:
            with self.subTest(case=case):
                result = compare(*(self.net.encode(x) for x in demo(case)))
                found = {c["slot"]: c["state"] for c in result["cells"] if c["state"] != "ok"}
                self.assertEqual(found, expected)
                self.assertEqual(result["ok"], not expected)
                if case == "swap":
                    self.assertEqual(len(result["actions"]), 1)
                    self.assertIn("A2 ile B3", result["actions"][0])

    def test_alignment(self):
        ref, now = demo("swap")
        code = self.net.encode(align(frame(ref)))
        for rotated in range(4):
            shot = np.ascontiguousarray(np.rot90(frame(now), rotated))
            answer = compare(code, self.net.encode(align(shot)))
            self.assertIn("A2 ile B3", answer["actions"][0])

    def test_all_66_permutations(self):
        ref, current = demo("ok")
        code = self.net.encode(ref)
        cells = current.reshape(3, 192, 4, 192, 3).transpose(0, 2, 1, 3, 4).reshape(12, 192, 192, 3)
        for i, j in itertools.combinations(range(12), 2):
            with self.subTest(slots=(GRID[i], GRID[j])):
                tiles = cells.copy()
                tiles[[i, j]] = tiles[[j, i]]
                grid = tiles.reshape(3, 4, 192, 192, 3).transpose(0, 2, 1, 3, 4).reshape(576, 768, 3)
                answer = compare(code, self.net.encode(grid))
                changed = [k for k, cell in enumerate(answer["cells"]) if cell["state"] != "ok"]
                self.assertEqual(changed, [i, j])
                self.assertEqual(len(answer["actions"]), 1)
                self.assertTrue(all(GRID[k] in answer["actions"][0] for k in (i, j)))

    def test_invalid_markers(self):
        shot = frame(demo("ok")[0], False)
        shot[:132,:132] = 0
        with self.assertRaises(ValueError):
            align(shot)
        with self.assertRaises(ValueError):
            align(np.zeros_like(shot))

    def test_relocation_and_ambiguity(self):
        x = np.eye(12)
        presence = np.zeros(12, bool)
        presence[0] = True
        before = Code(presence, x)
        after = Code(np.roll(presence, 1), np.roll(x, 1, 0))
        self.assertIn("taşıyın", compare(before, after)["actions"][0])
        after.occupied[2] = True
        after.features[2] = x[0]
        self.assertEqual(len(compare(before, after)["actions"]), 3)

    def test_metrics(self):
        m, cm = stats([[0,1,2,3], [0,0,0,0]], [[0,1,2,0], [0,0,0,1]])
        self.assertEqual(cm[3][0], 1)
        self.assertEqual(m["yanlis_alarm"], 1)
        self.assertAlmostEqual(m["hata_makro_f1"], (2/3+1)/3)


class HttpChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server(port=0, backend="opencv")
        cls.url = "http://127.0.0.1:%s" % cls.server.server_port
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.server.state.shutdown()

    def api(self, path, payload):
        jpeg = isinstance(payload, np.ndarray)
        raw = cv2.imencode(".jpg", payload)[1].tobytes() if jpeg else json.dumps(payload).encode()
        headers = {"Content-Type":"image/jpeg" if jpeg else "application/json"}
        req = urllib.request.Request(self.url+"/api/"+path, data=raw, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as response:
            return json.load(response)

    def test_files(self):
        for path, expected in [("/", b"Yerli Yerinde"), ("/static/app.js", b"api/"),
                               ("/static/styles.css", b"body"), ("/docs/altlik.pdf", b"%PDF")]:
            with urllib.request.urlopen(self.url+path, timeout=5) as r:
                self.assertIn(expected, r.read())

    def test_manual_proof(self):
        self.assertTrue(self.api("demo/scenario", {"scenario":"ok"})["decision"]["ok"])
        for action in ("remove", "restore", "wrong", "restore"):
            d = self.api("demo/cell", {"slot":"A1", "action":action})["decision"]
            self.assertEqual(d["ok"], action == "restore")
        swap = self.api("demo/cell", {"slot":"A1", "target_slot":"B2", "action":"swap"})
        self.assertIn("A1 ile B2", swap["decision"]["actions"][0])

    def test_camera_roundtrip(self):
        ref, now = demo("mixed")
        self.api("mode", {"mode":"browser"})
        self.assertIsNone(self.api("frame", frame(ref))["decision"])
        cap = self.api("frame?capture_ref=1", frame(ref))
        self.assertTrue(cap["reference_captured"])
        self.assertEqual(cap["status"], "reference_saved")
        self.assertIsNone(cap["decision"])
        for _ in range(2):
            ok_state = self.api("frame", frame(ref))
        self.assertTrue(ok_state["decision"]["ok"])
        for _ in range(5):
            state = self.api("frame", frame(now))
        self.assertEqual(len(state["decision"]["actions"]), 3)
        lost = self.api("frame", np.zeros_like(now))
        self.assertEqual(lost["status"], "no_markers")
        self.assertIsNone(lost["decision"])
        self.assertFalse(self.api("reference/clear", {})["has_reference"])
        self.api("mode", {"mode":"demo"})


if __name__ == "__main__":
    unittest.main()
