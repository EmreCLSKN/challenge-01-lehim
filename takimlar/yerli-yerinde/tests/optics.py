"""Reproducible synthetic camera check using the *actual printable* PDF (Poppler)."""
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from core import Engine, align, compare, demo


def render(grid, page, seed, width, hide=False):
    rng = np.random.default_rng(seed)
    paper = page.copy()
    h, w = paper.shape[:2]
    x1, y1, x2, y2 = np.rint([38.5*w/297, 22.5*h/210, 258.5*w/297, 187.5*h/210]).astype(int)
    paper[y1:y2, x1:x2] = cv2.resize(grid, (x2-x1, y2-y1))
    if hide:
        paper[:round(.16*h), :round(.11*w)] = 147
    quad = np.array([[.08,.09],[.92,.09],[.92,.91],[.08,.91]])
    quad += rng.uniform(-.05, .05, (4,2))
    height = round(width*.75)
    matrix = cv2.getPerspectiveTransform(np.float32([[0,0],[w,0],[w,h],[0,h]]),
                                        np.float32(quad*[width,height]))
    frame = cv2.warpPerspective(paper, matrix, (width,height), borderValue=(72,86,104))
    gain = rng.uniform(.73,1.01) + np.linspace(-.1, .1, width)[None,:,None]
    frame = np.uint8((frame*gain*rng.uniform(.91,1.07,3)).clip(0,255))
    jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


def check():
    raw = subprocess.check_output(["pdftoppm","-singlefile","-r","100","-png",str(ROOT/"docs"/"altlik.pdf")])
    paper = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    engine = Engine("opencv")
    report = {}
    for width in (640, 800, 1024, 1280):
        counts = dict(pairs=0, exact=0, abstain=0, wrong=0, masked=0, masked_rejected=0)
        for trial in range(4):
            for case in ("ok", "missing", "extra", "swap", "wrong", "mixed"):
                ref, cur = demo(case)
                expected = compare(engine.encode(ref), engine.encode(cur))
                counts["pairs"] += 1
                seed = trial*500 + counts["pairs"]
                try:
                    a = engine.encode(align(render(ref, paper, seed, width)))
                    b = engine.encode(align(render(cur, paper, seed+100, width)))
                except ValueError:
                    counts["abstain"] += 1
                else:
                    got = compare(a,b)
                    ok = [x["state"] for x in got["cells"]] == [x["state"] for x in expected["cells"]]
                    counts["exact" if ok else "wrong"] += 1
                counts["masked"] += 1
                try:
                    align(render(cur, paper, seed, width, True))
                except ValueError:
                    counts["masked_rejected"] += 1
        report[width] = counts
    print(json.dumps(report, indent=2))
    if any(v["masked"] != v["masked_rejected"] or v["wrong"] for v in report.values()):
        sys.exit(1)


if __name__ == "__main__":
    check()
