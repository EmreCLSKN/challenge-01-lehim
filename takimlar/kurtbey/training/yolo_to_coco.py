#!/usr/bin/env python3
"""YOLO biciminde (goruntuler/ + etiketler/) veriyi TI edgeai-modelmaker'in bekledigi
COCO bicimine cevirir:

  <cikti>/images/*.jpg
  <cikti>/annotations/instances.json

Modelmaker bu klasoru kendi icinde egitim/dogrulama olarak boler.
"""
import argparse
import glob
import json
import os
import shutil

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, help="goruntuler/, etiketler/, siniflar.txt iceren klasor")
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()

    siniflar = [s for s in open(os.path.join(a.veri, "siniflar.txt")).read().split() if s]
    img_dir = os.path.join(a.cikti, "images")
    ann_dir = os.path.join(a.cikti, "annotations")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)

    coco = {
        "info": {"description": "KurtBey ev durum algilama - Gazebo simulasyon verisi"},
        "licenses": [],
        "categories": [{"id": i + 1, "name": s, "supercategory": "ev"} for i, s in enumerate(siniflar)],
        "images": [],
        "annotations": [],
    }
    ann_id = 1
    for img_id, yol in enumerate(sorted(glob.glob(os.path.join(a.veri, "goruntuler", "*.jpg"))), start=1):
        ad = os.path.basename(yol)
        w, h = Image.open(yol).size
        shutil.copyfile(yol, os.path.join(img_dir, ad))
        coco["images"].append({"id": img_id, "file_name": ad, "width": w, "height": h})
        et = os.path.join(a.veri, "etiketler", ad[:-4] + ".txt")
        if not os.path.exists(et):
            continue
        for satir in open(et).read().strip().splitlines():
            c, xc, yc, bw, bh = satir.split()
            bw_px, bh_px = float(bw) * w, float(bh) * h
            x0, y0 = float(xc) * w - bw_px / 2, float(yc) * h - bh_px / 2
            coco["annotations"].append({
                "id": ann_id, "image_id": img_id, "category_id": int(c) + 1,
                "bbox": [round(x0, 2), round(y0, 2), round(bw_px, 2), round(bh_px, 2)],
                "area": round(bw_px * bh_px, 2), "iscrowd": 0,
            })
            ann_id += 1
    with open(os.path.join(ann_dir, "instances.json"), "w") as f:
        json.dump(coco, f)
    print(f"{len(coco['images'])} goruntu, {len(coco['annotations'])} kutu -> {a.cikti}")


if __name__ == "__main__":
    main()
