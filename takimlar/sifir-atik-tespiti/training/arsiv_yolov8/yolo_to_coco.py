"""YOLO biçimli eğitim/doğrulama verisini (veri_hazirla.py çıktısı) EdgeAI-ModelMaker'ın istediği COCO biçimine çevirir.

Çıktı:  <cikti>/sifir_atik/images/*.jpg  ve  <cikti>/sifir_atik/annotations/instances.json
Test görüntüleri (test-seti/) bu veriye KARIŞMAZ; yalnızca images/train ve images/val kullanılır.
Kullanım: python yolo_to_coco.py --veri /content/veri --cikti /content/dataset
"""
import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

SINIFLAR = ["plastik", "kagit", "cam", "metal", "organik"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--veri", default="/content/veri")
    p.add_argument("--cikti", default="/content/dataset")
    p.add_argument("--sinif-sayisi", type=int, default=5, help="4: organik atılır (ilk 4 sınıf)")
    a = p.parse_args()
    veri, kok = Path(a.veri), Path(a.cikti) / "sifir_atik"
    (kok / "images").mkdir(parents=True, exist_ok=True)
    (kok / "annotations").mkdir(parents=True, exist_ok=True)
    siniflar = SINIFLAR[:a.sinif_sayisi]

    resimler, kutular = [], []
    for bolme in ("train", "val"):
        for jpg in sorted((veri / "images" / bolme).glob("*.jpg")):
            etiket = veri / "labels" / bolme / (jpg.stem + ".txt")
            if not etiket.exists():
                continue
            with Image.open(jpg) as im:
                w, h = im.size
            satirlar = [s.split() for s in etiket.read_text().splitlines() if s.strip()]
            satirlar = [s for s in satirlar if int(s[0]) < len(siniflar)]
            if not satirlar:
                continue
            kimlik = len(resimler) + 1
            shutil.copy(jpg, kok / "images" / jpg.name)
            resimler.append({"id": kimlik, "file_name": jpg.name, "width": w, "height": h})
            for s in satirlar:
                c, cx, cy, bw, bh = int(s[0]), *map(float, s[1:5])
                x, y, kw, kh = (cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h
                kutular.append({"id": len(kutular) + 1, "image_id": kimlik, "category_id": c + 1,
                                "bbox": [round(x, 2), round(y, 2), round(kw, 2), round(kh, 2)],
                                "area": round(kw * kh, 2), "iscrowd": 0})
    coco = {"info": {"description": "Sifir Atik Tespiti (TACO kaynaklı, CC BY 4.0)"}, "images": resimler,
            "categories": [{"id": i + 1, "name": n, "supercategory": "atik"} for i, n in enumerate(siniflar)],
            "annotations": kutular}
    (kok / "annotations" / "instances.json").write_text(json.dumps(coco))
    sayim = {n: sum(k["category_id"] == i + 1 for k in kutular) for i, n in enumerate(siniflar)}
    print(f"{len(resimler)} görüntü, {len(kutular)} kutu; sınıf başına: {sayim}")
    print("Hazır:", kok)


if __name__ == "__main__":
    main()
