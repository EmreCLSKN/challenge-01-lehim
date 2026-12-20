#!/usr/bin/env python3
# Ultralytics (AGPL-3.0) kullandığı için bu dosya AGPL-3.0 koşullarına tabidir.
"""YOLO26n'i gerçek UV incir fotoğraflarıyla eğitir ve ayrılmış 8 incirde ölçer.

CALISMA klasöründe roboflow/{train,valid,test}/ (PNG + Pascal VOC XML, incir başına ayrılmış) beklenir.

    python3 training/egit.py CALISMA          eğit + ölç
    python3 training/egit.py CALISMA olc      yalnızca ölç
"""
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO

BURASI = Path(sys.argv[1]).resolve()
KAYNAK = BURASI / "roboflow"
VERI = BURASI / "veri"
SINIFLAR = ["aflatoksinli", "temiz"]
EN_IYI = BURASI / "kosular" / "yolo26n" / "weights" / "best.pt"


def veriyi_hazirla():
    incirler = {}
    for kume in ("train", "valid", "test"):
        (VERI / kume / "images").mkdir(parents=True, exist_ok=True)
        (VERI / kume / "labels").mkdir(parents=True, exist_ok=True)
        for xml in sorted((KAYNAK / kume).glob("*.xml")):
            kok = ET.parse(xml).getroot()
            w, h = (int(kok.find(f"size/{k}").text) for k in ("width", "height"))
            satirlar = []
            for nesne in kok.iter("object"):
                x1, y1, x2, y2 = (int(nesne.find(f"bndbox/{k}").text) for k in ("xmin", "ymin", "xmax", "ymax"))
                satirlar.append(f"{SINIFLAR.index(nesne.find('name').text)} {(x1 + x2) / 2 / w:.6f} "
                                f"{(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            assert len(satirlar) == 1, xml
            (VERI / kume / "labels" / f"{xml.stem}.txt").write_text(satirlar[0] + "\n")
            hedef = VERI / kume / "images" / f"{xml.stem}.png"
            if not hedef.exists():
                hedef.symlink_to(xml.with_suffix(".png"))
            incirler.setdefault(kume, set()).add(xml.stem[:3])
    # aynı incir iki kümede olursa ölçüm şişer
    assert not (incirler["train"] & incirler["test"] or incirler["train"] & incirler["valid"]
                or incirler["valid"] & incirler["test"])
    (VERI / "veri.yaml").write_text(
        f"path: {VERI}\ntrain: train/images\nval: valid/images\ntest: test/images\nnames: {SINIFLAR}\n")


def egit():
    # Renk etiketi taşıyan bilgi: ton (hsv_h) neredeyse hiç oynatılmıyor. Parlaklık çok oynatılıyor,
    # çünkü aflatoksinli çekimlerin zemini daha koyu ve model bunu öğrenmemeli.
    YOLO("yolo26n.pt").train(
        data=str(VERI / "veri.yaml"), epochs=150, patience=40, imgsz=640, batch=16, seed=0,
        hsv_h=0.005, hsv_s=0.2, hsv_v=0.6, degrees=180, flipud=0.5, fliplr=0.5,
        project=str(BURASI / "kosular"), name="yolo26n", exist_ok=True)


def olc(kume):
    model = YOLO(str(EN_IYI))
    dogru, bulunamadi, incir = 0, 0, defaultdict(list)
    yollar = sorted((VERI / kume / "images").glob("*.png"))
    for yol in yollar:
        s = model.predict(str(yol), conf=0.05, imgsz=640, verbose=False)[0].boxes
        gercek = "aflatoksinli" if yol.name[0] == "P" else "temiz"
        tahmin = SINIFLAR[int(s.cls[s.conf.argmax()])] if len(s) else "yok"
        bulunamadi += tahmin == "yok"
        dogru += tahmin == gercek
        incir[yol.name[:3]].append(tahmin == gercek)
    print(f"\n{kume}: {dogru}/{len(yollar)} fotoğraf doğru, incir bulunamayan {bulunamadi}")
    for ad, s in incir.items():
        print(f"  {ad}: {sum(s)}/{len(s)}")


if __name__ == "__main__":
    veriyi_hazirla()
    if sys.argv[2:] != ["olc"]:
        egit()
    for k in ("valid", "test"):
        olc(k)
