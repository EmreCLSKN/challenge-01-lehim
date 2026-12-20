"""degerlendir.sh tarafından çağrılır: test-seti/ üzerinde mAP@0.5, FPS ve gecikme ölçer.

Test seti biçimi: goruntuler/*.jpg|png, etiketler/*.txt (YOLO, normalize), siniflar.txt.
Model: model/meta8_n (YOLOv8n-ReLU, TIDL ile derlenmiş; kutu çözme ve NMS de C7x'te).

mAP@0.5, model tarafındaki en düşük eşikle (0,01) bütün tahminler üzerinden hesaplanır.
Canlı uygulamanın çalışma eşiğindeki (varsayılan 0,30) kesinlik / duyarlılık / F1 ayrıca
ek_metrikler'e yazılır.

Süre ölçümü yalnızca modeli kapsar (ön işlem + çıkarım + kutuların geri ölçeklenmesi);
diskten görüntü okuma dahil değildir. İlk çalıştırmalar ısınma olarak sayılmaz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from metrik import map_hesapla, pr_hesapla
from tespit_tidl import TidlTespitci

GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png")
MAP_ESIGI = 0.01  # prototxt'teki confidence_threshold ile aynı


def etiketleri_oku(yol):
    kutular = []
    if yol.is_file():
        for satir in yol.read_text(encoding="utf-8").splitlines():
            p = satir.split()
            if len(p) == 5:
                kutular.append((int(p[0]), tuple(float(x) for x in p[1:])))
    return kutular


def normalize_et(kutu, genislik, yukseklik):
    """[x1, y1, x2, y2] piksel -> (x_merkez, y_merkez, genislik, yukseklik) normalize."""
    x1, y1, x2, y2 = (float(v) for v in kutu)
    x1, x2 = max(0.0, x1), min(float(genislik), x2)
    y1, y2 = max(0.0, y1), min(float(yukseklik), y2)
    return ((x1 + x2) / 2 / genislik, (y1 + y2) / 2 / yukseklik,
            max(0.0, x2 - x1) / genislik, max(0.0, y2 - y1) / yukseklik)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", required=True)
    ap.add_argument("--model-dizini", required=True, help="model/ ve artifacts/ içeren klasör")
    ap.add_argument("--sonuc", required=True)
    ap.add_argument("--calisma-esigi", type=float, default=0.30,
                    help="kesinlik/duyarlılık/F1 için canlı uygulamanın güven eşiği")
    ap.add_argument("--isinma", type=int, default=5)
    ap.add_argument("--cpu", action="store_true",
                    help="TIDL yerine CPU'da float32 çalıştır (karşılaştırma; kartta görüntü başına ~1 sn)")
    a = ap.parse_args()

    ts = Path(a.test_seti)
    siniflar = [s for s in (ts / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    tespitci = TidlTespitci(a.model_dizini, esik=MAP_ESIGI, cpu=a.cpu)
    print(f"Model: {tespitci.model_yolu} | girdi {tespitci.S} | {'CPU float32' if a.cpu else 'C7x (TIDL)'}",
          flush=True)

    goruntuler = sorted(p for p in (ts / "goruntuler").iterdir() if p.suffix.lower() in GORUNTU_UZANTILARI)
    if not goruntuler:
        sys.exit("test-seti/goruntuler boş")

    ilk = cv2.imread(str(goruntuler[0]))
    for _ in range(a.isinma):
        tespitci(ilk)

    tahminler, gercekler, sureler = [], [], []
    for g in goruntuler:
        kare = cv2.imread(str(g))
        if kare is None:
            sys.exit(f"okunamadı: {g}")
        h, w = kare.shape[:2]
        for sinif, kutu in etiketleri_oku(ts / "etiketler" / (g.stem + ".txt")):
            gercekler.append((g.stem, sinif, kutu))
        t0 = time.perf_counter()
        sonuc = tespitci(kare)
        sureler.append((time.perf_counter() - t0) * 1000)
        tahminler += [(g.stem, t.sinif, t.skor, normalize_et(t.kutu, w, h)) for t in sonuc]

    deger = map_hesapla(tahminler, gercekler, len(siniflar))
    calisan = [t for t in tahminler if t[2] >= a.calisma_esigi]
    kesinlik, duyarlilik, dogru, yanlis, kacan = pr_hesapla(calisan, gercekler)
    f1 = 2 * kesinlik * duyarlilik / (kesinlik + duyarlilik) if kesinlik + duyarlilik > 0 else 0.0
    ort = float(np.mean(sureler))
    cikti = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(deger, 4),
        "fps": round(1000 / ort, 2),
        "gecikme_ort_ms": round(ort, 2),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": {
            "calisma_esigi": a.calisma_esigi,
            "kesinlik": round(kesinlik, 4),
            "duyarlilik": round(duyarlilik, 4),
            "f1": round(f1, 4),
            "dogru_tespit": dogru,
            "yanlis_tespit": yanlis,
            "kacan": kacan,
        },
    }
    Path(a.sonuc).write_text(json.dumps(cikti, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(cikti, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
