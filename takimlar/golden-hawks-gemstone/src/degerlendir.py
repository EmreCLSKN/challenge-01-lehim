"""Modeli test-seti/ ile çalıştırır, mAP@0.5 ve hız ölçer, sonuc.json yazar.

degerlendir.sh bu betiği çağırır (olcum/calistir.py -> degerlendir.sh -> bu dosya). Elle de çalışır:
    sudo su; source /opt/t3-edgeai-env
    python3 src/degerlendir.py --test-seti test-seti --cikti cikti

Test seti biçimi (Test Seti Biçimleri, nesne tespiti):
    test-seti/siniflar.txt          her satırda bir sınıf adı, sıra = sınıf numarası (0'dan)
    test-seti/goruntuler/<ad>.jpg   görüntü
    test-seti/etiketler/<ad>.txt    YOLO: "sınıf xc yc g y" (0-1 arası, normalize); nesne yoksa boş dosya

Metrik: COCO yöntemiyle (101 noktalı ara değerleme, skora göre açgözlü eşleştirme) sınıf başına AP@0.5,
sınıfların ortalaması mAP@0.5. Ek olarak mAP@0.5:0.95 ve canlı uygulamanın çalıştığı eşikte (0.15)
insan sınıfının duyarlılığı (recall) ve kesinliği (precision).

Yalnızca numpy, OpenCV, PyYAML ve onnxruntime kullanır; hepsi referans ortamda (t3-gem-o1-edgeai) hazırdır.
İnternet gerekmez.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from dedektor import Dedektor

KOK = Path(__file__).resolve().parent.parent
GORUNTU_UZANTILARI = (".jpg", ".jpeg", ".png")
IOU_ESIKLERI = np.round(np.arange(0.5, 0.96, 0.05), 2)
CANLI_ESIK = 0.15  # canli_tespit.py --esik varsayılanı


def siniflari_oku(test_seti):
    return [s.strip() for s in (test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]


def etiket_oku(yol, genislik, yukseklik):
    """YOLO etiket dosyası -> (N, 5) dizi: sınıf, x1, y1, x2, y2 (piksel)."""
    satirlar = []
    if yol.is_file():
        for satir in yol.read_text(encoding="utf-8").splitlines():
            parca = satir.split()
            if len(parca) < 5:
                continue
            s, xc, yc, g, y = int(float(parca[0])), *map(float, parca[1:5])
            satirlar.append((s, (xc - g / 2) * genislik, (yc - y / 2) * yukseklik,
                             (xc + g / 2) * genislik, (yc + y / 2) * yukseklik))
    return np.array(satirlar, dtype=np.float64).reshape(-1, 5)


def iou_matrisi(a, b):
    """a: (N, 4), b: (M, 4) xyxy -> (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    ortak = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return ortak / np.maximum(alan_a[:, None] + alan_b[None, :] - ortak, 1e-9)


def ap_hesapla(tahminler, gercekler, iou_esik):
    """tahminler: görüntü -> (K, 5) [x1,y1,x2,y2,skor]; gercekler: görüntü -> (G, 4).
    COCO tarzı: skora göre sıralı açgözlü eşleştirme, 101 noktalı ara değerlemeli AP."""
    toplam_gercek = sum(len(g) for g in gercekler.values())
    if toplam_gercek == 0:
        return None
    kayitlar = []  # (skor, dogru_mu)
    for ad, tahmin in tahminler.items():
        gercek = gercekler.get(ad, np.zeros((0, 4)))
        if len(tahmin) == 0:
            continue
        sira = np.argsort(-tahmin[:, 4], kind="stable")
        tahmin = tahmin[sira]
        iou = iou_matrisi(tahmin[:, :4], gercek)
        kullanildi = np.zeros(len(gercek), dtype=bool)
        for i in range(len(tahmin)):
            dogru = False
            if len(gercek):
                adaylar = np.where(~kullanildi & (iou[i] >= iou_esik))[0]
                if len(adaylar):
                    j = adaylar[np.argmax(iou[i, adaylar])]
                    kullanildi[j] = dogru = True
            kayitlar.append((tahmin[i, 4], dogru))
    if not kayitlar:
        return 0.0
    kayitlar.sort(key=lambda k: -k[0])
    dogru = np.cumsum([k[1] for k in kayitlar])
    yanlis = np.cumsum([not k[1] for k in kayitlar])
    duyarlilik = dogru / toplam_gercek
    kesinlik = dogru / np.maximum(dogru + yanlis, 1e-9)
    kesinlik = np.maximum.accumulate(kesinlik[::-1])[::-1]  # kesinlik zarfı
    noktalar = np.linspace(0, 1, 101)
    idx = np.searchsorted(duyarlilik, noktalar, side="left")
    return float(np.mean([kesinlik[i] if i < len(kesinlik) else 0.0 for i in idx]))


def esikte_pr(tahminler, gercekler, esik, iou_esik=0.5):
    """Belirli güven eşiğinde (canlı uygulamadaki gibi) precision ve recall."""
    dogru = yanlis = 0
    toplam_gercek = sum(len(g) for g in gercekler.values())
    for ad, gercek in gercekler.items():
        tahmin = tahminler.get(ad, np.zeros((0, 5)))
        tahmin = tahmin[tahmin[:, 4] >= esik]
        tahmin = tahmin[np.argsort(-tahmin[:, 4], kind="stable")]
        iou = iou_matrisi(tahmin[:, :4], gercek)
        kullanildi = np.zeros(len(gercek), dtype=bool)
        for i in range(len(tahmin)):
            adaylar = np.where(~kullanildi & (iou[i] >= iou_esik))[0] if len(gercek) else []
            if len(adaylar):
                kullanildi[adaylar[np.argmax(iou[i, adaylar])]] = True
                dogru += 1
            else:
                yanlis += 1
    precision = dogru / (dogru + yanlis) if dogru + yanlis else 0.0
    recall = dogru / toplam_gercek if toplam_gercek else 0.0
    return precision, recall


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-seti", type=Path, default=KOK / "test-seti")
    p.add_argument("--cikti", type=Path, default=KOK / "cikti", help="sonuc.json ve tahminler.json buraya yazılır")
    p.add_argument("--model", type=Path, default=KOK / "model" / "yolox-nano-lite-person-vehicle")
    p.add_argument("--hizlandirici", choices=["tidl", "cpu"], default="tidl")
    p.add_argument("--esik", type=float, default=0.05,
                   help="mAP için en düşük güven skoru (param.yaml detection_threshold ile aynı)")
    p.add_argument("--isinma", type=int, default=5, help="ölçüme katılmayan ilk çalıştırma sayısı")
    a = p.parse_args()

    siniflar = siniflari_oku(a.test_seti)
    goruntuler = sorted(y for y in (a.test_seti / "goruntuler").iterdir() if y.suffix.lower() in GORUNTU_UZANTILARI)
    if not goruntuler:
        sys.exit(f"Görüntü yok: {a.test_seti / 'goruntuler'}")

    dedektor = Dedektor(a.model, a.hizlandirici, esik=a.esik)
    print(f"Model: {a.model.name}  çalıştıran: {dedektor.saglayici}  giriş: {dedektor.w}x{dedektor.h}  "
          f"sınıflar: {siniflar}  görüntü: {len(goruntuler)}", flush=True)
    if a.hizlandirici == "tidl" and dedektor.saglayici != "TIDLExecutionProvider":
        sys.exit("TIDL hızlandırıcısı açılamadı; sonuç CPU'da ölçülmüş olurdu. root olun ve /opt/t3-edgeai-env yükleyin.")

    ilk = cv2.imread(str(goruntuler[0]))
    for _ in range(a.isinma):
        dedektor(ilk)

    tahmin = {s: {} for s in siniflar}   # sınıf -> görüntü -> (K, 5)
    gercek = {s: {} for s in siniflar}   # sınıf -> görüntü -> (G, 4)
    uctan_uca_ms, model_ms, kayit = [], [], []
    for yol in goruntuler:
        kare = cv2.imread(str(yol))
        if kare is None:
            sys.exit(f"Görüntü okunamadı: {yol}")
        H, W = kare.shape[:2]
        t = time.perf_counter()
        tespitler = dedektor(kare)
        uctan_uca_ms.append((time.perf_counter() - t) * 1000)
        model_ms.append(dedektor.son_model_ms)

        etiket = etiket_oku(a.test_seti / "etiketler" / f"{yol.stem}.txt", W, H)
        for n, s in enumerate(siniflar):
            gercek[s][yol.stem] = etiket[etiket[:, 0] == n, 1:5]
            tahmin[s][yol.stem] = np.array([d[:5] for d in tespitler if d[5] == s], dtype=np.float64).reshape(-1, 5)
        kayit.append({"goruntu": yol.name, "tespitler": [
            {"sinif": d[5], "skor": round(d[4], 4), "kutu": [round(v, 1) for v in d[:4]]} for d in tespitler]})

    ap50 = {s: ap_hesapla(tahmin[s], gercek[s], 0.5) for s in siniflar}
    gecerli = [s for s in siniflar if ap50[s] is not None]
    if not gecerli:
        sys.exit("Test setinde hiç etiketli nesne yok; etiketler/ klasörünü kontrol edin.")
    map50 = float(np.mean([ap50[s] for s in gecerli]))
    map5095 = float(np.mean([np.mean([ap_hesapla(tahmin[s], gercek[s], e) for e in IOU_ESIKLERI]) for s in gecerli]))

    ek = {"mAP@0.5:0.95": round(map5095, 4)}
    for s in gecerli:
        ek[f"AP@0.5_{s}"] = round(ap50[s], 4)
    if "person" in gecerli:
        pr, rc = esikte_pr(tahmin["person"], gercek["person"], CANLI_ESIK)
        ek[f"insan_precision@{CANLI_ESIK}"] = round(pr, 4)
        ek[f"insan_recall@{CANLI_ESIK}"] = round(rc, 4)
    ek["model_gecikme_ort_ms"] = round(float(np.mean(model_ms)), 2)
    ek["model_gecikme_p95_ms"] = round(float(np.percentile(model_ms, 95)), 2)

    ort = float(np.mean(uctan_uca_ms))
    sonuc = {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(map50, 4),
        "fps": round(1000 / ort, 2),
        "gecikme_ort_ms": round(ort, 2),
        "gecikme_p95_ms": round(float(np.percentile(uctan_uca_ms, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": ek,
    }
    a.cikti.mkdir(parents=True, exist_ok=True)
    (a.cikti / "sonuc.json").write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    (a.cikti / "tahminler.json").write_text(json.dumps(kayit, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sonuc, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
