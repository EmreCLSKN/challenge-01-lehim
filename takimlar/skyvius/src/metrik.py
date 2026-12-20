"""Nesne tespiti için mAP@0.5 (VOC tarzı, 101 noktalı değil, tüm noktalar interpolasyonu).

Kutular normalize YOLO biçiminde (x_merkez, y_merkez, genislik, yukseklik) gelir.
"""
import numpy as np


def _xyxy(kutu):
    x, y, w, h = kutu
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def _iou(a, b):
    ax1, ay1, ax2, ay2 = _xyxy(a)
    bx1, by1, bx2, by2 = _xyxy(b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    kesisim = iw * ih
    birlesim = a[2] * a[3] + b[2] * b[3] - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def sinif_ap(tahminler, gercekler, iou_esigi=0.5):
    """tahminler: [(goruntu, skor, kutu)], gercekler: {goruntu: [kutu]} (tek sınıf)."""
    toplam = sum(len(v) for v in gercekler.values())
    if toplam == 0:
        return None
    kullanildi = {g: [False] * len(v) for g, v in gercekler.items()}
    tp, fp = [], []
    for goruntu, _, kutu in sorted(tahminler, key=lambda t: -t[1]):
        en_iyi, en_iyi_i = 0.0, -1
        for i, gk in enumerate(gercekler.get(goruntu, [])):
            iou = _iou(kutu, gk)
            if iou > en_iyi:
                en_iyi, en_iyi_i = iou, i
        if en_iyi >= iou_esigi and not kullanildi[goruntu][en_iyi_i]:
            kullanildi[goruntu][en_iyi_i] = True
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recall = tp / toplam if len(tp) else np.array([])
    precision = tp / np.maximum(tp + fp, 1e-9) if len(tp) else np.array([])
    r = np.concatenate(([0.0], recall, [1.0]))
    p = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    idx = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


def map_hesapla(tahminler, gercekler, sinif_sayisi, iou_esigi=0.5):
    """tahminler: [(goruntu, sinif, skor, kutu)], gercekler: [(goruntu, sinif, kutu)]."""
    aplar = []
    for c in range(sinif_sayisi):
        gt = {}
        for g, s, k in gercekler:
            if s == c:
                gt.setdefault(g, []).append(k)
        pr = [(g, sk, k) for g, s, sk, k in tahminler if s == c]
        ap = sinif_ap(pr, gt, iou_esigi)
        if ap is not None:
            aplar.append(ap)
    return float(np.mean(aplar)) if aplar else 0.0


def pr_hesapla(tahminler, gercekler, iou_esigi=0.5):
    """Tek bir güven eşiğinde kesinlik ve duyarlılık.

    tahminler: [(goruntu, sinif, skor, kutu)] (eşikten geçmiş olanlar), gercekler: [(goruntu, sinif, kutu)].
    Her gerçek kutu en fazla bir tahminle eşleşir; tahminler skora göre sırayla eşleştirilir.
    Dönen: kesinlik, duyarlılik, dogru, yanlis, kacan.
    """
    gt = {}
    for g, s, k in gercekler:
        gt.setdefault((g, s), []).append(k)
    kullanildi = {anahtar: [False] * len(v) for anahtar, v in gt.items()}
    dogru = yanlis = 0
    for g, s, _, kutu in sorted(tahminler, key=lambda t: -t[2]):
        adaylar = gt.get((g, s), [])
        en_iyi, en_iyi_i = 0.0, -1
        for i, gk in enumerate(adaylar):
            if kullanildi[(g, s)][i]:
                continue
            iou = _iou(kutu, gk)
            if iou > en_iyi:
                en_iyi, en_iyi_i = iou, i
        if en_iyi >= iou_esigi:
            kullanildi[(g, s)][en_iyi_i] = True
            dogru += 1
        else:
            yanlis += 1
    toplam = sum(len(v) for v in gt.values())
    kacan = toplam - dogru
    kesinlik = dogru / (dogru + yanlis) if dogru + yanlis else 0.0
    duyarlilik = dogru / toplam if toplam else 0.0
    return kesinlik, duyarlilik, dogru, yanlis, kacan
