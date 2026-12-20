#!/usr/bin/env python3
"""Sentetik yemekhane tepsisi görüntüleri ve tam etiketli maskeleri üretir.

Her kare: masa zemini + bölmeli tabldot tepsi (çelik ya da plastik) + bölmelere yerleştirilmiş FoodSeg103
yemek parçaları (dolu, yarım, artık kırıntı ya da boş) + çatal/kaşık/peçete + ışık, gölge, perspektif,
gürültü ve JPEG bozulmaları.

Maske değerleri: 0 arka_plan, 1 tepsi (tepsi üstünde yemek olmayan her şey), 2 yemek, 255 yok say
(ince sos lekesi gibi belirsiz pikseller).

    python sentetik_tepsi.py --parcalar <parcalar/> --cikti <sentetik/> --adet 6000
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import random
from pathlib import Path

import cv2
import numpy as np

G, Y = 640, 360  # sahne boyutu (16:9, kamera 1536x864 ile aynı oran)
PARCALAR: list[Path] = []


# ---------------------------------------------------------------- yardımcılar
def gurultu_dokusu(h: int, w: int, olcek: float, rng: np.random.Generator) -> np.ndarray:
    k = max(2, int(max(h, w) / olcek))
    kucuk = rng.random((max(2, h * k // max(h, w)), max(2, w * k // max(h, w)))).astype(np.float32)
    return cv2.resize(kucuk, (w, h), interpolation=cv2.INTER_CUBIC)


def yuvarlak_dikdortgen(mask: np.ndarray, x0, y0, x1, y1, r, deger=1) -> None:
    x0, y0, x1, y1, r = map(int, (x0, y0, x1, y1, r))
    r = max(1, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    cv2.rectangle(mask, (x0 + r, y0), (x1 - r, y1), deger, -1)
    cv2.rectangle(mask, (x0, y0 + r), (x1, y1 - r), deger, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(mask, (cx, cy), r, deger, -1)


def masa_zemini(rng: np.random.Generator) -> np.ndarray:
    tur = rng.integers(0, 4)
    renk = rng.uniform(40, 230, 3)
    if rng.random() < 0.5:  # yemekhane masası: açık bej
        renk = np.array([rng.uniform(150, 200), rng.uniform(180, 215), rng.uniform(200, 235)])
    img = np.ones((Y, G, 3), np.float32) * renk
    if tur == 0:  # düz + gürültü
        img += (gurultu_dokusu(Y, G, 8, rng)[..., None] - 0.5) * 30
    elif tur == 1:  # ahşap benzeri çizgiler
        x = np.linspace(0, rng.uniform(10, 40), G)[None, :] + gurultu_dokusu(Y, G, 4, rng) * 6
        img *= (0.85 + 0.15 * np.sin(x))[..., None]
    elif tur == 2:  # mermer/laminat lekeleri
        img += (gurultu_dokusu(Y, G, 30, rng)[..., None] - 0.5) * 60
    else:  # iki tonlu (masa kenarı)
        kesim = rng.integers(0, Y)
        img[kesim:] = rng.uniform(40, 230, 3)
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255)


def tepsi_dokusu(h: int, w: int, celik: bool, rng: np.random.Generator) -> np.ndarray:
    if celik:
        taban = rng.uniform(140, 215)
        renk = np.array([taban, taban, taban]) + rng.uniform(-8, 8, 3)
        doku = np.ones((h, w, 3), np.float32) * renk
        firca = rng.normal(0, 1, (h, w)).astype(np.float32)
        firca = cv2.blur(firca, (int(rng.integers(15, 60)), 1))
        if rng.random() < 0.5:
            firca = firca.T if h == w else cv2.blur(rng.normal(0, 1, (h, w)).astype(np.float32), (1, 25))
        doku += firca[..., None] * rng.uniform(10, 25)
    elif rng.random() < 0.75:  # beyaz/açık gri plastik (okul yemekhanesi tepsisi)
        t = rng.uniform(195, 248)
        renk = np.array([t, t, t]) + rng.uniform(-6, 6, 3)
        doku = np.ones((h, w, 3), np.float32) * renk
        doku += (gurultu_dokusu(h, w, 20, rng)[..., None] - 0.5) * 8
    else:
        renk = rng.choice([[200, 190, 160], [120, 80, 50], [90, 130, 90], [70, 110, 160], [160, 160, 160],
                           [220, 215, 205], [180, 60, 50]]).astype(np.float32)
        renk += rng.uniform(-20, 20, 3)
        doku = np.ones((h, w, 3), np.float32) * renk
        doku += (gurultu_dokusu(h, w, 10, rng)[..., None] - 0.5) * 15
    # geniş yansıma
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    s = rng.uniform(0.2, 0.6) * max(h, w)
    parlak = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s)))
    doku += parlak[..., None] * rng.uniform(10, 60 if celik else 25)
    return doku


def okul_duzeni(tw: int, th: int, rng: np.random.Generator) -> list[tuple]:
    """Uzun kenarı yatay tepsi: üstte 2x2 yemek gözü, altta ince uzun çatal-kaşık gözü."""
    kenar = rng.uniform(0.035, 0.06) * tw
    ara = rng.uniform(0.025, 0.045) * tw
    r = rng.uniform(0.03, 0.06) * tw
    catal_h = rng.uniform(0.11, 0.16) * th
    ic_h = th - 2 * kenar - catal_h - 2 * ara
    ic_w = tw - 2 * kenar - ara
    sol = ic_w * rng.uniform(0.38, 0.55)
    bolmeler = []
    for col, (x0, cw) in enumerate(((kenar, sol), (kenar + sol + ara, ic_w - sol))):
        ust = ic_h * rng.uniform(0.4, 0.6) if col == 0 else ic_h * rng.uniform(0.45, 0.55)
        bolmeler.append((x0, kenar, x0 + cw, kenar + ust, r))
        bolmeler.append((x0, kenar + ust + ara, x0 + cw, kenar + ic_h + ara, r))
    y0 = kenar + ic_h + 2 * ara
    bolmeler.append(("catal", kenar, y0, tw - kenar, y0 + catal_h, r * 0.7))
    return bolmeler


def bolme_duzeni(tw: int, th: int, rng: np.random.Generator) -> list[tuple]:
    """Tepsi koordinatlarında bölme dikdörtgenleri (x0, y0, x1, y1, r) ya da daire ('o', cx, cy, r)."""
    if rng.random() < 0.7:
        return okul_duzeni(tw, th, rng)
    kenar = rng.uniform(0.04, 0.08) * tw
    ara = rng.uniform(0.02, 0.04) * tw
    ust_oran = rng.uniform(0.35, 0.5)
    ust_n = int(rng.choice([2, 3, 3, 4]))
    alt_n = int(rng.choice([1, 2, 2, 3]))
    r = rng.uniform(0.03, 0.09) * tw
    bolmeler = []
    ic_w = tw - 2 * kenar
    ic_h = th - 2 * kenar - ara
    ust_h = ic_h * ust_oran
    alt_h = ic_h - ust_h
    for satir, (n, y0, yh) in enumerate(((ust_n, kenar, ust_h), (alt_n, kenar + ust_h + ara, alt_h))):
        agirlik = rng.uniform(0.7, 1.4, n)
        agirlik = agirlik / agirlik.sum() * (ic_w - ara * (n - 1))
        x = kenar
        for i in range(n):
            if satir == 0 and n >= 3 and rng.random() < 0.15:  # çorba kâsesi gözü
                cx, cy = x + agirlik[i] / 2, y0 + yh / 2
                bolmeler.append(("o", cx, cy, min(agirlik[i], yh) / 2))
            else:
                bolmeler.append((x, y0, x + agirlik[i], y0 + yh, r))
            x += agirlik[i] + ara
    return bolmeler


def parca_oku(rng: np.random.Generator) -> np.ndarray:
    p = PARCALAR[int(rng.integers(0, len(PARCALAR)))]
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED)  # BGRA


def parca_yapistir(img: np.ndarray, lab: np.ndarray, sinir: np.ndarray, parca: np.ndarray,
                   hedef_alan: float, merkez: tuple[float, float], rng: np.random.Generator) -> None:
    """Parçayı hedef alana ölçekleyip döndürür, sinir maskesiyle kırparak yapıştırır."""
    alfa = parca[..., 3]
    alan = max(1.0, float((alfa > 127).sum()))
    k = np.sqrt(hedef_alan / alan) * rng.uniform(0.8, 1.2)
    k = float(np.clip(k, 0.05, 4.0))
    h, w = parca.shape[:2]
    nw, nh = max(3, int(w * k)), max(3, int(h * k))
    parca = cv2.resize(parca, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    aci = rng.uniform(0, 360)
    M = cv2.getRotationMatrix2D((nw / 2, nh / 2), aci, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    bw, bh = int(nh * sin + nw * cos) + 2, int(nh * cos + nw * sin) + 2
    M[0, 2] += bw / 2 - nw / 2
    M[1, 2] += bh / 2 - nh / 2
    parca = cv2.warpAffine(parca, M, (bw, bh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    x0 = int(merkez[0] - bw / 2)
    y0 = int(merkez[1] - bh / 2)
    H, W = lab.shape
    ax0, ay0 = max(0, x0), max(0, y0)
    ax1, ay1 = min(W, x0 + bw), min(H, y0 + bh)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    p = parca[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    a = p[..., 3:4].astype(np.float32) / 255.0
    a *= sinir[ay0:ay1, ax0:ax1, None]
    # gölge
    golge = cv2.GaussianBlur(a, (0, 0), 3)
    if golge.ndim == 2:
        golge = golge[..., None]
    bolge = img[ay0:ay1, ax0:ax1]
    bolge *= 1 - 0.35 * golge
    # parlaklık/ton farkı (pişmiş, soğumuş yemek)
    renk = p[..., :3].astype(np.float32) * rng.uniform(0.75, 1.15) + rng.uniform(-10, 10, 3)
    img[ay0:ay1, ax0:ax1] = bolge * (1 - a) + renk * a
    yemek = a[..., 0] > 0.5
    lab[ay0:ay1, ax0:ax1][yemek] = 2


SIVI_RENKLERI = [  # BGR
    (60, 120, 210), (50, 100, 200), (40, 160, 215), (60, 180, 220),  # ezogelin / mercimek / domates
    (225, 232, 235), (215, 225, 230),  # cacık / yoğurt
    (40, 80, 130), (30, 60, 100),  # sulu et/sebze yemeği sosu
]


def sivi_doldur(img, lab, bmask, rng, kalinti: bool) -> None:
    h, w = bmask.shape
    renk = np.array(SIVI_RENKLERI[int(rng.integers(0, len(SIVI_RENKLERI)))], np.float32) + rng.uniform(-15, 15, 3)
    if kalinti:  # kaşıkla sıyrılmış ince film ve lekeler
        m = np.zeros((h, w), np.float32)
        ys, xs = np.nonzero(bmask)
        for _ in range(int(rng.integers(2, 8))):
            i = int(rng.integers(0, len(xs)))
            cv2.ellipse(m, (int(xs[i]), int(ys[i])), (int(rng.integers(4, 45)), int(rng.integers(3, 30))),
                        rng.uniform(0, 180), 0, 360, 1.0, -1)
        m = cv2.GaussianBlur(m, (0, 0), rng.uniform(2, 5)) * bmask
        alfa = m * rng.uniform(0.4, 0.95)
    else:
        k = int(rng.integers(2, 10))
        m = cv2.erode(bmask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(np.float32)
        m = cv2.GaussianBlur(m, (0, 0), 1.5) * bmask
        alfa = m * rng.uniform(0.9, 1.0)
    doku = (gurultu_dokusu(h, w, 25, rng) - 0.5)[..., None] * rng.uniform(10, 35)
    sivi = renk + doku
    if renk.mean() > 200 and rng.random() < 0.7:  # cacıkta yeşil nane/salatalık noktaları
        nokta = (rng.random((h, w)) < 0.004).astype(np.float32)
        nokta = cv2.dilate(nokta, np.ones((3, 3), np.uint8))
        sivi = sivi * (1 - nokta[..., None]) + np.array([60, 140, 80], np.float32) * nokta[..., None]
    a = alfa[..., None]
    img[:] = img * (1 - a) + sivi * a
    lab[(alfa > 0.5) & (lab != 255)] = 2
    lab[(alfa > 0.15) & (alfa <= 0.5) & (lab == 1)] = 255


def bolmeyi_doldur(img, lab, bmask, rng) -> None:
    alan = float(bmask.sum())
    if alan < 50:
        return
    if rng.random() < 0.35:  # sıvı yemek
        v = rng.random()
        if v < 0.2:
            silik_kalinti(img, lab, bmask, rng)
            return
        sivi_doldur(img, lab, bmask, rng, kalinti=v < 0.6)
        return
    ys, xs = np.nonzero(bmask)
    u = rng.random()
    if u < 0.22:  # boş göz (çoğu zaman silik izli)
        if rng.random() < 0.7:
            silik_kalinti(img, lab, bmask, rng)
        return
    if rng.random() < 0.4:
        silik_kalinti(img, lab, bmask, rng)
    if u < 0.6:  # artık: kırıntılar ve küçük parçalar
        hedef = rng.uniform(0.01, 0.35) * alan
        parca_boyu = (0.004, 0.06)
    else:  # dolu ya da yarım porsiyon
        hedef = rng.uniform(0.35, 1.0) * alan
        parca_boyu = (0.25, 1.0)
    dolu = 0.0
    deneme = 0
    while dolu < hedef and deneme < 25:
        deneme += 1
        i = int(rng.integers(0, len(xs)))
        a = rng.uniform(*parca_boyu) * alan
        if u >= 0.6 and rng.random() < 0.5:  # porsiyon tek tür yemek
            pass
        parca_yapistir(img, lab, bmask.astype(np.float32), parca_oku(rng), a, (xs[i], ys[i]), rng)
        dolu = float(((lab == 2) & (bmask > 0)).sum())


def leke(img, lab, tmask, rng) -> None:
    """İnce sos/yağ lekesi: belirsiz piksel, 255 (yok say) olarak işaretlenir."""
    ys, xs = np.nonzero(tmask)
    if len(xs) == 0:
        return
    i = int(rng.integers(0, len(xs)))
    m = np.zeros(lab.shape, np.float32)
    cv2.ellipse(m, (int(xs[i]), int(ys[i])), (int(rng.integers(5, 40)), int(rng.integers(3, 25))),
                rng.uniform(0, 180), 0, 360, 1.0, -1)
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(2, 6)) * tmask
    renk = rng.choice([[40, 80, 160], [30, 60, 120], [60, 120, 180], [20, 40, 90]]).astype(np.float32)
    g = rng.uniform(0.15, 0.45)
    img[:] = img * (1 - g * m[..., None]) + renk * g * m[..., None]
    lab[(m > 0.3) & (lab == 1)] = 255


def silik_kalinti(img, lab, bmask, rng) -> None:
    """Boş gözde silik sos izi, serpinti ve sıyırma çizgileri: tepsi (1) olarak kalır.
    Gerçek tepsilerde model bu soluk izleri yemek sanıyordu."""
    h, w = bmask.shape
    ys, xs = np.nonzero(bmask)
    if len(xs) < 50:
        return
    m = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(30, 400))):  # serpinti noktaları
        i = int(rng.integers(0, len(xs)))
        cv2.circle(m, (int(xs[i]), int(ys[i])), int(rng.integers(1, 4)), float(rng.uniform(0.4, 1.0)), -1)
    for _ in range(int(rng.integers(0, 6))):  # kaşık sıyırma izleri
        i = int(rng.integers(0, len(xs)))
        a = rng.uniform(0, np.pi)
        L = rng.uniform(10, 60)
        p0 = (int(xs[i]), int(ys[i]))
        p1 = (int(xs[i] + L * np.cos(a)), int(ys[i] + L * np.sin(a)))
        cv2.line(m, p0, p1, float(rng.uniform(0.5, 1.0)), int(rng.integers(2, 8)))
    m = cv2.GaussianBlur(m, (0, 0), rng.uniform(0.6, 2.0)) * bmask
    renk = np.array(SIVI_RENKLERI[int(rng.integers(0, len(SIVI_RENKLERI)))], np.float32) + rng.uniform(-20, 20, 3)
    g = rng.uniform(0.12, 0.35)
    img[:] = img * (1 - g * m[..., None]) + renk * g * m[..., None]


def catal_kasik(img, lab, tmask, rng) -> None:
    """Paslanmaz çelik çatal/kaşık: sap + kaşık çanağı ya da çatal dişleri; metal yansıması ve parlama."""
    h, w = lab.shape
    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
    uzun = rng.uniform(0.3, 0.55) * max(h, w)
    aci = rng.uniform(0, np.pi)
    ux, uy = np.cos(aci), np.sin(aci)
    bas = (cx - ux * uzun / 2, cy - uy * uzun / 2)
    son = (cx + ux * uzun * 0.25, cy + uy * uzun * 0.25)
    kalin = max(3, int(uzun * rng.uniform(0.03, 0.05)))
    m = np.zeros((h, w), np.uint8)
    cv2.line(m, tuple(map(int, bas)), tuple(map(int, son)), 1, kalin)
    cv2.circle(m, tuple(map(int, bas)), kalin, 1, -1)
    ucx, ucy = cx + ux * uzun * 0.38, cy + uy * uzun * 0.38
    if rng.random() < 0.6:  # kaşık
        cv2.ellipse(m, (int(ucx), int(ucy)), (int(uzun * rng.uniform(0.12, 0.17)), int(uzun * rng.uniform(0.07, 0.1))),
                    np.degrees(aci), 0, 360, 1, -1)
    else:  # çatal: boyun + 4 diş
        nx, ny = -uy, ux
        gen = uzun * 0.07
        cv2.line(m, tuple(map(int, son)), (int(ucx - ux * uzun * 0.05), int(ucy - uy * uzun * 0.05)), 1,
                 int(gen * 1.6))
        for t in np.linspace(-1, 1, 4):
            x0, y0 = ucx - ux * uzun * 0.06 + nx * gen * t * 0.7, ucy - uy * uzun * 0.06 + ny * gen * t * 0.7
            cv2.line(m, (int(x0), int(y0)), (int(x0 + ux * uzun * 0.16), int(y0 + uy * uzun * 0.16)), 1,
                     max(1, int(gen * 0.22)))
    m = m.astype(bool) & (tmask > 0)
    if not m.any():
        return
    # metal: eksen boyunca değişen parlaklık + sıcak/soğuk yansıma tonu + beyaz parlamalar
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    eksen = ((xx - cx) * ux + (yy - cy) * uy) / uzun
    capraz = ((xx - cx) * -uy + (yy - cy) * ux) / max(kalin, 1)
    parlak = rng.uniform(80, 175) + 60 * np.sin(eksen * rng.uniform(4, 12) + rng.uniform(0, 6))         + 30 * np.cos(capraz * rng.uniform(0.5, 2))
    ton = np.array([rng.uniform(0.85, 1.0), rng.uniform(0.9, 1.05), rng.uniform(0.95, 1.2)], np.float32)
    metal = np.clip(parlak[..., None] * ton, 30, 255)
    parlama = (rng.random((h, w)) < 0.002) & m
    metal[cv2.dilate(parlama.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 245
    golge = cv2.GaussianBlur(np.roll(m.astype(np.float32), (3, 3), (0, 1)), (0, 0), 3)
    img *= (1 - 0.3 * golge)[..., None]
    img[m] = metal[m]
    lab[m & (lab != 255)] = 1


def pecete(img, lab, tmask, rng) -> None:
    h, w = lab.shape
    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
    pts = np.array([[cx + rng.uniform(-1, 1) * w * 0.08, cy + rng.uniform(-1, 1) * h * 0.1] for _ in range(7)],
                   np.int32)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [cv2.convexHull(pts)], 1)
    m = m.astype(bool) & (tmask > 0)
    golge = (gurultu_dokusu(h, w, 15, rng) - 0.5) * 40
    img[m] = (rng.uniform(215, 250) + golge[m])[:, None]
    lab[m] = 1


# ---------------------------------------------------------------- sahne
def sahne_uret(tohum: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(tohum)
    random.seed(tohum)
    celik = rng.random() < 0.7
    tw = 600
    th = int(tw * rng.uniform(0.65, 0.8))
    tray = tepsi_dokusu(th, tw, celik, rng)
    lab = np.zeros((th, tw), np.uint8)
    dis = np.zeros((th, tw), np.uint8)
    yuvarlak_dikdortgen(dis, 0, 0, tw - 1, th - 1, rng.uniform(0.03, 0.08) * tw, 1)
    lab[dis > 0] = 1
    # dış kenar parlak bant
    kenar = cv2.erode(dis, np.ones((9, 9), np.uint8))
    tray[(dis > 0) & (kenar == 0)] *= rng.uniform(1.05, 1.2)
    bolme_maskeleri = []
    catal_gozu = None
    for b in bolme_duzeni(tw, th, rng):
        m = np.zeros((th, tw), np.uint8)
        if b[0] == "catal":
            yuvarlak_dikdortgen(m, *b[1:], 1)
            catal_gozu = m
        elif b[0] == "o":
            cv2.circle(m, (int(b[1]), int(b[2])), int(b[3]), 1, -1)
        else:
            yuvarlak_dikdortgen(m, *b, 1)
        bolme_maskeleri.append(m)
        # çukur gölgesi: kenarlarda koyu, ortada hafif
        ic = cv2.GaussianBlur(m.astype(np.float32), (0, 0), rng.uniform(3, 8))
        tray *= (1 - (m - ic * m).clip(0, 1) * rng.uniform(0.2, 0.5))[..., None]
        tray[m > 0] *= rng.uniform(0.85, 1.05)
        cizgi = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        tray[cizgi] *= rng.uniform(0.6, 0.85)
    tray = np.clip(tray, 0, 255)
    # yemekler
    for m in bolme_maskeleri:
        if m is catal_gozu and rng.random() < 0.85:
            continue  # çatal gözünde genelde yemek olmaz
        bolmeyi_doldur(tray, lab, m, rng)
    # bölme dışına taşan ekmek/meyve
    for _ in range(int(rng.integers(0, 3))):
        if rng.random() < 0.5:
            ys, xs = np.nonzero(dis)
            i = int(rng.integers(0, len(xs)))
            parca_yapistir(tray, lab, dis.astype(np.float32), parca_oku(rng), rng.uniform(0.01, 0.05) * tw * th,
                           (xs[i], ys[i]), rng)
    for _ in range(int(rng.integers(0, 4))):
        leke(tray, lab, dis.astype(np.float32), rng)
    for _ in range(int(rng.integers(0, 3))):
        catal_kasik(tray, lab, dis, rng)
    if rng.random() < 0.25:
        pecete(tray, lab, dis, rng)

    # sahneye perspektifle yerleştir
    sahne = masa_zemini(rng)
    aci = np.radians(float(rng.choice([0, 90, 180, 270])) + rng.uniform(-18, 18))
    dik = abs(np.sin(aci)) > 0.7
    olcek = rng.uniform(0.65, 1.15) * (min(G / th, Y / tw) if dik else min(G / tw, Y / th))
    cx = G / 2 + rng.uniform(-0.15, 0.15) * G
    cy = Y / 2 + rng.uniform(-0.15, 0.15) * Y
    kose = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], np.float32) - [tw / 2, th / 2]
    R = np.array([[np.cos(aci), -np.sin(aci)], [np.sin(aci), np.cos(aci)]], np.float32)
    hedef = (kose @ R.T) * olcek + [cx, cy]
    hedef += rng.normal(0, 0.03 * olcek * tw, hedef.shape)  # hafif perspektif
    H = cv2.getPerspectiveTransform((kose + [tw / 2, th / 2]).astype(np.float32), hedef.astype(np.float32))
    tray_w = cv2.warpPerspective(tray.astype(np.float32), H, (G, Y), flags=cv2.INTER_LINEAR)
    dis_w = cv2.warpPerspective(dis.astype(np.float32), H, (G, Y), flags=cv2.INTER_LINEAR)
    lab_w = cv2.warpPerspective(lab, H, (G, Y), flags=cv2.INTER_NEAREST, borderValue=0)
    # tepsi gölgesi masaya
    golge = cv2.GaussianBlur(np.roll(dis_w, (int(rng.integers(2, 10)), int(rng.integers(2, 10))), (0, 1)),
                             (0, 0), 6)
    sahne *= 1 - 0.35 * golge[..., None]
    sahne = sahne * (1 - dis_w[..., None]) + tray_w * dis_w[..., None]
    lab_w[(dis_w > 0.5) & (lab_w == 0)] = 1
    lab_w[(dis_w <= 0.5) & (lab_w != 0)] = 0

    # ışık ve kamera bozulmaları
    yy, xx = np.mgrid[0:Y, 0:G].astype(np.float32)
    egim = 1 + rng.uniform(-0.25, 0.25) * (xx / G - 0.5) + rng.uniform(-0.25, 0.25) * (yy / Y - 0.5)
    sahne *= egim[..., None]
    if rng.random() < 0.4:  # yumuşak gölge (el/kafa gölgesi)
        m = np.zeros((Y, G), np.float32)
        cv2.ellipse(m, (int(rng.uniform(0, G)), int(rng.uniform(0, Y))),
                    (int(rng.uniform(60, 250)), int(rng.uniform(40, 150))), rng.uniform(0, 180), 0, 360, 1.0, -1)
        sahne *= 1 - rng.uniform(0.15, 0.45) * cv2.GaussianBlur(m, (0, 0), 25)[..., None]
    sahne *= rng.uniform(0.6, 1.25)  # pozlama
    sahne *= rng.uniform(0.9, 1.1, 3)  # beyaz dengesi
    if rng.random() < 0.3:  # yeşilimsi kamera tonu (IMX708 AWB)
        sahne[..., 1] *= rng.uniform(1.03, 1.12)
    if rng.random() < 0.4:
        sahne = cv2.GaussianBlur(sahne, (0, 0), rng.uniform(0.5, 1.8))
    sahne += rng.normal(0, rng.uniform(1, 6), sahne.shape)
    sahne = np.clip(sahne, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", sahne, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 95))])
    sahne = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return sahne, lab_w


def _isci(args):
    tohum, cikti = args
    img, lab = sahne_uret(tohum)
    ad = f"sy_{tohum:06d}"
    cv2.imwrite(str(cikti / "goruntuler" / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(cikti / "maskeler" / f"{ad}.png"), lab)
    return ad


def _baslat(parcalar):
    PARCALAR[:] = parcalar


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parcalar", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--adet", type=int, default=6000)
    ap.add_argument("--ilk-tohum", type=int, default=0)
    ap.add_argument("--isci", type=int, default=max(1, mp.cpu_count() - 2))
    a = ap.parse_args()
    (a.cikti / "goruntuler").mkdir(parents=True, exist_ok=True)
    (a.cikti / "maskeler").mkdir(parents=True, exist_ok=True)
    parcalar = sorted(a.parcalar.glob("*.png"))
    print(f"{len(parcalar)} yemek parçası", flush=True)
    isler = [(a.ilk_tohum + i, a.cikti) for i in range(a.adet)]
    with mp.Pool(a.isci, initializer=_baslat, initargs=(parcalar,)) as havuz:
        for i, _ in enumerate(havuz.imap_unordered(_isci, isler, chunksize=8)):
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{a.adet}", flush=True)


if __name__ == "__main__":
    main()
