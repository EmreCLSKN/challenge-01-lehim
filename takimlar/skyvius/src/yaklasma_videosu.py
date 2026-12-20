"""Takip + alarm katmanini test etmek icin SENTETIK yaklasma videosu uretir.

Gercek bir test goruntusundeki drone kesilip gokyuzu arka planina, bilinen bir
yaklasma yasasina gore buyuyerek yapistirilir. Boylece dogru cevap bilinir:
  mesafe(t) = d0 - v*t,  carpisma ani T sn
  ekrandaki boyut ~ 1/mesafe  =>  olcek(t) = T / (T - t)
  gercek TTC(t) = T - t

Model gercek goruntuyu gorur (sentetik olan sahne, tespit degil).
Kullanim: python3 yaklasma_videosu.py <test_klasoru> <cikis.mp4> [carpisma_sn] [fps]
"""
import os, sys
import cv2, numpy as np

TEST = sys.argv[1]
CIKIS = sys.argv[2]
T = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0     # carpisma ani (sn)
FPS = float(sys.argv[4]) if len(sys.argv) > 4 else 30.0
GEN, YUK = 1280, 720
SON = T * 0.88                                            # carpismadan hemen once kes
rng = np.random.default_rng(7)

def kutu_oku(ad, w, h):
    a = np.loadtxt(os.path.join(TEST, "etiketler", ad + ".txt"), ndmin=2)[0]
    return np.array([(a[1]-a[3]/2)*w, (a[2]-a[4]/2)*h, (a[1]+a[3]/2)*w, (a[2]+a[4]/2)*h])

# --- drone kirpintisi: gokyuzu arka planli, koyu drone (temiz maske cikar) ---
KAYNAK = "125694"
im = cv2.imread(os.path.join(TEST, "goruntuler", KAYNAK + ".jpg"))
h, w = im.shape[:2]
x1, y1, x2, y2 = kutu_oku(KAYNAK, w, h).astype(int)
pay = int(0.12 * max(x2-x1, y2-y1))
x1, y1 = max(0, x1-pay), max(0, y1-pay)
x2, y2 = min(w, x2+pay), min(h, y2+pay)
sprite = im[y1:y2, x1:x2].copy()
sh, sw = sprite.shape[:2]
# Drone gokyuzunden koyu: Otsu ile ayir, en buyuk parcayi tut, kenari yumusat.
g = cv2.cvtColor(sprite, cv2.COLOR_BGR2GRAY)
_, ot = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
ot = cv2.morphologyEx(ot, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
nlab, lab, stats, _ = cv2.connectedComponentsWithStats(ot, 8)
if nlab > 1:
    en_buyuk = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ot = np.where(lab == en_buyuk, 255, 0).astype(np.uint8)
ot = cv2.dilate(ot, np.ones((3,3), np.uint8))          # pervane uclarini kaybetme
maske = cv2.GaussianBlur(ot.astype(np.float32)/255.0, (5,5), 0)
print(f"drone kirpintisi: {sw}x{sh} | maske dolulugu {maske.mean():.2f} (kaynak {KAYNAK}.jpg)")

# --- gokyuzu arka plani ---
ARKA = "123158"   # mavi gokyuzu
bg = cv2.imread(os.path.join(TEST, "goruntuler", ARKA + ".jpg"))
bg = cv2.resize(bg, (GEN, YUK), interpolation=cv2.INTER_CUBIC)

# --- olcekleme: baslangic boyutu, carpisma anina gore ---
BAS_BOY = 42.0                      # t=0'da drone'un kenar uzunlugu (piksel)
yazici = cv2.VideoWriter(CIKIS, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (GEN, YUK))
n = int(SON * FPS)
gercek = []
for i in range(n):
    t = i / FPS
    olcek = T / (T - t)                       # 1/mesafe ile orantili
    boy = BAS_BOY * olcek
    k = boy / max(sw, sh)
    nw, nh = max(2, int(round(sw*k))), max(2, int(round(sh*k)))
    if nw >= GEN or nh >= YUK:
        break
    s = cv2.resize(sprite, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    m = cv2.resize(maske, (nw, nh), interpolation=cv2.INTER_LINEAR)[..., None]
    # yatay suruklenme + kucuk titreme (takipcinin hiz tahminini calistirir)
    cx = GEN*0.34 + (GEN*0.16) * (t/SON) + rng.normal(0, 0.8)
    cy = YUK*0.33 + (YUK*0.05) * np.sin(2*np.pi*t/3.1) + rng.normal(0, 0.8)
    px, py = int(round(cx - nw/2)), int(round(cy - nh/2))
    px, py = max(0, min(GEN-nw, px)), max(0, min(YUK-nh, py))
    kare = bg.copy()
    bolge = kare[py:py+nh, px:px+nw].astype(np.float32)
    kare[py:py+nh, px:px+nw] = (s.astype(np.float32)*m + bolge*(1-m)).astype(np.uint8)
    kare = np.clip(kare.astype(np.int16) + rng.normal(0, 2.0, kare.shape).astype(np.int16), 0, 255).astype(np.uint8)
    yazici.write(kare)
    gercek.append((t, px, py, nw, nh, T - t))
yazici.release()
np.savetxt(CIKIS + ".gercek.txt", np.array(gercek),
           header="t px py gen yuk gercek_ttc", fmt="%.4f")
print(f"{len(gercek)} kare yazildi -> {CIKIS}")
print(f"  carpisma ani T={T:.1f} sn | drone {gercek[0][3]}x{gercek[0][4]} px -> {gercek[-1][3]}x{gercek[-1][4]} px")
print(f"  gercek TTC: {gercek[0][5]:.2f} sn -> {gercek[-1][5]:.2f} sn")
print(f"  --ttc-esik 2.0 ile alarm t={T-2.0:.2f} sn civarinda baslamali")
