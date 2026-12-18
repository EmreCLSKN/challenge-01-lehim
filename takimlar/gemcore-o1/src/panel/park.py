"""Mavi dikdortgene park (2026-12-13, takim: "sollama yaptiktan sonra mavi dikdortgene park etmesi lazim").

Pist sonunda soldan saga yesil, MAVI, kirmizi dikdortgen var; mavi 26,5 (en) x 38,5 (boy) cm (takim olctu), robot 24 x 24.
Yanda pay 1,25 cm. Yontem: her karede mavi bolgenin kenarlari yere izdusurulur, bilinen boyutlu dikdortgen oturtulur ->
hedefin robota gore yeri (cm) ve acisi. Hedef enkoder + jiro cercevesinde (dunya) saklanir: kare gecikmesi telafi edilir,
mavi kadrajdan cikinca son bilinen yere enkoderle gidilir. Goruntu ~0,3 sn geride (12 Ara kayitlarinda donus sirasinda
olculdu) -> olcum yalniz robot DURURKEN alinir: dur - bak - git.

Birimler cm ve radyan. Robot cercevesi: X ileri, Y sola, orijin robotun ORTASI. Bu dosya kamera/motor acmaz.
"""
import math
from statistics import median

import cv2
import numpy as np

EN, BOY = 26.5, 38.5                          # cm, takim 2026-12-13
# Lens: o1/kalibrasyon/kalibrasyon_cm3w_20261209.json (640x360, 180 derece cevrilmis goruntu, rms 0,27 px)
K = np.array([[276.28605622, 0.0, 320.88974723], [0.0, 276.05433232, 180.31443511], [0.0, 0.0, 1.0]])
D = np.array([-0.055596682, 0.108383169, -0.002658372, -0.000881611, -0.057749580])
# Montaj: mavinin bilinen olcusunden (kayit 20261212_152459). Kamera oynarsa yeniden olc.
# 12 Ara 12:39 yuvarlanma 0, 15:24'te -2,9 (arada 13:17 carpma); yukseklik ve egim iki kayitta ayni.
# 2026-12-16: kamera oynamis (duran robot, kayit 20261216_135952 kare 853-885: 17 dereceyle artik 1,4 -> 15,5/-1,5 ile 0,28). Geri: 17.0, -2.9
KAM_H, KAM_EGIM, KAM_YUV = 14.5, math.radians(15.5), math.radians(-1.5)
KAM_ILERI, KAM_SOL = 12.0, 0.0                # kameranin robot ortasina gore yeri (VARSAYIM: lens on kenarda, ortada)
KAM_SAPMA = math.radians(-2.0)                # kameranin robota gore donuklugu, + = sola (kayit 20261212_152459, tek yaklasma)

MAVI_HSV = ((104, 45, 50), (126, 255, 235))   # park mavisi H 112-121, parlamada S 59; siyah zemin V 39-69, H < 111
MIN_FARK = 18.0                               # B - R, dikdortgen ici - cevresi
KIRMIZI_HSV, YESIL_HSV = ((8, 50, 60), (17, 255, 255)), ((62, 40, 60), (92, 255, 255))   # yandaki dikdortgenler (kutu H 20-24)
MIN_ALAN = 1500                               # px
EN_UZAK = 110.0                               # cm: daha uzak nokta sayilmaz (1 px > 2 cm)
MAX_ARTIK = 2.0                               # cm: oturtma hatasi bundan buyukse mavi dikdortgen degil


def yere(p, montaj=None):
    """Piksel (N x 2) -> yer noktasi (X ileri, Y sola), KAMERA ayagina gore cm. Ufkun ustu nan."""
    h, eg, yu = montaj or (KAM_H, KAM_EGIM, KAM_YUV)
    u = cv2.undistortPoints(np.asarray(p, float).reshape(-1, 1, 2), K, D)[:, 0]
    c, s = math.cos(yu), math.sin(yu)
    x, y = c * u[:, 0] - s * u[:, 1], s * u[:, 0] + c * u[:, 1]
    a = math.sin(eg) + y * math.cos(eg)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(a > 0.02, h / a, np.nan)
    return np.c_[t * (math.cos(eg) - y * math.sin(eg)), -t * x]


def _uzaklik(P, poz):
    """Noktalarin dikdortgen kenarina isaretli uzakligi (+ disarida). poz (3,) ya da (M, 3) -> (N,) ya da (M, N)."""
    poz = np.asarray(poz, float)
    c, s = np.cos(poz[..., 2:3]), np.sin(poz[..., 2:3])
    dx, dy = P[:, 0] - poz[..., 0:1], P[:, 1] - poz[..., 1:2]
    u, v = np.abs(c * dx + s * dy) - BOY / 2, np.abs(c * dy - s * dx) - EN / 2
    ic = np.maximum(u, v)
    return np.where(ic > 0, np.hypot(np.maximum(u, 0), np.maximum(v, 0)), ic)


_FARK = np.vstack([np.zeros(3), np.diag((0.05, 0.05, 0.002))])
_ADIM = np.array((0.05, 0.05, 0.002))
_SONUM = np.diag((1e-3, 1e-3, 1e-1))
MAX_ACI = math.radians(50)


def oturt(P, ilkler, adim=14):
    """P kenar noktalarina bilinen boyutlu dikdortgeni oturt (Gauss-Newton, butun baslangiclar birlikte: kartta numpy
    cagrisi pahali). Donus: (poz, agirlikli ortalama |artik| cm)."""
    agir = 1.0 / np.maximum(1.0, (np.hypot(P[:, 0], P[:, 1]) / 35.0) ** 2)    # uzakta piksel basina cm ~ mesafe^2
    p = np.array(ilkler, float)
    for k in range(adim):
        R = _uzaklik(P, p[:, None, :] + _FARK)                                # M x 4 x N
        r = R[:, 0]
        J = (R[:, 1:] - r[:, None]) / _ADIM[:, None]                          # M x 3 x N
        Jw = J * (agir / np.maximum(1.0, np.abs(r) / 0.7))[:, None]           # Huber: lekeli kenar cekmesin
        d = np.linalg.solve(Jw @ J.transpose(0, 2, 1) + _SONUM, -(Jw @ r[:, :, None]))[:, :, 0]
        d = np.clip(d, (-8, -8, -0.2), (8, 8, 0.2))
        p = p + d
        if np.abs(d).max() < 0.005:
            break
        if k == 4 and len(p) > 3:                                             # yalniz en iyi ucu surer
            m = np.minimum(np.abs(_uzaklik(P, p)), 8.0) @ agir + 1e3 * (np.abs(p[:, 2]) > MAX_ACI)
            p = p[np.argsort(m)[:3]]
    m = np.abs(_uzaklik(P, p)) @ agir / agir.sum() + 1e3 * (np.abs(p[:, 2]) > MAX_ACI)
    i = int(np.argmin(m))
    return p[i], float(m[i])


def mavi_bul(bgr, tahmin=None, montaj=None):
    """640x360 BGR -> {"x","y","aci"} = dikdortgen merkezinin robot ORTASINA gore yeri (cm) ve boy ekseninin acisi (derece,
    + = sola), "artik" cm, "kenar" = kadraj kenarina degen kenarlar. Yoksa None. tahmin: robot cercevesinde (x, y, radyan)."""
    ufuk = int(K[1, 2] - K[1, 1] * math.tan((montaj or (0, KAM_EGIM))[1])) + 8
    hsv = cv2.cvtColor(bgr[ufuk:], cv2.COLOR_BGR2HSV)
    mk = cv2.morphologyEx(cv2.inRange(hsv, *MAVI_HSV), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, et, st, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
    en = None
    for i in sorted(range(1, n), key=lambda j: -st[j, cv2.CC_STAT_AREA])[:3]:
        if st[i, cv2.CC_STAT_AREA] < MIN_ALAN:
            break
        bx, by, bw, bh = (int(v) for v in st[i, :4])
        x0, y0 = max(0, bx - 13), max(0, by - 13)           # yalniz parcanin cevresi islenir
        ic_m = (et[y0:by + bh + 13, x0:bx + bw + 13] == i).astype(np.uint8)
        # mavi tonlu siyah zemin de HSV'ye girebiliyor: icerisi cevredeki halkadan belirgin daha mavi (B - R) olmali
        halka = cv2.dilate(ic_m, np.ones((25, 25), np.uint8)) & ~cv2.dilate(ic_m, np.ones((7, 7), np.uint8))
        bolge = bgr[ufuk + y0:ufuk + by + bh + 13, x0:bx + bw + 13][::2, ::2].astype(np.int16)
        mavilik, _i, _h = bolge[:, :, 0] - bolge[:, :, 2], ic_m[::2, ::2] > 0, halka[::2, ::2] > 0
        fark = float(np.median(mavilik[_i]) - np.median(mavilik[_h])) if _i.any() and _h.any() else 0.0
        if fark < MIN_FARK:
            continue
        c = max(cv2.findContours(ic_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0] + (x0, y0)
        ust = c[:, 1] <= 2                                                    # ufka degen: duvar/dolap
        if ust.mean() > 0.05:
            continue
        kesik = (c[:, 0] <= 3) | (c[:, 0] >= bgr.shape[1] - 4) | (c[:, 1] >= mk.shape[0] - 4)
        # dikdortgenin goruntusu disbukey: parlamada tirtiklanan kenar iceride kalir -> yalniz zarfa yakin noktalar
        zarf = cv2.convexHull(c.astype(np.int32))[:, 0].astype(float)
        c, kesik_c = c[:: max(1, len(c) // 400)], kesik[:: max(1, len(c) // 400)]
        yon = np.roll(zarf, -1, 0) - zarf
        uz = np.abs(yon[:, 0] * (c[:, 1:2] - zarf[:, 1]) - yon[:, 1] * (c[:, :1] - zarf[:, 0])) / np.maximum(1e-6, np.hypot(*yon.T))
        ic = c[~kesik_c & (uz.min(1) < 1.8)]
        if len(ic) < 40:
            continue
        P = yere(ic[:: max(1, len(ic) // 80)] + (0, ufuk), montaj)
        P = P[np.isfinite(P[:, 0]) & (P[:, 0] < EN_UZAK)]
        if len(P) < 25:
            continue
        uzak, yakin = P[:, 0].max(), P[:, 0].min()
        ilkler = [(m, float(np.median(P[:, 1])), a) for m in (uzak - BOY / 2, yakin + BOY / 2) for a in (-0.4, 0.0, 0.4)]
        if tahmin is not None:
            ilkler = [(tahmin[0] - KAM_ILERI, tahmin[1] - KAM_SOL, tahmin[2] - KAM_SAPMA)] + ilkler[1::3]
        poz, artik = oturt(P, ilkler)
        if artik > MAX_ARTIK:
            continue
        if en is None or artik < en["artik"]:
            c_, s_ = math.cos(KAM_SAPMA), math.sin(KAM_SAPMA)
            en = {"x": float(KAM_ILERI + c_ * poz[0] - s_ * poz[1]), "y": float(KAM_SOL + s_ * poz[0] + c_ * poz[1]),
                  "aci": math.degrees(poz[2] + KAM_SAPMA),
                  "artik": round(artik, 2), "fark": round(fark), "alan": int(st[i, cv2.CC_STAT_AREA]), "kesik": bool(kesik.any()),
                  "komsu": int(cv2.countNonZero(cv2.inRange(hsv, *KIRMIZI_HSV)) + cv2.countNonZero(cv2.inRange(hsv, *YESIL_HSV)))}
    return en


def ciz_noktalari(r, n=60):
    """Cizim: olculen dikdortgenin kenar noktalari (640x360 piksel)."""
    a, t, o = math.radians(r["aci"]), np.linspace(-1, 1, n), np.ones(n)
    u, v = np.r_[t, o, -t, -o] * BOY / 2, np.r_[o, -t, -o, t] * EN / 2
    return yerden(r["x"] + math.cos(a) * u - math.sin(a) * v, r["y"] + math.sin(a) * u + math.cos(a) * v)


def yerden(X, Y):
    """Robot cercevesindeki yer noktalari (cm) -> piksel; kameranin arkasinda kalanlar atilir."""
    X, Y = np.asarray(X, float) - KAM_ILERI, np.asarray(Y, float) - KAM_SOL
    c, s = math.cos(KAM_SAPMA), math.sin(KAM_SAPMA)
    X, Y = c * X + s * Y, -s * X + c * Y
    z = X * math.cos(KAM_EGIM) + KAM_H * math.sin(KAM_EGIM)
    ok = z > 3
    if not ok.any():
        return np.zeros((0, 2))
    x, y = -Y[ok] / z[ok], (KAM_H * math.cos(KAM_EGIM) - X[ok] * math.sin(KAM_EGIM)) / z[ok]
    c, s = math.cos(KAM_YUV), math.sin(KAM_YUV)
    x, y = c * x + s * y, -s * x + c * y
    ic = (np.abs(x) < 1.25) & (np.abs(y) < 0.75)          # kadraj disinda lens modeli gecersiz
    if not ic.any():
        return np.zeros((0, 2))
    return cv2.projectPoints(np.c_[x, y, np.ones(len(x))][ic], np.zeros(3), np.zeros(3), K, D)[0][:, 0]


# --- hareket ---------------------------------------------------------------------------------------------------------
# 2026-12-13 12:33 ilk pist denemesi: panel yavaslayinca goruntu ~1,3 sn geride kaldi; sabit 0,35 sn bekleme yetmedi, robot
# dururken hala hareketli goruntu olculdu -> hedef yanlis. Artik karenin cekildigi an (kamera saati) durustan sonra olmali
# VE son BAK_KARE olcum birbirini tutmali.
DURULMA = 0.25            # sn: durus komutundan sonra robotun gercekten durmasi
# 2026-12-16 takim "cok uzun surede park ediyor, kisalt": basarili park (kayit 20261213_124124) ~23 sn: 7 bakis x 1,5-2 sn
# + yavas hareket (bugun 34 cm yana 13 sn). Bakis 5 -> 3 kare, durak 4 -> 3, uzaktayken guc yuksek. Geri: 5 / (48,22,10,0) / 0,30
BAK_KARE = 3              # duraktaki olcumlerin ortancasi
# 2026-12-16 takim "1 ve 2 yap": kayit 20261216_144231 deneme 1 mavi kadraj kenarinda (yan 38 cm) dururken artik 1,5-2,0 -> 0/5
BAK_ARTIK = 1.5           # cm: durakta kabul (once 1,2)
BAK_YAYILMA = (1.5, 1.0, 2.0)                 # x cm, y cm, aci derece: son olcumler bu kadar yakin olmali
BAK_MAX = 5.0             # sn: bu surede yeterli kare yoksa
TETIK_X = 95.0            # cm: daha uzakta park baslamaz
TETIK_KARE = 4            # art arda kare
TETIK_KOMSU = 600         # px: kirmizi/yesil komsu
# 2026-12-16 takim "1'i yap": hiz 35'te robot kare basina ~3 cm, hiz 50'de ~6 cm gidiyor; 50-80 cm'de oturtma hatasi
# ortanca 0,56-1,00 -> 1,6 cm (1,2 altinda %62-100 -> %10-20 kare), park 38-67 cm yerine 13-21 cm'de basliyordu
# (kayit 20261216_135952, 112741). Yalniz BASLATMA gevsedi; durakta durarak olcum (BAK) 1,2 cm'de kaldi.
# Geri: TETIK_ARTIK, TETIK_SICRAMA = 1.2, 12.0
TETIK_ARTIK = 2.0         # cm (MAX_ARTIK'e esit: komsu kosulu kalir)
TETIK_SICRAMA = 20.0      # cm: art arda iki aday arasi en cok
DURAKLAR = (48.0, 15.0, 0.0)                  # robot ortasi - mavinin ortasi (cm, boy ekseni boyunca)
TOL_YAN = (1.2, 0.8, 0.7)                     # cm; asilirsa ayni durakta duzeltilir (hareket 0,5'te durur)
YAN_KABUL = 1.0                               # cm: duzeltme hakki bitince bu kadarla devam edilir (pay 1,25)
TOL_ACI = (2.5, 1.8, 1.5)                     # derece
TEKRAR = 4                                    # bir durakta en cok duzeltme
GOR_X = 6.0               # cm: mavinin ortasi bundan yakinsa kadrajda yeterli kenar yok -> bakmadan bitir
DON_GUC, YAN_GUC, ILERI_GUC, UZAK_GUC = 0.25, 0.30, 0.22, 0.40    # ilk ikisi HIZALA ile ayni; ileri (son 12 cm / oncesi) OLCULMEDI
YAN_UZAK_GUC, UZAK_X, UZAK_Y = 0.45, 12.0, 6.0   # 2026-12-16: yanda > UZAK_Y cm kalinca hizli; UZAK_GUC 0,30 -> 0,40
GUC_ARTIS, GUC_MAX = 0.25, 0.50               # takilirsa saniyede artis (o eksen icin akilda kalir), tavan
ADIM_SURE = 0.05          # sn, surus dongusu
TAKILMA_MAX, TOPLAM_MAX = 4.0, 60.0           # sn: bu kadar ilerleme yoksa / toplamda
KOPMA_MAX = 20.0          # sn: sinyal kopmasinda (mod DUR) park kaldigi yerden surer; elle surus hemen iptal eder


def _sar(a):
    return (a + 180.0) % 360.0 - 180.0


class Park:
    """Donanim bilmez. konum_guncelle() her surus adiminda, besle() her karede, adim() OTONOM'da cagrilir.
    adim() -> None (park baslamadi: normal surus) ya da (vx, vy, w) komutu (0,0,0 = dur)."""

    def __init__(self):
        self.x = self.y = self.yaw = 0.0      # dunya (enkoder + jiro), cm / derece
        self.teker = None
        self.sifirla()

    def sifirla(self):
        self.asama, self.hedef, self.durak, self.tekrar = "", None, 0, 0
        self.aday, self.olcum, self.ham, self.red, self.hedef_degisti = [], [], None, [], 0
        self.metin, self.sonuc, self.t_son = "", None, None
        self.ek = {"don": 0.0, "yan": 0.0, "ileri": 0.0}

    @property
    def aktif(self):
        return self.asama in ("BAK", "GIT")

    def konum_guncelle(self, teker_cm, yaw):
        """teker: sag on, sag arka, sol on, sol arka (ileri +)."""
        if self.teker is not None:
            d = [a - b for a, b in zip(teker_cm, self.teker)]
            ileri, sol = sum(d) / 4, (d[0] - d[1] - d[2] + d[3]) / 4
            a = math.radians((yaw + self.yaw) / 2)
            self.x += ileri * math.cos(a) - sol * math.sin(a)
            self.y += ileri * math.sin(a) + sol * math.cos(a)
        self.teker, self.yaw = list(teker_cm), yaw

    def _dunya(self, r):
        a = math.radians(self.yaw)
        return (self.x + r["x"] * math.cos(a) - r["y"] * math.sin(a),
                self.y + r["x"] * math.sin(a) + r["y"] * math.cos(a), self.yaw + r["aci"])

    def hata(self, ileri=0.0):
        """Hedef (mavinin ortasindan eksen boyunca `ileri` cm geride) robot cercevesinde: ileri, sol, aci."""
        hx, hy, ha = self.hedef
        hx, hy = hx - ileri * math.cos(math.radians(ha)), hy - ileri * math.sin(math.radians(ha))
        a, dx, dy = math.radians(self.yaw), hx - self.x, hy - self.y
        return math.cos(a) * dx + math.sin(a) * dy, -math.sin(a) * dx + math.cos(a) * dy, _sar(ha - self.yaw)

    def besle(self, r, t):
        """Kameradan gelen son olcum (mavi_bul ciktisi ya da None), t = KARENIN CEKILDIGI an (time.monotonic)."""
        self.ham = r
        if not self.asama:
            uygun = r and r["x"] <= TETIK_X and r["artik"] <= TETIK_ARTIK and r["komsu"] >= TETIK_KOMSU
            if uygun and self.aday and math.hypot(r["x"] - self.aday[-1]["x"], r["y"] - self.aday[-1]["y"]) > TETIK_SICRAMA:
                self.aday = []
            self.aday = (self.aday + [r])[-TETIK_KARE:] if uygun else []
        elif self.asama == "BAK" and r and r["artik"] <= BAK_ARTIK and t - self.t0 >= DURULMA:
            if self.hedef is not None:        # baska bir mavi (dolap, golge) hedefi kaydirmasin
                hx, hy, ha = self._dunya(r)
                if math.hypot(hx - self.hedef[0], hy - self.hedef[1]) > 15 or abs(_sar(ha - self.hedef[2])) > 20:
                    # 2026-12-16 kayit 20261216_144231 deneme 2: 34,5 cm yana kaydiktan sonra 34 kare ayni olcum (x59 y12),
                    # hedeften 15,6 cm farkli -> hepsi atildi, park bitti. Robot dururken tutarli olcumler hedefi gunceller.
                    self.red = (self.red + [r])[-BAK_KARE:]
                    if len(self.red) >= BAK_KARE and self._tutarli(self.red):
                        self.olcum, self.red = list(self.red), []
                        self.hedef_degisti += 1
                    return
            self.red = []
            self.olcum = (self.olcum + [r])[-BAK_KARE:]

    @staticmethod
    def _tutarli(o):
        return all(max(q[k] for q in o) - min(q[k] for q in o) <= s for k, s in zip(("x", "y", "aci"), BAK_YAYILMA))

    def _olcum_tamam(self):
        return len(self.olcum) >= BAK_KARE and self._tutarli(self.olcum)

    def _bak(self, t):
        self.olcum, self.red, self.t0, self.t_ek, self.asama = [], [], t, 0.0, "BAK"

    def _git(self, t):
        self.asama, self.t0, self.ilerleme = "GIT", t, (t, None)

    def _bitir(self, tamam, metin):
        self.asama, self.sonuc, self.metin = "BITTI", tamam, metin
        return 0.0, 0.0, 0.0

    def adim(self, t):
        if not self.asama:
            if len(self.aday) < TETIK_KARE:
                self.metin = "mavi aranıyor" + (f" ({len(self.aday)}/{TETIK_KARE})" if self.aday else "")
                return None
            self.t_bas = t
            self._bak(t)
        elif self.asama == "BITTI":
            return 0.0, 0.0, 0.0
        elif t - self.t_son > 0.4:            # sinyal koptu, robot durdu: hedef duruyor, yeniden bak
            self.t_bas += t - self.t_son
            if self.asama == "GIT":
                self._bak(t)
            else:                             # zaten duruyordu: olcumler gecerli, yalniz sureyi uzat
                self.t_ek += t - self.t_son
        self.t_son = t
        if t - self.t_bas > TOPLAM_MAX:
            return self._bitir(False, "PARK OLMADI: süre doldu")
        return self._adim_bak(t) if self.asama == "BAK" else self._adim_git(t)

    def _adim_bak(self, t):
        n, dur = len(self.olcum), (0.0, 0.0, 0.0)
        self.metin = f"PARK durak {self.durak + 1}/{len(DURAKLAR)} · bakıyor ({n}/{BAK_KARE})"
        if not self._olcum_tamam() and t - self.t0 - self.t_ek < BAK_MAX:
            return dur
        if n >= 3:
            o = {k: median(q[k] for q in self.olcum) for k in ("x", "y", "aci")}
            self.hedef = self._dunya(o)
        elif self.hedef is None:
            return self._bitir(False, "PARK OLMADI: mavi kayboldu")
        elif self.hata()[0] > 30:             # kor gidilecek yol en cok 30 cm
            return self._bitir(False, "PARK OLMADI: mavi görünmüyor")
        x, y, a = self.hata()
        if self.durak == 0 and not self.tekrar:     # zaten yakindaysa geri cekilme en aza insin
            self.ilk = max(34.0, min(DURAKLAR[0], x))
        if abs(y) > TOL_YAN[self.durak] or abs(a) > TOL_ACI[self.durak]:
            if self.tekrar < TEKRAR:
                self.tekrar += 1
            elif abs(y) <= YAN_KABUL and abs(a) <= TOL_ACI[0] and self.durak < len(DURAKLAR) - 1:
                self.durak, self.tekrar = self.durak + 1, 1
            else:
                return self._bitir(False, f"PARK OLMADI: hizalanamadı (yan {y:+.1f} cm, açı {a:+.1f}°)")
        elif self.durak < len(DURAKLAR) - 1:
            self.durak, self.tekrar = self.durak + 1, 1
        self._git(t)
        return dur

    def _adim_git(self, t):
        son = self.durak == len(DURAKLAR) - 1
        x, y, a = self.hata(self.ilk if self.durak == 0 else DURAKLAR[self.durak])
        self.metin = f"PARK durak {self.durak + 1}/{len(DURAKLAR)} · ileri {x:+.0f} yan {y:+.1f} cm açı {a:+.1f}°"
        # sira: yon -> yan -> ileri. Yana kaymadan ileri girilmez (pay 1,25 cm).
        yan_ok = abs(y) <= 0.35 or (getattr(self, "_yan_tamam", False) and abs(y) <= 0.5)
        self._yan_tamam = yan_ok
        if abs(a) > 1.0 and not (abs(a) <= 2.0 and abs(y) > 0.35):
            eksen, kalan = "don", abs(a)
        elif not yan_ok:
            eksen, kalan = "yan", abs(y)
        elif abs(x) > 0.8:
            eksen, kalan = "ileri", abs(x)
        else:
            if son:
                x, y, a = self.hata()
                return self._bitir(True, f"PARK TAMAM · ileri {x:+.1f} yan {y:+.1f} cm açı {a:+.1f}° (hesap)")
            self._bak(t)
            return 0.0, 0.0, 0.0
        # takilma: 0,4 sn'de ilerleme yoksa guc artar (olu bolge yerde olculmedi)
        t_i, once = self.ilerleme
        if once is None or once[0] != eksen or kalan < once[1] - 0.3:
            self.ilerleme = (t, (eksen, kalan))
            t_i = t
        if t - t_i > TAKILMA_MAX:
            return self._bitir(False, "PARK OLMADI: robot ilerlemiyor")
        if t - t_i > 0.4:
            self.ek[eksen] = min(0.28, self.ek[eksen] + GUC_ARTIS * ADIM_SURE)
        ek = self.ek[eksen]
        w = max(-0.15, min(0.15, 0.02 * a))
        if eksen == "don":
            return 0.0, 0.0, math.copysign(min(GUC_MAX, DON_GUC + ek), a)
        if eksen == "yan":
            return 0.0, math.copysign(min(GUC_MAX, (YAN_UZAK_GUC if abs(y) > UZAK_Y else YAN_GUC) + ek), y), w
        return math.copysign(min(GUC_MAX, (UZAK_GUC if abs(x) > UZAK_X else ILERI_GUC) + ek), x), max(-0.08, min(0.08, 0.08 * y)), w


# --- ayri surec ------------------------------------------------------------------------------------------------------
# 2026-12-13: mavi_bul panel surecinde 42 ms yerine ~140 ms surdu (GIL) ve surus/HTTP is parcaciklarini aclikta birakti
# (22 -> 9 fps, tarayici sinyali koptu). Ayri surecte yalniz kendi cekirdegini kullanir; hep EN SON kareyi isler.
BOY_KARE = 640 * 360 * 3


class Servis:
    def __init__(self):
        import subprocess
        import sys
        import threading
        self.p = subprocess.Popen([sys.executable, "-u", __file__, "--servis"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.kosul, self.kare, self.sonuc = threading.Condition(), None, None
        threading.Thread(target=self._dongu, args=(None,), daemon=True).start()

    def ver(self, bgr, t, geri):
        """En son kare (kopyalanir) ve olcum gelince cagrilacak islev: geri(r, t)."""
        with self.kosul:
            self.kare = (bgr.copy(), t, geri)
            self.kosul.notify()

    def _dongu(self, _):
        import json
        while True:
            with self.kosul:
                while self.kare is None:
                    self.kosul.wait()
                (bgr, t, geri), self.kare = self.kare, None
            try:
                self.p.stdin.write(bgr.tobytes())
                self.p.stdin.flush()
                satir = self.p.stdout.readline()
                if not satir:
                    raise RuntimeError("park sureci kapandi")
                geri(json.loads(satir), t)
            except Exception as exc:
                print(f"park servisi: {exc!r}", flush=True)
                return

    def canli(self):
        return self.p.poll() is None


if __name__ == "__main__":
    import json
    import sys
    if sys.argv[1:] == ["--servis"]:
        cv2.setNumThreads(1)
        while True:
            b = sys.stdin.buffer.read(BOY_KARE)
            if len(b) < BOY_KARE:
                break
            sys.stdout.write(json.dumps(mavi_bul(np.frombuffer(b, np.uint8).reshape(360, 640, 3))) + "\n")
            sys.stdout.flush()
