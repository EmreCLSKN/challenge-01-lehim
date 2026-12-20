"""Kus bakisi serit uydurma (2026-12-08, takim: "once 1 yap").

Model maskesindeki cizgi parcalarini (sinif 2|3) kamera geometrisiyle yere izdusurur (robot cercevesi: X ileri,
Y sola, metre; orijin kamera ayagi). Yere iki PARALEL egri uydurur: serit ortasi c(X) = a0 + a1*X + a2*X^2,
cizgiler c +- SERIT_M/2 (cizgi merkezleri arasi 48,3 cm, takim olcumu). Satir satir esleme yok: tek cizgi de
gorunse serit ortasi tam 24,15 cm yandadir; sol seridin cizgileri ve gurultu kapidan (KAPI_M) uzak kalir.
Hangi cizginin hangisi oldugu (tek cizgi, sol/biz) onceki karenin seridine yakinlikla secilir.

Kamera: surus_o1 GENISLIK_O1_30 olcumu (ufuk -123,9, 2,622 px/satir) + lens 11,5 cm. Duz zeminde yanal
geometri bu iki olcumden gelir; ileri mesafe olcegi (f, egim) dogrulanmadi -> egrilik (a2) olcekli olabilir,
50. satirdaki sapma (piksel) olcekten bagimsizdir.
"""
import numpy as np

SERIT_M = 0.483
W_PX, H_PX, CX, CY = 640, 360, 320.0, 180.0
UFUK, EGIM_PX, KAM_H = -123.9, 2.622, 0.115
EGIM = float(np.arccos(EGIM_PX * KAM_H / SERIT_M))
F = float((CY - UFUK) / np.tan(EGIM))
KAPI_M = 0.08          # nokta, cizgiye bundan uzaksa uydurmaya girmez
TARAMA_S = 0.06        # kaba taramada puan genisligi
ONCEKI_K = 12.0        # puan / m: onceki seritten uzaklasma cezasi (sol seride atlamayi onler)
CIFT_M = 0.12          # ayni satirda merkezleri bu kadar yakin iki parca = cift cizgi
MAX_PARCA_M = 0.16     # daha genis "cizgi" parcasi (zemin, leke) atilir; cift refuj birlesik ~0,11
OKU_SATIR = 50.0


def pikselden_yere(u, v):
    du, dv = np.asarray(u, float) - CX, np.asarray(v, float) - CY
    pay = F * np.sin(EGIM) + dv * np.cos(EGIM)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(pay > 1e-6, KAM_H / pay, np.nan)
    return t * (F * np.cos(EGIM) - dv * np.sin(EGIM)), -t * du


def yerden_piksele(X, Y):
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    zc = X * np.cos(EGIM) + KAM_H * np.sin(EGIM)
    yc = -X * np.sin(EGIM) + KAM_H * np.cos(EGIM)
    return CX + F * (-Y) / zc, CY + F * yc / zc


OKU_X = float(pikselden_yere(CX, OKU_SATIR)[0])


def cizgi_noktalari(m):
    """Maske (h x w) satirlarindaki cizgi parcalarinin merkezleri -> (X, Y, satir) yer noktalari."""
    h, w = m.shape
    sx, sy = W_PX / w, H_PX / h
    c = ((m == 2) | (m == 3)).astype(np.int8)
    d = np.diff(np.pad(c, ((0, 0), (1, 1))), axis=1)
    r1, c1 = np.nonzero(d == 1)
    r2, c2 = np.nonzero(d == -1)
    if len(r1) == 0:
        return np.zeros((0, 3))
    ok = (c1 > 0) & (c2 < w)                     # kenara degen parca: gercek merkezi kadraj disinda
    v = (r1 + 0.5) * sy
    Xa, Ya = pikselden_yere(c1 * sx, v)
    Xb, Yb = pikselden_yere(c2 * sx, v)
    ok &= np.isfinite(Xa) & (np.abs(Ya - Yb) <= MAX_PARCA_M)
    # ayni satirda merkezleri CIFT_M icinde ardisik parcalar = cift cizgi (refuj): tek nokta, dis uclarin ortasi
    # (cizgi_parcalari'ndaki birlestirme gibi). Yoksa alt satirlarda yalniz ic yari gorunup merkez 4 cm kayiyor.
    r1, c1, c2, Ya, Yb = r1[ok], c1[ok], c2[ok], Ya[ok], Yb[ok]
    if len(r1) == 0:
        return np.zeros((0, 3))
    # vektorel (2026-12-08: kartta parca basina numpy cagrisi 40 ms/kare surdu)
    yo = (Ya + Yb) / 2
    birles = np.r_[False, (r1[1:] == r1[:-1]) & (np.abs(yo[1:] - yo[:-1]) <= CIFT_M)]
    bas = np.nonzero(~birles)[0]
    son = np.r_[bas[1:], len(r1)] - 1
    tek = bas == son
    Xm, Ym = pikselden_yere((c1[bas] + c2[son]) / 2 * sx, (r1[bas] + 0.5) * sy)
    # tekil parca: CIFT_M yaninda kadraj kenari varsa esi gorunmuyor olabilir -> belirsiz, atilir
    ue1, _ = yerden_piksele(Xm, Ym + CIFT_M)
    ue2, _ = yerden_piksele(Xm, Ym - CIFT_M)
    belirsiz = tek & ((np.minimum(ue1, ue2) < 0) | (np.maximum(ue1, ue2) > W_PX))
    k = ~belirsiz
    return np.stack([Xm[k], Ym[k], r1[bas][k].astype(float)], 1)


def _cizgiye_uzaklik(a, X, Y):
    c = a[0] + a[1] * X + a[2] * X * X
    dl, dr = Y - (c + SERIT_M / 2), Y - (c - SERIT_M / 2)
    return np.where(np.abs(dl) <= np.abs(dr), dl, dr), np.abs(dl) <= np.abs(dr)


def uydur(m, onceki=None, tam=False):
    """tam=True: onceki verilse de tum aralik taranir (ceza yine onceki seride gore).
    Donus: None (cizgi yok/az) ya da {"a": (a0,a1,a2), "sapma_px", "sol", "sag", "noktalar", "egri", "puan"}."""
    P = cizgi_noktalari(m)
    if len(P) < 3:
        return None
    X, Y = P[:, 0], P[:, 1]
    on = np.array(onceki if onceki is not None else (0.0, 0.0, 0.0), float)
    # 1) kaba tarama (a0, a1, a2); a2 = -1/(2R): R 0,33 m -> -1,5. Onceki serit varsa yalniz cevresi
    #    (kartta tam tarama 143 ms/kare olculdu, 2026-12-08); yoksa tum aralik.
    if onceki is not None and not tam:
        A0 = on[0] + np.arange(-0.10, 0.101, 0.02)
        A1 = on[1] + np.arange(-0.2, 0.201, 0.1)
        A2 = on[2] + np.array([-0.5, 0.0, 0.5])
    else:   # iki asama: egrilik 3 degerle kaba, sonra en iyinin cevresinde ince (kartta 112 -> ~1/3)
        A0 = np.arange(-0.6, 0.601, 0.02)
        A1 = np.arange(-1.0, 1.001, 0.1)
        A2 = np.array([-1.5, 0.0, 1.5])
    X, Y = X.astype(np.float32), Y.astype(np.float32)

    def tara(A0, A1, A2):
        c = A0[:, None, None, None] + A1[None, :, None, None] * X + A2[None, None, :, None] * X * X
        d = np.minimum(np.abs(Y - c - SERIT_M / 2), np.abs(Y - c + SERIT_M / 2))
        p = (np.clip(1 - (d / TARAMA_S) ** 2, 0, None).sum(-1)
             - ONCEKI_K * np.abs(A0[:, None, None] - on[0]) - 0.5 * np.abs(A2[None, None, :] - on[2]))
        i, j, l = np.unravel_index(np.argmax(p), p.shape)
        return np.array([A0[i], A1[j], A2[l]]), float(p[i, j, l]), int(p.size)

    a, puan, aday = tara(A0, A1, A2)
    if onceki is None or tam:
        a, puan, aday2 = tara(a[0] + np.arange(-0.04, 0.041, 0.02), a[1] + np.array([-0.1, 0.0, 0.1]),
                              np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]))
        aday += aday2
    # 2) incelt: kapidaki noktalarla iki paralel cizgiye en kucuk kareler (a2 hafif sifira cekilir)
    for _ in range(3):
        r, sol = _cizgiye_uzaklik(a, X, Y)
        k = np.abs(r) <= KAPI_M
        if k.sum() < 3:
            return None
        hedef = Y[k] - np.where(sol[k], SERIT_M / 2, -SERIT_M / 2)
        Am = np.stack([np.ones(k.sum()), X[k], X[k] ** 2], 1)
        if np.ptp(X[k]) < 0.08:                  # kisa gorus: egrilik cozulemez, taramadaki kalir
            b, *_ = np.linalg.lstsq(Am[:, :2], hedef - a[2] * X[k] ** 2, rcond=None)
            a = np.array([b[0], b[1], a[2]])
        else:
            Ar = np.vstack([Am, [0, 0, 0.02]])   # a2 icin hafif sifira cekme (m^2 olceginde)
            b, *_ = np.linalg.lstsq(Ar, np.r_[hedef, 0.0], rcond=None)
            a = b
    r, sol = _cizgiye_uzaklik(a, X, Y)
    k = np.abs(r) <= KAPI_M
    yc = a[0] + a[1] * OKU_X + a[2] * OKU_X ** 2
    u, _ = yerden_piksele(OKU_X, yc)
    # cizim: gorulen X araliginda serit ortasi -> goruntu noktalari (90x160 izgara) + egri (360 olcek, y - oku)
    Xs = np.linspace(X[k].min(), X[k].max(), 12) if k.any() else np.array([OKU_X])
    cs = a[0] + a[1] * Xs + a[2] * Xs ** 2
    us, vs = yerden_piksele(Xs, cs)
    ul, _ = yerden_piksele(Xs, cs + SERIT_M / 2)      # uydurmanin o satirda sandigi sol / sag cizgi
    ur, _ = yerden_piksele(Xs, cs - SERIT_M / 2)
    h, w = m.shape
    # 4. alan (kaynak, 640 px): surus_o1.ciz() noktadan bu x'lere ince referans cizgisi ceker (takim 16:33 "neden kaldirdin")
    noktalar = [(int(v / (H_PX / h)), float(uu / (W_PX / w)), "iki", (float(l), float(r)))
                for uu, v, l, r in zip(us, vs, ul, ur) if 0 <= v < H_PX]
    egri = None
    if len(Xs) >= 3:
        cc = np.polyfit(vs - OKU_SATIR, us, 2)
        egri = (cc.tolist(), OKU_SATIR, float(vs.min()), float(vs.max()))
    return {"a": tuple(float(x) for x in a), "sapma_px": float(np.clip(u - CX, -320, 320)),
            "sol": int((k & sol).sum()), "sag": int((k & ~sol).sum()), "noktalar": noktalar, "egri": egri,
            "puan": puan, "aday": aday}


class Takip:
    """2026-12-08 takim "sonra 2": kus bakisi seridi kareden kareye Kalman ile izler.

    Durum x = (a0, a1, a2) (serit ortasi egrisi, kamera ayagina gore). Tahmin: sabit model + jiro yaw degisimi
    (verilirse a1 -= d_yaw); surec gurultusu Q. Olcum: uydur() (onceki = filtre durumu). Kapi: Mahalanobis^2 >
    KAPI_D2 ise olcum reddedilir (tahmin kalir); RED_MAX ardisik retten sonra olcum kabul edilir (sifirlama).
    Olcum yoksa KAYIP_MAX kareye kadar tahmin verilir, sonra None (robot durur, satir yontemindeki gibi).
    """
    Q = np.diag([0.01 ** 2, 0.04 ** 2, 0.3 ** 2])       # kare basina surec gurultusu (~20 kare/sn)
    R = np.diag([0.012 ** 2, 0.04 ** 2, 0.5 ** 2])      # olcum gurultusu (iki cizgi, bol nokta)
    KAPI_D2 = 16.0                                       # ki-kare 3 sd ~%99,9
    RED_MAX = 5
    KAYIP_MAX = 10

    def __init__(self):
        self.x, self.P, self.red, self.kayip = None, None, 0, 0

    def _tahmin(self, d_yaw):
        if d_yaw:
            self.x = self.x + np.array([0.0, -np.tan(d_yaw), 0.0])
        self.P = self.P + self.Q

    def _cikti(self, olcum, red, tahmin):
        a = self.x
        yc = a[0] + a[1] * OKU_X + a[2] * OKU_X ** 2
        u, _ = yerden_piksele(OKU_X, yc)
        o = dict(olcum) if olcum else {"sol": 0, "sag": 0, "noktalar": [], "egri": None, "puan": 0.0}
        o.update({"a": tuple(float(v) for v in a), "sapma_px": float(np.clip(u - CX, -320, 320)), "red": red,
                  "tahmin": tahmin, "ham_a": olcum["a"] if olcum else None})
        return o

    def isle(self, olcum, d_yaw=0.0):
        """Bir olcum (uydur sonucu ya da None) isle; filtrelenmis sonuc ya da None."""
        if self.x is not None:
            self._tahmin(d_yaw)
        if olcum is None:
            if self.x is None:
                return None
            self.kayip += 1
            if self.kayip > self.KAYIP_MAX:
                self.x, self.P = None, None
                return None
            return self._cikti(None, False, True)
        self.kayip = 0
        z = np.array(olcum["a"], float)
        R = self.R.copy()
        if min(olcum.get("sol", 1), olcum.get("sag", 1)) == 0:   # tek cizgi: yanal belirsizlik buyur
            R[0, 0] *= 4
        if self.x is None:
            self.x, self.P, self.red = z, R, 0
            return self._cikti(olcum, False, False)
        y = z - self.x
        S = self.P + R
        d2 = float(y @ np.linalg.solve(S, y))
        if d2 > self.KAPI_D2:
            self.red += 1
            if self.red <= self.RED_MAX:
                return self._cikti(olcum, True, True)
            self.x, self.P, self.red = z, R, 0        # kalici degisim: kabul
            return self._cikti(olcum, False, False)
        self.red = 0
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(3) - K) @ self.P
        return self._cikti(olcum, False, False)

    def guncelle(self, m, d_yaw=0.0):
        dar = self.x is not None and self.red == 0 and self.kayip == 0   # red/kayip sonrasi tam tarama
        olcum = uydur(m, onceki=None if self.x is None else tuple(self.x), tam=not dar)
        return self.isle(olcum, d_yaw)
