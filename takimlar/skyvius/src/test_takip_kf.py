"""Kalman filtreli takipçilerin testleri (kamera ve model gerekmez).

Çalıştırma: python test_takip_kf.py
"""
import itertools
import sys

import numpy as np

from takip_kf import KfAyar, KalmanKutu, macar, xywh
from takipciler import takipci_olustur
from tespit import Tespit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FPS = 25.0
DRONE = 0


def kutu(cx, cy, s):
    return np.array([cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2], dtype=np.float32)


class MatrisKalman:
    """Karşılaştırma için 8x8 matrislerle yazılmış tam Kalman filtresi (yavaş ama apaçık)."""

    def __init__(self, k, zaman, a):
        self.a, self.kk = a, KalmanKutu(k, zaman, a)  # r_std ve ilk değerler için
        self.x = self.kk.x.copy()
        self.P = np.diag(np.concatenate([self.kk.p11, self.kk.p22]))
        self.t = zaman

    def tahmin(self, zaman):
        dt = zaman - self.t
        F = np.eye(8)
        F[range(4), range(4, 8)] = dt
        w, h = self.x[2], self.x[3]
        s = np.sqrt(w * h)
        q = np.array([self.a.ivme * s, self.a.ivme * s, self.a.boy_ivme * w, self.a.boy_ivme * h]) ** 2
        G = np.zeros((8, 4))
        G[range(4), range(4)] = dt * dt / 2
        G[range(4, 8), range(4)] = dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ np.diag(q) @ G.T
        self.t = zaman

    def guncelle(self, k):
        z = xywh(k)
        H = np.hstack([np.eye(4), np.zeros((4, 4))])
        R = np.diag(self.kk.r_std(z) ** 2)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(8) - K @ H) @ self.P


def test_eksen_ayrik_filtre_tam_filtreye_esit():
    rng = np.random.default_rng(0)
    a = KfAyar()
    hizli = KalmanKutu(kutu(300, 200, 30), 0.0, a)
    tam = MatrisKalman(kutu(300, 200, 30), 0.0, a)
    t = 0.0
    for k in range(60):
        t += rng.uniform(0.03, 0.09)  # değişken kare aralığı
        hizli.tahmin(t)
        tam.tahmin(t)
        if k % 7 == 3:
            continue  # ara ara ölçüm yok
        olcum = kutu(300 + 80 * t + rng.normal(0, 2), 200 + rng.normal(0, 2), 30 * (1 + 0.2 * t))
        hizli.guncelle(olcum)
        tam.guncelle(olcum)
    fark = np.abs(hizli.x - tam.x).max()
    pfark = max(np.abs(hizli.p11 - np.diag(tam.P)[:4]).max(), np.abs(hizli.p22 - np.diag(tam.P)[4:]).max())
    print(f"  durum farkı {fark:.2e}, kovaryans farkı {pfark:.2e}")
    assert fark < 1e-6 and pfark < 1e-6
    # Eksenler arası çapraz kovaryans gerçekten sıfır kalıyor mu (ayrıştırmanın dayanağı)
    blok = tam.P.copy()
    for i in range(4):
        for j in (i, i + 4):
            blok[i, j] = blok[j, i] = blok[i + 4, j] = blok[j, i + 4] = 0
    assert np.abs(blok).max() < 1e-9


def test_macar_kaba_kuvvetle_ayni():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n, m = int(rng.integers(1, 6)), int(rng.integers(1, 6))
        C = rng.uniform(0, 10, (n, m))
        C[rng.random((n, m)) < 0.3] = np.inf
        sonuc = macar(C)
        anahtar = (-len(sonuc), round(sum(C[i, j] for i, j in sonuc), 9))
        en_iyi = None
        for p in (itertools.permutations(range(m), n) if n <= m else itertools.permutations(range(n), m)):
            ciftler = list(zip(range(n), p)) if n <= m else [(r, j) for j, r in enumerate(p)]
            ciftler = [(i, j) for i, j in ciftler if np.isfinite(C[i, j])]
            k = (-len(ciftler), round(sum(C[i, j] for i, j in ciftler), 9))
            en_iyi = k if en_iyi is None or k < en_iyi else en_iyi
        assert anahtar == en_iyi


def _onayla(tk, cx=400, cy=300, s=30, vx=60, n=15, skor=0.9, t0=0.0):
    """Sabit hızla giden drone'u n kare besler, izi döndürür."""
    for k in range(n):
        t = t0 + k / FPS
        izler = tk.guncelle([Tespit(kutu(cx + vx * t, cy, s), skor, DRONE)], t)
    return [iz for iz in izler if iz.onayli][0], t


def test_mahalanobis_kapisi_sicramayi_reddeder():
    # Onaylı izden 10 boyut uzaktaki tek karelik yanlış tespit ize bağlanmamalı.
    tk = takipci_olustur("kalman", skor_esik=0.3)
    iz, t = _onayla(tk)
    kimlik, eski = iz.kimlik, iz.kutu.copy()
    t += 1 / FPS
    tk.guncelle([Tespit(kutu(400 + 60 * t + 300, 300, 30), 0.9, DRONE)], t)
    print(f"  iz kayıp sayacı {iz.kayip} (1 olmalı), kutu sıçramadı: {np.abs(iz.kutu - eski).max() < 1e-6}")
    assert iz.kayip == 1 and iz.kimlik == kimlik
    t += 1 / FPS
    tk.guncelle([Tespit(kutu(400 + 60 * t, 300, 30), 0.9, DRONE)], t)
    assert iz.kayip == 0 and iz.kimlik == kimlik


def test_sert_donuste_kimlik_korunur():
    # Drone aniden ters yöne dönüp hızlanırsa sabit hızlı tahmin yanılır. Kimlik yeni bir
    # adaya geçmemeli: son gözlemden kurtarma (kalman'da 2 kare gecikmeli kilit önlemi).
    for ad in ("bytetrack", "ocsort", "kalman"):
        tk = takipci_olustur(ad, skor_esik=0.3)
        iz, t = _onayla(tk, vx=60, n=20)
        kimlik = iz.kimlik
        x = 400 + 60 * t
        for k in range(25):
            t += 1 / FPS
            x -= 400 / FPS  # 400 px/sn ters yön
            izler = tk.guncelle([Tespit(kutu(x, 300, 30), 0.9, DRONE)], t)
        onayli = [i.kimlik for i in izler if i.onayli and i.kayip == 0]
        print(f"  {ad}: dönüşten sonra görünen kimlikler {onayli} (önceki {kimlik})")
        assert onayli == [kimlik], ad


def test_bytetrack_dusuk_skorla_kopmaz():
    # Skor 6 kare boyunca 0,2'ye iniyor (güvenilir eşik 0,3): ByteTrack izi düşük skorla sürdürmeli.
    tk = takipci_olustur("bytetrack", skor_esik=0.3)
    iz, t = _onayla(tk, n=12)
    for k in range(6):
        t += 1 / FPS
        tk.guncelle([Tespit(kutu(400 + 60 * t, 300, 30), 0.2, DRONE)], t)
        assert iz.kayip == 0, f"{k}. düşük skorlu karede iz koptu"
    # basit takipçi aynı durumda izi kaybeder (karşılaştırma)
    tb = takipci_olustur("basit", skor_esik=0.3)
    izb, t = _onayla(tb, n=12)
    t += 1 / FPS
    tb.guncelle([Tespit(kutu(400 + 60 * t, 300, 30), 0.2, DRONE)], t)
    assert izb.kayip == 1


def test_bytetrack_dusuk_skorla_yeni_iz_acmaz():
    tk = takipci_olustur("bytetrack", skor_esik=0.3)
    for k in range(30):
        izler = tk.guncelle([Tespit(kutu(300, 300, 30), 0.25, DRONE)], k / FPS)
    assert not izler


def test_ocsort_kapanmadan_donen_izi_yakalar():
    # 0,8 sn kapanma (20 kare) sonra drone devam ediyor: aynı kimlik dönmeli.
    for ad in ("ocsort", "bytetrack", "kalman"):
        tk = takipci_olustur(ad, skor_esik=0.3)
        iz, t = _onayla(tk, vx=120, n=15)
        kimlik = iz.kimlik
        for k in range(20):
            t += 1 / FPS
            tk.guncelle([], t)
        t += 1 / FPS
        izler = tk.guncelle([Tespit(kutu(400 + 120 * t, 300, 30), 0.9, DRONE)], t)
        gorunen = [i.kimlik for i in izler if i.onayli and i.kayip == 0]
        print(f"  {ad}: kapanma sonrası {gorunen} (önceki {kimlik})")
        assert gorunen == [kimlik], ad


def test_filtre_kutusu_ham_olcumden_az_titrer():
    rng = np.random.default_rng(3)
    tk = takipci_olustur("kalman", skor_esik=0.3)
    ham, filtre = [], []
    for k in range(80):
        t = k / FPS
        s = 40 * (1 + rng.normal(0, 0.05))
        izler = tk.guncelle([Tespit(kutu(400, 300, s), 0.9, DRONE)], t)
        if k > 20:
            ham.append(s)
            filtre.append(np.sqrt((izler[0].kutu[2] - izler[0].kutu[0]) * (izler[0].kutu[3] - izler[0].kutu[1])))
    print(f"  boyut σ: ham {np.std(ham):.2f} px, filtre {np.std(filtre):.2f} px")
    assert np.std(filtre) < 0.5 * np.std(ham)


def test_aykiri_boyut_ttc_gecmisine_girmez():
    # Sabit boyutlu drone; tek karede üst üste binen küçük bir kutu (yarı boyut) ize bağlanıyor.
    # O ölçüm TTC geçmişine girmemeli ve sahte "yaklaşıyor" alarmı doğmamalı.
    from analiz import alarm_nedenleri, yaklasma_hesapla
    for ad in ("bytetrack", "ocsort", "kalman"):
        tk = takipci_olustur(ad, skor_esik=0.3)
        iz, t = _onayla(tk, vx=0, n=30, s=40)
        n_once = len(iz.gecmis)
        t += 1 / FPS
        tk.guncelle([Tespit(kutu(400, 300, 20), 0.9, DRONE)], t)
        assert len(iz.gecmis) == n_once or iz.gecmis[-1][1] > 40, ad  # küçük kutu eklenmedi
        alarm = False
        for k in range(8):
            t += 1 / FPS
            tk.guncelle([Tespit(kutu(400, 300, 40), 0.9, DRONE)], t)
            alarm |= bool(alarm_nedenleri(iz, yaklasma_hesapla(iz.gecmis), None, 1280, 720, {DRONE}, 2.0))
        assert not alarm, ad


def test_boyut_gercekten_degisirse_kabul_edilir():
    # Boyut kalıcı olarak 1,6 katına çıkarsa (ör. kutu tanımı değişti) birkaç kare sonra kabul edilmeli.
    tk = takipci_olustur("kalman", skor_esik=0.3)
    iz, t = _onayla(tk, vx=0, n=30, s=40)
    for k in range(10):
        t += 1 / FPS
        tk.guncelle([Tespit(kutu(400, 300, 64), 0.9, DRONE)], t)
    s = np.sqrt((iz.kutu[2] - iz.kutu[0]) * (iz.kutu[3] - iz.kutu[1]))
    print(f"  10 kare sonra filtre boyutu {s:.1f} px (yeni boyut 64)")
    assert s > 55 and iz.gecmis[-1][1] > 60


def test_ttc_gecmisi_ham_olcum_tutar():
    # Varsayılan: gecmis'e ham ölçüm yazılır (analiz.py'nin varsayımı); kalman_f filtreyi yazar.
    rng = np.random.default_rng(4)
    tk, tf = takipci_olustur("kalman", skor_esik=0.3), takipci_olustur("kalman_f", skor_esik=0.3)
    for k in range(30):
        t = k / FPS
        b = kutu(400, 300, 40 * (1 + rng.normal(0, 0.05)))
        a, f = tk.guncelle([Tespit(b, 0.9, DRONE)], t)[0], tf.guncelle([Tespit(b, 0.9, DRONE)], t)[0]
    assert abs(a.gecmis[-1][1] - (b[2] - b[0])) < 1e-4
    assert abs(f.gecmis[-1][1] - (b[2] - b[0])) > 1e-4


if __name__ == "__main__":
    testler = [(ad, f) for ad, f in globals().items() if ad.startswith("test_") and callable(f)]
    hata = 0
    for ad, f in testler:
        print(ad)
        try:
            f()
            print("  geçti")
        except AssertionError as e:
            hata += 1
            print(f"  KALDI {e}")
    print(f"\n{len(testler) - hata}/{len(testler)} test geçti")
    sys.exit(1 if hata else 0)
