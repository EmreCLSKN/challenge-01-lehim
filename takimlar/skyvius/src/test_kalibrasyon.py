"""Kalibrasyonlu (açısal) boyutun yaklaşma hesabına etkisi: sentetik testler.

Çalıştırma: python test_kalibrasyon.py   (kamera, model ve root gerekmez; OpenCV gerekir)

Gerçek kalibrasyonla (src/kalibrasyon_see3cam_1280x720.npz) bir drone 3B'de konumlanır,
kamera döndürülür ve görüntüdeki kutusu kalibrasyonun lens modeliyle hesaplanır.
"""
import sys

import cv2
import numpy as np

from analiz import esige_kalan_sure, yaklasma_hesapla
from kalibrasyon import AcisalBoyut
from takipciler import takipci_olustur
from tespit import Tespit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

KAL = AcisalBoyut()
FPS = 30.0


def kutu_hesapla(mesafe, yaw_der, boy=0.5):
    """Kameradan `mesafe` m ötede, `boy` m'lik küre benzeri drone; kamera yaw_der kadar dönmüş."""
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    nokta = np.c_[boy / 2 * np.cos(a), boy / 2 * np.sin(a), np.full_like(a, mesafe)]
    rvec = np.array([0.0, np.radians(yaw_der), 0.0])
    p, _ = cv2.projectPoints(nokta, rvec, np.zeros(3), KAL.K, KAL.bozulma)
    p = p.reshape(-1, 2)
    return np.array([*p.min(0), *p.max(0)], dtype=np.float32)


def calistir(senaryo, boyut_olcer):
    takipci = takipci_olustur("bytetrack_fo", skor_esik=0.3, boyut_olcer=boyut_olcer)
    durumlar = []
    for k in range(int(3 * FPS)):
        t = k / FPS
        mesafe, yaw = senaryo(t)
        izler = takipci.guncelle([Tespit(kutu_hesapla(mesafe, yaw), 0.9, 0)], t)
        iz = next(i for i in izler if i.kayip == 0)
        if iz.onayli:
            durumlar.append((t, yaklasma_hesapla(iz.gecmis), iz))
    return durumlar


def test_donen_kamera_sahte_yaklasma_uretmez():
    # Drone 10 m'de sabit; kamera 3 sn'de 0°'den -30°'ye döner, drone merkezden sol kenara kayar.
    senaryo = lambda t: (10.0, -10.0 * t)
    # Hızlı (alarm veren) ve yavaş (eğilim gösteren) tahminlerin ikisi de sayılır.
    ham = [yk for t, yk, _ in calistir(senaryo, None) if yk is not None]
    acisal = [yk for t, yk, _ in calistir(senaryo, KAL) if yk is not None]
    ham_yaklasiyor = sum(yk.durum == "yaklasiyor" for yk in ham)
    acisal_yaklasiyor = sum(yk.durum == "yaklasiyor" for yk in acisal)
    print(f"  'yaklaşıyor' denilen kare: piksel boyutu {ham_yaklasiyor}/{len(ham)}, "
          f"açısal boyut {acisal_yaklasiyor}/{len(acisal)}")
    assert acisal_yaklasiyor == 0
    assert ham_yaklasiyor > 0  # düzeltme olmadan sorun gerçekten var


def test_donerken_yaklasan_drone_dogru_ttc():
    # Drone 6 m'den 1 m/sn yaklaşıyor, kamera aynı anda döner. t = 2,5 sn'de gerçek TTC 3,5 sn.
    senaryo = lambda t: (6.0 - t, -8.0 * t)
    son_t, yk, iz = calistir(senaryo, KAL)[-1]
    gercek = 6.0 - son_t
    print(f"  t={son_t:.2f}: tahmini TTC {yk.ttc:.2f} sn (gerçek {gercek:.2f})")
    assert yk.durum == "yaklasiyor" and abs(yk.ttc - gercek) / gercek < 0.10


def test_merkezde_acisal_boyut_piksel_boyutuna_esit():
    cx, cy = KAL.K[0, 2], KAL.K[1, 2]
    g, y = KAL([cx - 30, cy - 20, cx + 30, cy + 20])
    print(f"  merkezde 60x40 px kutu -> {g:.2f} x {y:.2f}")
    assert abs(g - 60) < 0.5 and abs(y - 40) < 0.5


def test_esige_kalan_sure_acisal():
    # Drone 6 m'den 1 m/sn yaklaşıyor, kamera dönmüyor; drone görüntü merkezinde.
    # Merkez-eşdeğer kenar eşiği, 2 m'deki boyuta (≈ f x 0,5 / 2) ayarlanır: gerçek kalan = mesafe - 2.
    senaryo = lambda t: (6.0 - t, 0.0)
    son_t, yk, iz = calistir(senaryo, KAL)[-1]
    esik = 2 * KAL.fx * np.tan(np.arctan(0.25 / 2.0))
    g, y = KAL(iz.kutu)
    kalan = esige_kalan_sure(yk, float(np.sqrt(g * y)), esik)
    gercek = (6.0 - son_t) - 2.0
    print(f"  eşiğe kalan {kalan:.2f} sn (gerçek {gercek:.2f})")
    assert abs(kalan - gercek) < 0.15


if __name__ == "__main__":
    testler = [(ad, f) for ad, f in globals().items() if ad.startswith("test_")]
    for ad, f in testler:
        print(ad)
        f()
        print("  geçti")
    print(f"\n{len(testler)}/{len(testler)} test geçti")
