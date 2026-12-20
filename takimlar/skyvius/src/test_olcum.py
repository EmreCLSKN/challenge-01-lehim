"""Ölçüm düzeneğinin kendisini sınar: metrikler bilinen hataları doğru sayıyor mu?

Sahte takipçiler doğru cevabı kopyalar ve bilerek tek bir hata yapar (kimlik değiştirir,
bir süre kaybolur, yanlış iz açar). Metrik tam o hatayı, o kadar saymalı.
Çalıştırma: python test_olcum.py
"""
import sys
from collections import deque

import numpy as np

from olcum import degerlendir
from senaryo import DRONE, senaryo_uret
from takip import Iz
from takipciler import takipci_adlari, takipci_olustur

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class Kopyaci:
    """Gerçek kutuları birebir iz olarak döndüren sahte takipçi. Bozma kancaları:
    degistir_kare: o kareden sonra kimlik numarası değişir
    kayip_araligi: (k1, k2) arasında iz 'görülmedi' (kayip > 0) olarak döner
    yanlis_kare:   bu karelerde gerçeğe karşılık gelmeyen ek bir onaylı drone izi döner
    """

    def __init__(self, senaryo, degistir_kare=None, kayip_araligi=None, yanlis_kare=()):
        self.sc, self.k = senaryo, -1
        self.degistir_kare, self.kayip_araligi, self.yanlis_kare = degistir_kare, kayip_araligi, set(yanlis_kare)
        self.gecmis = {o.no: deque() for o in senaryo.nesneler}  # TTC hesabı için (zaman, gen, yük)

    def guncelle(self, tespitler, zaman):
        self.k += 1
        k, izler = self.k, []
        for o in self.sc.nesneler:
            if not o.gorunur[k]:
                continue
            kim = o.no + (100 if self.degistir_kare is not None and k >= self.degistir_kare else 0)
            x1, y1, x2, y2 = o.kutular[k]
            self.gecmis[o.no].append((zaman, x2 - x1, y2 - y1))
            iz = Iz(kim, o.sinif, o.kutular[k].copy(), 0.9, zaman, kimlik=kim, gecmis=self.gecmis[o.no])
            if self.kayip_araligi and self.kayip_araligi[0] <= k < self.kayip_araligi[1]:
                iz.kayip = 1
            izler.append(iz)
        if k in self.yanlis_kare:
            izler.append(Iz(999, DRONE, np.array([5, 5, 25, 20], np.float32), 0.9, zaman, kimlik=999))
        return izler


def _sc(ad="kapanma"):
    return senaryo_uret(ad, tohum=1)


def test_kusursuz_takipci():
    sc = _sc("kesisme")
    m = degerlendir(sc, Kopyaci(sc))
    print(f"  kapsama {m['kapsama']:.1f}  kimlik {m['kimlik_degisim']}  kopma {m['kopma']}  boyut hata {m['boyut_hata%']:.2f}")
    assert m["kapsama"] == 100.0 and m["kimlik_degisim"] == 0 and m["kopma"] == 0
    assert m["yanlis_iz"] == 0 and m["boyut_hata%"] < 1e-3 and m["boyut_titreme%"] < 1e-3


def test_kimlik_degisimi_sayilir():
    sc = _sc()
    m = degerlendir(sc, Kopyaci(sc, degistir_kare=40))
    assert m["kimlik_degisim"] == 1 and m["kopma"] == 0


def test_kopma_ve_kapsama():
    sc = _sc()
    n_gorunur = int(sc.nesneler[0].gorunur.sum())
    gorunur_kayip = int(sc.nesneler[0].gorunur[20:30].sum())
    m = degerlendir(sc, Kopyaci(sc, kayip_araligi=(20, 30)))
    beklenen = 100.0 * (n_gorunur - gorunur_kayip) / n_gorunur
    print(f"  kapsama {m['kapsama']:.2f} (beklenen {beklenen:.2f})  kopma {m['kopma']}")
    assert abs(m["kapsama"] - beklenen) < 1e-6 and m["kopma"] == 1 and m["kimlik_degisim"] == 0


def test_senaryo_kapanmasi_kopma_sayilmaz():
    # Nesne görünmezken eşleşmemek kopma değildir: kusursuz takipçi kapanma senaryosunda 0 kopma.
    sc = _sc("kapanma")
    assert (~sc.nesneler[0].gorunur).sum() > 10
    assert degerlendir(sc, Kopyaci(sc))["kopma"] == 0


def test_yanlis_iz_sayilir():
    sc = _sc()
    m = degerlendir(sc, Kopyaci(sc, yanlis_kare=range(10, 35)))
    print(f"  yanlış iz {m['yanlis_iz']}  yanlış sn/dk {m['yanlis_sn/dk']:.1f}")
    assert m["yanlis_iz"] == 1 and m["yanlis_sn/dk"] > 0 and m["kapsama"] == 100.0


def test_yaklasmada_kusursuz_alarm_zamaninda():
    # Kusursuz kutularla TTC hatası küçük, alarm gerçek TTC eşiğe indiğinde başlamalı.
    sc = _sc("yaklasma")
    m = degerlendir(sc, Kopyaci(sc))
    print(f"  TTC hata {m['ttc_hata%']:.2f}%  alarm gecikme {m['alarm_gecikme']:+.2f} sn  kesinti {m['alarm_kesinti']}")
    assert m["ttc_hata%"] < 3.0 and abs(m["alarm_gecikme"]) < 0.15
    assert m["alarm_kesinti"] == 0 and m["yanlis_alarm"] == 0


def test_senaryolar_tekrarlanabilir():
    a, b = senaryo_uret("kalabalik", tohum=3), senaryo_uret("kalabalik", tohum=3)
    assert len(a.tespitler) == len(b.tespitler)
    assert all(len(x) == len(y) for x, y in zip(a.tespitler, b.tespitler))
    assert np.allclose(a.tespitler[50][0].kutu, b.tespitler[50][0].kutu)


def test_kayitli_takipciler_sozlesmeye_uyar():
    sc = senaryo_uret("kesisme", tohum=0)
    for ad in takipci_adlari():
        tk = takipci_olustur(ad, pencere=10, gereken=6, skor_esik=0.3)
        for z, tespitler in zip(sc.zamanlar[:40], sc.tespitler[:40]):
            izler = tk.guncelle(tespitler, float(z))
        assert izler, ad
        for iz in izler:
            assert isinstance(iz, Iz) and iz.kutu.shape == (4,) and iz.gecmis is not None, ad
        assert any(iz.onayli for iz in izler), ad


if __name__ == "__main__":
    testler = [(ad, f) for ad, f in sorted(globals().items()) if ad.startswith("test_") and callable(f)]
    hata = 0
    for ad, f in testler:
        print(ad)
        try:
            f()
            print("  GEÇTİ")
        except AssertionError as e:
            hata += 1
            print(f"  KALDI {e}")
    print(f"\n{len(testler) - hata}/{len(testler)} test geçti")
    sys.exit(1 if hata else 0)
