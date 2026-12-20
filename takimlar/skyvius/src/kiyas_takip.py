"""Takipçileri aynı tespitlerle yan yana karşılaştırır (kamera ve model gerekmez).

Her takipçi her senaryoda birkaç farklı tohumla (farklı gürültü) çalıştırılır; tablo
tohumların ortalamasını gösterir. Bütün takipçiler AYNI tespit listesini görür.

Örnekler:
  python kiyas_takip.py                                  # bütün takipçiler, bütün senaryolar
  python kiyas_takip.py --takipci basit --senaryo kapanma,kesisme --tekrar 10
  python kiyas_takip.py --kayit yaklasma_tespit.npz      # gerçek model tespitleriyle (tespit_kaydet.py)
  python kiyas_takip.py --json sonuc.json                # ham sonuçları kaydet

Metriklerin anlamı: olcum.py başındaki açıklama.
"""
import argparse
import json
import sys

import numpy as np

from olcum import degerlendir
from senaryo import SENARYOLAR, kayittan_senaryo, senaryo_uret
from takipciler import takipci_adlari, takipci_olustur

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Tabloda gösterilen sütunlar ve biçimleri. ↑ büyük iyi, ↓ küçük iyi.
SUTUNLAR = [
    ("kapsama", "kapsama%↑", "{:.1f}"),
    ("onay_sn", "onay sn↓", "{:.2f}"),
    ("kimlik_degisim", "kimlik↓", "{:.2f}"),
    ("kopma", "kopma↓", "{:.2f}"),
    ("yanlis_iz", "yanlış iz↓", "{:.2f}"),
    ("yanlis_sn/dk", "yanlış sn/dk↓", "{:.1f}"),
    ("boyut_titreme%", "boyut titr%↓", "{:.2f}"),
    ("merkez_hata%", "merkez%↓", "{:.1f}"),
    ("ttc_hata%", "TTC hata%↓", "{:.1f}"),
    ("ttc_p90%", "TTC p90%↓", "{:.1f}"),
    ("alarm_gecikme", "alarm gec sn", "{:+.2f}"),
    ("alarm_kesinti", "alarm kes↓", "{:.2f}"),
    ("yanlis_alarm", "yanlış alarm↓", "{:.2f}"),
    ("sure_ms", "ms/kare↓", "{:.2f}"),
]


def arguman_al():
    p = argparse.ArgumentParser(description="Takipçi kararlılık kıyası")
    p.add_argument("--takipci", default="hepsi", help=f"virgülle; seçenekler: {', '.join(takipci_adlari())}")
    p.add_argument("--senaryo", default="hepsi", help=f"virgülle; seçenekler: {', '.join(SENARYOLAR)}")
    p.add_argument("--kayit", action="append", default=[],
                   help="tespit_kaydet.py'nin .npz dosyası (gerçek tespitler); birden çok verilebilir")
    p.add_argument("--tekrar", type=int, default=5, help="senaryo başına tohum sayısı")
    p.add_argument("--tohum", type=int, default=0, help="ilk tohum")
    p.add_argument("--fps", type=float, default=25.0, help="benzetim kare hızı (kartta ölçülen ~25)")
    p.add_argument("--esik", type=float, default=0.30, help="güvenilir tespit eşiği (ana.py --esik)")
    p.add_argument("--ttc-esik", type=float, default=2.0)
    p.add_argument("--pencere", type=int, default=10)
    p.add_argument("--gereken", type=int, default=6)
    p.add_argument("--json", default=None, help="ham sonuçları bu dosyaya yaz")
    return p.parse_args()


def ozet(sonuclar):
    """Tohumlar üzerinden ortalama (NaN'ler atlanır)."""
    anahtarlar = sonuclar[0].keys()
    cikti = {}
    for a in anahtarlar:
        v = np.array([s[a] for s in sonuclar], dtype=float)
        cikti[a] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return cikti


def tablo_yaz(baslik, aciklama, satirlar):
    print(f"\n=== {baslik} — {aciklama}")
    ad_gen = max(8, *(len(ad) for ad in satirlar))
    basliklar = [b for _, b, _ in SUTUNLAR]
    hucre = {ad: [("-" if not np.isfinite(o[a]) else f.format(o[a])) for a, _, f in SUTUNLAR]
             for ad, o in satirlar.items()}
    gen = [max(len(b), *(len(hucre[ad][i]) for ad in satirlar)) for i, b in enumerate(basliklar)]
    print(" " * ad_gen + "  " + "  ".join(b.rjust(g) for b, g in zip(basliklar, gen)))
    for ad in satirlar:
        print(ad.ljust(ad_gen) + "  " + "  ".join(h.rjust(g) for h, g in zip(hucre[ad], gen)))


def main():
    a = arguman_al()
    takipciler = takipci_adlari() if a.takipci == "hepsi" else [s.strip() for s in a.takipci.split(",")]
    if a.senaryo == "hepsi":
        senaryolar = [] if a.kayit else list(SENARYOLAR)
    else:
        senaryolar = [s.strip() for s in a.senaryo.split(",")]
    for s in senaryolar:
        if s not in SENARYOLAR:
            raise SystemExit(f"bilinmeyen senaryo '{s}'. Seçenekler: {', '.join(SENARYOLAR)}")

    ayar = dict(pencere=a.pencere, gereken=a.gereken, skor_esik=a.esik)
    print(f"Takipçiler: {', '.join(takipciler)} | tekrar {a.tekrar} | {a.fps:g} fps | "
          f"güvenilir eşik {a.esik} | TTC eşiği {a.ttc_esik} sn")
    ham = {}

    for s in senaryolar:
        satirlar, aciklama = {}, ""
        for ad in takipciler:
            sonuclar = []
            for r in range(a.tekrar):
                sc = senaryo_uret(s, tohum=a.tohum + r, fps=a.fps)
                aciklama = sc.aciklama
                sonuclar.append(degerlendir(sc, takipci_olustur(ad, **ayar), ttc_esik=a.ttc_esik))
            satirlar[ad] = ozet(sonuclar)
            ham.setdefault(s, {})[ad] = sonuclar
        tablo_yaz(s, aciklama, satirlar)

    for yol in a.kayit:
        sc = kayittan_senaryo(yol)
        satirlar = {ad: degerlendir(sc, takipci_olustur(ad, **ayar), ttc_esik=a.ttc_esik) for ad in takipciler}
        ham[sc.ad] = {ad: [v] for ad, v in satirlar.items()}
        tablo_yaz(sc.ad, f"{sc.aciklama}, {len(sc.zamanlar)} kare", satirlar)

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(ham, f, ensure_ascii=False, indent=1)
        print(f"\nHam sonuçlar: {a.json}")


if __name__ == "__main__":
    main()
