#!/usr/bin/env python3
"""PX4 ucus kayitlarindan demo kare klasoru hazirlar.

Her kayittan yalnizca kalkistan 1 sn once ile inisten 1 sn sonrasi arasindaki kareler alinir
(yerde bekleme kesilir) ve tum odalar tek bir sirali klasore (drone/ + takip/) yazilir.
"""
import argparse
import csv
import os
import shutil


def ucus_araligi(kayit):
    """konum.csv'den drone'un yerden kesildigi (z > 0.15 m) ilk ve son simulasyon zamani."""
    havada = [float(r["t"]) for r in csv.DictReader(open(os.path.join(kayit, "konum.csv")))
              if float(r["z"]) > 0.15]
    return (min(havada) - 1.0, max(havada) + 1.0) if havada else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kayitlar", nargs="+", required=True)
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    for alt in ("drone", "takip"):
        shutil.rmtree(os.path.join(a.cikti, alt), ignore_errors=True)
        os.makedirs(os.path.join(a.cikti, alt))
    n = 0
    for kayit in a.kayitlar:
        aralik = ucus_araligi(kayit)
        if aralik is None:
            print("ucus yok:", kayit)
            continue
        zamanlar = {"drone": {}, "takip": {}}
        for r in csv.DictReader(open(os.path.join(kayit, "kareler.csv"))):
            zamanlar[r["tur"]][int(r["no"])] = float(r["t"])
        takip_t = sorted((t, no) for no, t in zamanlar["takip"].items())
        bas = n
        for no, t in sorted(zamanlar["drone"].items()):
            if not aralik[0] <= t <= aralik[1]:
                continue
            kaynak = os.path.join(kayit, "drone", f"kare_{no:05d}")
            hedef = os.path.join(a.cikti, "drone", f"kare_{n:05d}")
            shutil.copyfile(kaynak + ".jpg", hedef + ".jpg")
            if os.path.exists(kaynak + ".txt"):
                shutil.copyfile(kaynak + ".txt", hedef + ".txt")
            if takip_t:  # zamana en yakin takip karesi
                tk = min(takip_t, key=lambda x: abs(x[0] - t))[1]
                shutil.copyfile(os.path.join(kayit, "takip", f"kare_{tk:05d}.jpg"),
                                os.path.join(a.cikti, "takip", f"kare_{n:05d}.jpg"))
            n += 1
        print(f"{kayit}: {n - bas} kare ({aralik[1] - aralik[0]:.1f} sn)")
    print(f"toplam {n} kare, 12 kare/sn ile {n / 12:.0f} sn")


if __name__ == "__main__":
    main()
