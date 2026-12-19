#!/usr/bin/env python3
"""Telefonla çekilen rehberli fotoğrafları kesip 13 sınıfa etiketler (yalnızca eğitim verisi).

Fotoğraflar telefon_dizisi.json'daki adımlarla aynı sırada çekilmiştir: 0. fotoğraf boş tahta,
sonrakiler sırasıyla her hamleden sonraki pozisyon. Sıra dosya adına (ya da --sira exif ile
çekim zamanına) göre belirlenir.

Köşeler boş tahtada otomatik bulunur (ya da --koseler ile a8,h8,h1,a1 sırasında verilir).
Telefon çekimler arasında biraz kaymış olabileceği için her fotoğraf boş tahta fotoğrafına
özellik eşleme (ORB + RANSAC homografi) ile hizalanır; köşeler buna göre taşınır.

    python3 training/telefon_hazirla.py --foto ~/veri/telefon/ham --cikti ~/veri/telefon_kareler
"""
from __future__ import annotations

import argparse
import re
import json
import sys
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))
import tahta  # noqa: E402
from kamera import otomatik_koseler  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
EN_BUYUK = 2000  # işlem için uzun kenar (telefon fotoğrafları çok büyük)


def oku(yol: Path) -> np.ndarray:
    img = cv2.imread(str(yol))
    if img is None:
        raise SystemExit(f"okunamadı: {yol} (HEIC ise JPEG'e çevirin)")
    o = EN_BUYUK / max(img.shape[:2])
    return cv2.resize(img, None, fx=o, fy=o, interpolation=cv2.INTER_AREA) if o < 1 else img


def exif_zamani(yol: Path) -> str:
    try:
        from PIL import Image
        return Image.open(yol)._getexif().get(36867, "") or yol.name
    except Exception:
        return yol.name


class Hizalayici:
    """Bir fotoğrafı referans (boş tahta) fotoğrafına hizalayan homografi."""

    def __init__(self, ref: np.ndarray, koseler: np.ndarray):
        self.orb = cv2.ORB_create(6000)
        gri = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        # Tahtanın içi taşlarla değişir; eşlemeyi tahta kenarı ve çevresinden yap
        maske = np.full(gri.shape, 255, np.uint8)
        merkez = koseler.mean(axis=0)
        ic = (koseler - merkez) * 0.85 + merkez
        cv2.fillPoly(maske, [np.int32(ic)], 0)
        self.kp, self.des = self.orb.detectAndCompute(gri, maske)
        self.esle = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def homografi(self, img: np.ndarray):
        kp, des = self.orb.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        if des is None or len(kp) < 20:
            return None, 0
        es = sorted(self.esle.match(self.des, des), key=lambda m: m.distance)[:800]
        if len(es) < 20:
            return None, 0
        a = np.float32([self.kp[m.queryIdx].pt for m in es])
        b = np.float32([kp[m.trainIdx].pt for m in es])
        H, ic = cv2.findHomography(a, b, cv2.RANSAC, 4.0)
        return H, int(ic.sum()) if ic is not None else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--foto", type=Path, required=True, help="fotoğraf klasörü (çekim sırasıyla)")
    ap.add_argument("--cikti", type=Path, default=Path.home() / "veri" / "telefon_kareler")
    ap.add_argument("--dizi", type=Path, default=KOK / "training" / "telefon_dizisi.json")
    ap.add_argument("--sira", choices=["ad", "exif"], default="ad")
    ap.add_argument("--koseler", help="boş tahta fotoğrafında a8,h8,h1,a1: 'x,y x,y x,y x,y' (işlem boyutunda)")
    ap.add_argument("--baslangic", type=int, default=0, help="ilk fotoğrafın adım numarası")
    ap.add_argument("--dondur", type=int, default=0,
                    help="otomatik köşeler görüntüde sol üstten başlar; a8 sol üstte değilse kaç adım kaydırılsın "
                         "(ör. a1 sol üstte, beyaz solda: 1)")
    ap.add_argument("--hizalama", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--kontrol", type=Path, help="düzeltilmiş tahtaları ızgarayla bu klasöre yaz")
    a = ap.parse_args()

    dizi = json.loads(a.dizi.read_text())
    fotolar = sorted((p for p in a.foto.iterdir() if p.suffix.lower() in UZANTILAR),
                     key=exif_zamani if a.sira == "exif" else (lambda p: p.name))
    print(f"{len(fotolar)} fotoğraf, dizide {len(dizi)} adım")
    if len(fotolar) + a.baslangic > len(dizi):
        print("UYARI: fotoğraf sayısı adım sayısından fazla; fazlası atlanacak")

    adlar = [p.stem for p in fotolar]
    bos_no = adlar.index("adim-000") if "adim-000" in adlar else 0 - a.baslangic
    ref = oku(fotolar[bos_no]) if bos_no >= 0 else None
    if a.koseler:
        koseler = np.float32([[float(v) for v in p.split(",")] for p in a.koseler.split()])
    else:
        if ref is None:
            raise SystemExit("boş tahta fotoğrafı yok; --koseler verin")
        koseler = otomatik_koseler(ref)
        if koseler is None:
            raise SystemExit("boş tahtada köşeler bulunamadı; --koseler ile verin")
        koseler = np.roll(koseler, -a.dondur, axis=0)
    hiz = Hizalayici(ref, koseler) if a.hizalama and ref is not None else None

    for s in tahta.SINIFLAR:
        (a.cikti / "train" / s).mkdir(parents=True, exist_ok=True)
    if a.kontrol:
        a.kontrol.mkdir(parents=True, exist_ok=True)
    toplam = 0
    for i, yol in enumerate(fotolar):
        # Otomatik çekim sayfasının dosyaları adım numarasını taşır (adim-012.jpg); yoksa sıra kullanılır
        m = re.match(r"adim-(\d+)$", yol.stem)
        n = int(m.group(1)) if m else i + a.baslangic
        adim = dizi[n] if n < len(dizi) else None
        if adim is None:
            break
        img = oku(yol)
        k = koseler
        if hiz is not None and yol != fotolar[bos_no]:
            H, ic = hiz.homografi(img)
            if H is not None and ic >= 40:
                k = cv2.perspectiveTransform(koseler.reshape(-1, 1, 2), H).reshape(4, 2)
            else:
                print(f"  {yol.name}: hizalama zayıf ({ic} eşleşme), sabit köşeler kullanıldı")
        duz = tahta.duzlestir(img, k)
        ad = f"tel-{adim['no']:03d}"
        for j, (kesit, sinif) in enumerate(zip(tahta.kare_kesitleri(duz), tahta.fen_etiketleri(adim["fen"]))):
            cv2.imwrite(str(a.cikti / "train" / sinif / f"{ad}_{tahta.kare_adi(j)}.jpg"), kesit,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            toplam += 1
        if a.kontrol:
            kontrol_resmi(duz, adim, a.kontrol / f"{ad}.jpg")
        print(f"  {yol.name} -> adım {adim['no']}: {adim['talimat']}")
    print(f"{toplam} kare yazıldı: {a.cikti / 'train'}")


def kontrol_resmi(duz, adim, yol):
    img = duz.copy()
    k, kenar = tahta.KARE_PX, int(tahta.KENAR * tahta.KARE_PX)
    for i in range(9):
        cv2.line(img, (kenar + i * k, kenar), (kenar + i * k, kenar + 8 * k), (0, 0, 255), 1)
        cv2.line(img, (kenar, kenar + i * k), (kenar + 8 * k, kenar + i * k), (0, 0, 255), 1)
    for j, s in enumerate(tahta.fen_etiketleri(adim["fen"])):
        if s != "bos":
            r, c = divmod(j, 8)
            cv2.putText(img, tahta.SINIF_SEMBOL[s], (kenar + c * k + 4, kenar + r * k + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imwrite(str(yol), img)


if __name__ == "__main__":
    main()
