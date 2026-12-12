#!/usr/bin/env python3
"""Test seti ile eğitim verisi arasında sızıntı (aynı ya da neredeyse aynı görüntü) arar.

Şartname md. 5: demo videosunda, test verisi olarak sunulan içeriğin modelin başarımında avantaj
yaratmadığı gösterilmelidir. Bu betik bunun ön koşulunu sayıyla kanıtlar: test-seti/ içindeki hiçbir
görüntünün eğitim/doğrulama verisinde birebir ya da çok benzer bir kopyası olmamalı.

İki denetim yapar:
  1. Birebir kopya: dosya içeriğinin SHA256 özeti aynı.
  2. Yakın kopya: 64 bitlik fark özeti (dHash) arasındaki Hamming uzaklığı ESIK'ten küçük ya da eşit.
     Yeniden boyutlandırılmış ya da yeniden sıkıştırılmış kopyalar bu yolla yakalanır.

Bu denetim gerekli ama yeterli değildir. Ölçüm (gerçek duba videosu, kareler 2 sn arayla): ardışık
karelerin dHash uzaklığı 1-20 arası, medyan 9; eşik 6'da 56 ardışık çiftin yalnızca 22'si yakalandı.
Yani aynı videodan seçilmiş kareleri bu betik güvenilir biçimde ayıramaz; bölme VİDEO/GÜN/SAHNE
bazında yapılmalı (training/README.md).

Bilgisayarda (Pillow ya da OpenCV gerekir):
    python training/sizinti_kontrol.py --egitim D:/veri/egitim D:/veri/dogrulama --test test-seti/goruntuler
Çıkış kodu: 0 = sızıntı yok, 1 = kopya bulundu, 2 = kullanım hatası.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

# ==== AYARLAR ====
ESIK = 6                     # dHash Hamming uzaklığı; 0-64 arası. 6 ve altı pratikte "aynı kare" demek.
UZANTILAR = (".jpg", ".jpeg", ".png", ".bmp")
GOSTERILECEK_EN_COK = 20     # raporda listelenecek en fazla eşleşme


def goruntuleri_bul(klasorler: list[Path]) -> list[Path]:
    yollar = []
    for klasor in klasorler:
        if not klasor.is_dir():
            raise FileNotFoundError(f"klasör yok: {klasor}")
        yollar += sorted(yol for yol in klasor.rglob("*") if yol.suffix.lower() in UZANTILAR)
    return yollar


def gri_kucult(yol: Path) -> np.ndarray:
    """Görüntüyü 9x8 gri tonlu diziye indirir. Önce Pillow, yoksa OpenCV denenir."""
    try:
        from PIL import Image
        with Image.open(yol) as resim:
            return np.asarray(resim.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.float32)
    except ImportError:
        pass
    import cv2  # Pillow yoksa
    resim = cv2.imread(str(yol), cv2.IMREAD_GRAYSCALE)
    if resim is None:
        raise OSError(f"görüntü okunamadı: {yol}")
    return cv2.resize(resim, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float32)


def dhash(yol: Path) -> np.uint64:
    """Yatay komşu pikseller arası parlaklık farkının işaretinden 64 bitlik özet. Ölçek ve sıkıştırma
    değişikliklerine dayanıklıdır; içerik değişince bitler değişir."""
    kucuk = gri_kucult(yol)
    bitler = (kucuk[:, 1:] > kucuk[:, :-1]).flatten()
    return np.uint64(int("".join("1" if bit else "0" for bit in bitler), 2))


def sha256(yol: Path) -> str:
    ozet = hashlib.sha256()
    with open(yol, "rb") as dosya:
        for parca in iter(lambda: dosya.read(1 << 20), b""):
            ozet.update(parca)
    return ozet.hexdigest()


def ozetle(yollar: list[Path], etiket: str) -> tuple[list[str], np.ndarray]:
    sha_listesi, dhash_listesi = [], []
    for sira, yol in enumerate(yollar, 1):
        sha_listesi.append(sha256(yol))
        dhash_listesi.append(dhash(yol))
        if sira % 500 == 0 or sira == len(yollar):
            print(f"  {etiket}: {sira}/{len(yollar)} görüntü özetlendi", flush=True)
    return sha_listesi, np.array(dhash_listesi, dtype=np.uint64)


def hamming_matrisi(test_ozetleri: np.ndarray, egitim_ozetleri: np.ndarray) -> np.ndarray:
    """(T, E) Hamming uzaklıkları. XOR'un bitleri sayılır (popcount, uint8 görünümü üzerinden)."""
    fark = test_ozetleri[:, None] ^ egitim_ozetleri[None, :]
    return np.unpackbits(fark.view(np.uint8).reshape(*fark.shape, 8), axis=-1).sum(axis=-1)


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Test seti ile eğitim verisi arasında kopya arar.")
    ayristirici.add_argument("--egitim", type=Path, nargs="+", required=True,
                             help="eğitim ve doğrulama görüntülerinin klasörleri (alt klasörler dahil)")
    ayristirici.add_argument("--test", type=Path, default=Path("test-seti/goruntuler"),
                             help="test görüntülerinin klasörü (varsayılan: test-seti/goruntuler)")
    ayristirici.add_argument("--esik", type=int, default=ESIK, help=f"dHash Hamming eşiği (varsayılan {ESIK})")
    ayarlar = ayristirici.parse_args()

    try:
        egitim_yollari = goruntuleri_bul(ayarlar.egitim)
        test_yollari = goruntuleri_bul([ayarlar.test])
    except FileNotFoundError as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2
    if not egitim_yollari or not test_yollari:
        print(f"HATA: görüntü bulunamadı (eğitim {len(egitim_yollari)}, test {len(test_yollari)})", file=sys.stderr)
        return 2

    print(f"Eğitim {len(egitim_yollari)} görüntü, test {len(test_yollari)} görüntü; eşik {ayarlar.esik}")
    egitim_sha, egitim_dhash = ozetle(egitim_yollari, "eğitim")
    test_sha, test_dhash = ozetle(test_yollari, "test")

    egitim_sha_dizini = {}
    for yol, ozet in zip(egitim_yollari, egitim_sha):
        egitim_sha_dizini.setdefault(ozet, yol)
    birebir = [(test_yolu, egitim_sha_dizini[ozet]) for test_yolu, ozet in zip(test_yollari, test_sha)
               if ozet in egitim_sha_dizini]

    yakin = []
    birebir_testler = {test_yolu for test_yolu, _ in birebir}
    # Test seti en fazla ~500 görüntü; satır satır gitmek belleği (T x E) yerine (E) ile sınırlar.
    for test_no, test_yolu in enumerate(test_yollari):
        if test_yolu in birebir_testler:  # zaten birebir kopya olarak raporlandı
            continue
        uzakliklar = hamming_matrisi(test_dhash[test_no:test_no + 1], egitim_dhash)[0]
        en_yakin = int(np.argmin(uzakliklar))
        if uzakliklar[en_yakin] <= ayarlar.esik:
            yakin.append((test_yolu, egitim_yollari[en_yakin], int(uzakliklar[en_yakin])))

    print(f"\nBirebir kopya: {len(birebir)}")
    for test_yolu, egitim_yolu in birebir[:GOSTERILECEK_EN_COK]:
        print(f"  {test_yolu.name}  ==  {egitim_yolu}")
    print(f"Yakın kopya (Hamming <= {ayarlar.esik}, birebirler hariç): {len(yakin)}")
    for test_yolu, egitim_yolu, uzaklik in sorted(yakin, key=lambda kayit: kayit[2])[:GOSTERILECEK_EN_COK]:
        print(f"  {test_yolu.name}  ~{uzaklik}~  {egitim_yolu}")

    if birebir or yakin:
        print("\nSIZINTI VAR: bu test görüntülerini test setinden çıkarın ya da eğitim verisinden ayırın.")
        return 1
    print("\nSızıntı bulunmadı (birebir ve yakın kopya yok).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
