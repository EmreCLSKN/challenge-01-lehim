#!/usr/bin/env python3
"""Beyaz Studio'nun "Cihaza hazırla -> T3 Gemstone" paketini (<model>/cihaz_t3gemstone/) takımın model/ klasörüne alır.

    python training/beyaz_paket_al.py --paket "C:/.../modeller/<ad>/cihaz_t3gemstone" --hedef model

Alınanlar: model.onnx, model_bilgisi.json, artifacts/ (tempDir hariç) ve derleme özeti derleme.json.
Alınmayanlar: _derleme/ (kalibrasyon görüntüleri, günlükler), cihaz_cikarim.py, OKU.txt.
Derleme raporundaki araç yolu derleme bilgisayarının kullanıcı adını içerir: yalnız sürüm adı (ör. 11_00_08_00)
yazılır (repoda kişiyi tanımlayabilecek bilgi olmamalı, şartname md. 8). Hedef klasör önce SİLİNİR
(eski paketten dosya kalmasın); bu yüzden --hedef açıkça verilmelidir.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

# ==== AYARLAR ====
ATLANACAK_KLASOR = "tempDir"                  # TIDL derleme ara dosyaları; kartta gerekmez
GITHUB_DOSYA_SINIRI_MB = 100                  # GitHub tek dosyada 100 MB'tan büyüğünü reddeder
MUTLAK_YOL = re.compile(r"/(?:home|root|Users|mnt)/[^\s\"<>]*")
TIDL_SURUMU = re.compile(r"\d\d_\d\d_\d\d_\d\d")
DERLEME_ALANLARI = ("c7x_dugum", "cpu_dugum", "alt_grafik", "gmac", "perfsim_ms", "perfsim_ddr_mb", "bit")


def derleme_ozeti(paket: Path) -> dict:
    """_derleme/rapor.json'dan kartta işe yarayan alanlar; araç yolu yerine yalnız sürüm adı."""
    rapor_yolu = paket / "_derleme" / "rapor.json"
    if not rapor_yolu.is_file():
        raise FileNotFoundError(f"{rapor_yolu} yok: paket T3 için derlenmemiş (Studio'da 'Cihaza hazırla -> T3 Gemstone')")
    rapor = json.loads(rapor_yolu.read_text(encoding="utf-8"))
    if not rapor.get("basarili"):
        raise ValueError(f"derleme başarısız görünüyor ({rapor_yolu}); paket alınmadı")
    surum = TIDL_SURUMU.findall(str(rapor.get("tidl_araclari", "")))
    ozet = {"hedef": "AM67A", "tidl_araclari": surum[-1] if surum else "bilinmiyor"}
    ozet.update({alan: rapor[alan] for alan in DERLEME_ALANLARI if alan in rapor})
    ozet["tensor_bit"] = ozet.pop("bit", None)  # paket_sina.py bu adı okur
    return ozet


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Beyaz T3 paketini model/ klasörüne alır")
    ayristirici.add_argument("--paket", type=Path, required=True, help="Studio çıktısı: <model>/cihaz_t3gemstone")
    ayristirici.add_argument("--hedef", type=Path, required=True, help="takımın model/ klasörü")
    ayarlar = ayristirici.parse_args()
    paket, hedef = ayarlar.paket.resolve(), ayarlar.hedef.resolve()

    try:
        for gerekli in ("model.onnx", "model_bilgisi.json", "artifacts"):
            if not (paket / gerekli).exists():
                raise FileNotFoundError(f"{paket / gerekli} yok: bu bir Beyaz T3 paketi değil")
        ozet = derleme_ozeti(paket)
    except (OSError, ValueError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 1

    if hedef.exists():
        shutil.rmtree(hedef)
    hedef.mkdir(parents=True)
    shutil.copy2(paket / "model.onnx", hedef / "model.onnx")
    shutil.copy2(paket / "model_bilgisi.json", hedef / "model_bilgisi.json")
    shutil.copytree(paket / "artifacts", hedef / "artifacts", ignore=shutil.ignore_patterns(ATLANACAK_KLASOR))
    (hedef / "derleme.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Son denetim: metin dosyalarında derleme bilgisayarının yolu kalmasın, hiçbir dosya GitHub sınırını aşmasın
    sorunlar = []
    for yol in sorted(hedef.rglob("*")):
        if not yol.is_file():
            continue
        boyut_mb = yol.stat().st_size / 1e6
        if boyut_mb > GITHUB_DOSYA_SINIRI_MB:
            sorunlar.append(f"{yol.relative_to(hedef)} {boyut_mb:.0f} MB > {GITHUB_DOSYA_SINIRI_MB} MB (GitHub kabul etmez; "
                            "daha küçük model ya da Git LFS gerekir)")
        if yol.suffix.lower() in (".json", ".txt", ".svg") and MUTLAK_YOL.search(yol.read_text(encoding="utf-8", errors="ignore")):
            sorunlar.append(f"{yol.relative_to(hedef)} mutlak yol içeriyor")
    toplam_mb = sum(yol.stat().st_size for yol in hedef.rglob("*") if yol.is_file()) / 1e6
    bilgi = json.loads((hedef / "model_bilgisi.json").read_text(encoding="utf-8"))
    print(f"Alındı: {hedef} ({toplam_mb:.1f} MB) | {bilgi['ad']} | girdi {bilgi['girdi']['genislik']}x"
          f"{bilgi['girdi']['yukseklik']} | sınıflar {bilgi['siniflar']} | TIDL {ozet['tidl_araclari']}, {ozet['tensor_bit']} bit")
    for sorun in sorunlar:
        print(f"UYARI: {sorun}", file=sys.stderr)
    return 2 if sorunlar else 0


if __name__ == "__main__":
    sys.exit(main())
