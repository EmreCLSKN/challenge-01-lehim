#!/usr/bin/env python3
"""TrashNet (MIT) indirme ve 4 sınıfa (pet, cam, metal, kagit-karton) eşleme betiği (G-11).

`training/acik_veri_hazirla.py` içindeki TrashNet (MIT) indirme, EXIF temizleme ve 4 sınıf +
OOD (`trash`) eşleme mantığını kod tekrarı yapmadan yeniden kullanır; yalnızca TrashNet
gerektiren akışlar (ör. Model A ablasyonu `G-22` veya çevrimdışı `--yerel-zip` kurulumu)
için TACO indirmeden hızlı ve tekrarlanabilir bir giriş noktası sunar.

Eşleme (`TRASHNET_ESLEME`):
  - plastic   -> pet
  - glass     -> cam
  - metal     -> metal
  - paper     -> kagit-karton
  - cardboard -> kagit-karton
  - trash     -> ood (`trashnet_ood/ood/`, `test-seti/goruntuler/` içine konmaz; K-19)

Komut satırı yolları çalışma dizini içinde olmalıdır (repoya görsel kopyalanmaz; K-20).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

_TRAINING_DIZINI = Path(__file__).resolve().parent
if str(_TRAINING_DIZINI) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIZINI))

import acik_veri_hazirla as avh  # noqa: E402
import saha_foto_hazirla as sfh  # noqa: E402

ONBELLEK_KLASORU = "_indirme_onbellek"
TRASHNET_ZIP_ADI = "trashnet-dataset-resized.zip"


def trashnet_esleme_tablosu() -> dict[str, str]:
    """TrashNet ham klasör adlarının 4 ana sınıf + ood eşlemesini döndürür."""
    return dict(avh.TRASHNET_ESLEME)


def _yerel_zip_yerlestir(yerel_zip: Path, veri_koku: Path) -> Path:
    if not yerel_zip.is_file():
        raise FileNotFoundError(f"Yerel TrashNet arşivi bulunamadı: {yerel_zip}")
    onbellek = sfh.guvenli_yol_coz(ONBELLEK_KLASORU, kok=veri_koku)
    onbellek.mkdir(parents=True, exist_ok=True)
    hedef_zip = sfh.guvenli_yol_coz(TRASHNET_ZIP_ADI, kok=onbellek)
    if yerel_zip.resolve() != hedef_zip.resolve():
        shutil.copy2(yerel_zip, hedef_zip)
    return hedef_zip


def ozet_olustur(kayitlar: list[dict]) -> dict:
    """Hazırlanan TrashNet kayıtlarından sınıf dağılımı ve lisans özeti üretir."""
    egitim_sayac = Counter(
        k["sinif"] for k in kayitlar if k["bolme"] == avh.BOLME_TRASHNET_EGITIM
    )
    ood_sayisi = sum(1 for k in kayitlar if k["bolme"] == avh.BOLME_TRASHNET_OOD)
    return {
        "veri_seti": "TrashNet",
        "lisans": avh.LISANS_MIT,
        "kaynak_url": avh.TRASHNET_URL,
        "sinif_sirasi": list(sfh.GECERLI_SINIFLAR),
        "esleme": trashnet_esleme_tablosu(),
        "egitim_sinif_dagilimi": {s: egitim_sayac.get(s, 0) for s in sfh.GECERLI_SINIFLAR},
        "egitim_toplam": sum(egitim_sayac.values()),
        "ood_toplam": ood_sayisi,
        "toplam_goruntu": len(kayitlar),
    }


def trashnet_veri_hazirla(veri_koku: Path, yerel_zip: Path | None = None) -> tuple[dict, list[dict]]:
    """TrashNet (MIT) arşivini indirir (veya yerel zip'ten açar), EXIF temizleyip 4 sınıfa eşler."""
    veri_koku = veri_koku.resolve()
    veri_koku.mkdir(parents=True, exist_ok=True)
    if yerel_zip is not None:
        _yerel_zip_yerlestir(yerel_zip, veri_koku)

    mevcut_hashler: list[int] = []
    kayitlar = avh.trashnet_hazirla(veri_koku, mevcut_hashler)
    ozet = ozet_olustur(kayitlar)

    manifest_yolu = sfh.guvenli_yol_coz("trashnet_manifest.json", kok=veri_koku)
    with manifest_yolu.open("w", encoding="utf-8") as f:
        json.dump(kayitlar, f, ensure_ascii=False, indent=2)

    ozet_yolu = sfh.guvenli_yol_coz("trashnet_ozet.json", kok=veri_koku)
    with ozet_yolu.open("w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)

    atif_yolu = sfh.guvenli_yol_coz("LISANS_VE_ATIFLAR.md", kok=veri_koku)
    with atif_yolu.open("w", encoding="utf-8") as f:
        f.write(avh.atif_belgesi_metni(kayitlar))

    return ozet, kayitlar


def argumanlari_al() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="TrashNet (MIT) indirme ve 4 sınıfa (pet, cam, metal, kagit-karton) eşleme aracı (G-11)."
    )
    ap.add_argument(
        "--cikti",
        type=Path,
        default=Path("trashnet_veri"),
        help="Çıktı klasörü (çalışma dizini içinde; varsayılan: trashnet_veri)",
    )
    ap.add_argument(
        "--yerel-zip",
        type=Path,
        default=None,
        help="İsteğe bağlı önceden indirilmiş TrashNet dataset-resized.zip yolu (çalışma dizini içinde)",
    )
    return ap.parse_args()


def main() -> int:
    a = argumanlari_al()
    kok = Path.cwd()
    try:
        veri_koku = sfh.guvenli_yol_coz(a.cikti, kok=kok)
        yerel_zip = sfh.guvenli_yol_coz(a.yerel_zip, kok=kok) if a.yerel_zip is not None else None
        ozet, _ = trashnet_veri_hazirla(veri_koku, yerel_zip=yerel_zip)
    except (ValueError, FileNotFoundError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
