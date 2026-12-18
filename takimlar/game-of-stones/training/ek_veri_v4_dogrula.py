#!/usr/bin/env python3
"""Ek veri paketi v4 (G-34) lisans, EXIF, adlandırma ve sızıntı doğrulama aracı.

Repoya eklenmeden ortak Drive üzerinden aktarılan ek görüntü paketlerinin (K-20)
eğitime (`training/egit.py`) girmeden önce tüm proje kapılarına uyduğunu doğrular:
  - Yalnızca izinli açık lisanslar (`MIT`, `CC0`, `Public Domain`, `CC BY 1.0..4.0`,
    `TACO CC BY 4.0 / CC`); `ODbL`, `NC`, `SA`, `ND`, `GPL`, `GFDL` reddedilir.
  - Yalnızca izinli HTTPS kaynak alan adları veya yerel `ham_cam` saha çekimi.
  - Klasör ayrımı: `saha_ek_v4/{cam,pet}`, `saha_ek_v4_ood/ood`, ayrı `kirik_cam_ayri/kirik_cam`.
  - 0 EXIF/GPS/XMP/IPTC üstverisi (`K-45`), 100% `K-17` dosya adı sözleşmesi.
  - Kilitli `val`/`test` nesne kimlikleriyle 0 çakışma ve `dHash <= eşik` 0 yakın-kopya (`K-18`).

Komut satırı yolları çalışma dizini içinde olmalıdır (path-traversal engeli).
Çıkış kodu: 0 tüm kapılar temiz, 1 doğrulama hatası, 2 hatalı kullanım.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

_TRAINING_DIZINI = Path(__file__).resolve().parent
if str(_TRAINING_DIZINI) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIZINI))

import bolme  # noqa: E402
import saha_foto_hazirla as sfh  # noqa: E402

MANIFEST_ADI = "secilen_manifest_v4.json"
DURUM_GECTI = "gecti"
DURUM_HATALI = "hatali"

GRUP_CAM = "cam"
GRUP_PET = "pet"
GRUP_OOD = "ood"
GRUP_KIRIK_CAM = "kirik_cam"

GRUP_KLASORLERI = {
    GRUP_CAM: "saha_ek_v4/cam",
    GRUP_PET: "saha_ek_v4/pet",
    GRUP_OOD: "saha_ek_v4_ood/ood",
    GRUP_KIRIK_CAM: "kirik_cam_ayri/kirik_cam",
}

ALAN_HEDEF_GRUP = "hedef_grup"
ALAN_HEDEF_YOL = "hedef_yol"
ALAN_KAYNAK = "kaynak"
ALAN_LISANS = "lisans"
ALAN_URL = "url"

DOSYA_ADI_RE = re.compile(r"^[a-z0-9]+-[a-z0-9]+_[0-9]+\.jpg$")
YASAK_LISANS_RE = re.compile(
    r"(ODBL|OPENLITTERMAP|BY[-_ ]SA|SHARE[- ]?ALIKE|BY[-_ ]NC|NON[- ]?COMMERCIAL|"
    r"BY[-_ ]ND|NO[- ]?DERIV|\bGPL\b|\bGFDL\b|ALL RIGHTS|FAIR USE|COPYRIGHTED)",
    re.I,
)
IZINLI_LISANS_RE = re.compile(
    r"^(MIT(?:\s*\([^)]*\))?|"
    r"CC0(?:\s+1\.0)?|"
    r"CC-ZERO|"
    r"PUBLIC DOMAIN|"
    r"PD(?:-[A-Z0-9.-]+)?|"
    r"CC[- ]BY[- ](?:1\.0|2\.0|2\.5|3\.0|4\.0)(?:\s*\([^)]*\))?|"
    r"TACO\s*\(CC BY 4\.0[^)]*\)|"
    r"CC\s*\(TACO\))$",
    re.I,
)
IZINLI_SUNUCULAR = (
    "commons.wikimedia.org",
    "upload.wikimedia.org",
    "data.mendeley.com",
    "doi.org",
    "img.tacodataset.org",
)
YEREL_SAHA_ONEK = "yerel:ham_cam/"


@dataclass
class _DogrulamaSayaclari:
    exif_hatasi: int = 0
    ad_hatasi: int = 0
    klasor_hatasi: int = 0
    lisans_hatasi: int = 0
    url_hatasi: int = 0
    kimlik_cakismasi: int = 0
    bozuk_gorsel: int = 0
    dis_yakin_kopya: int = 0
    ic_yakin_kopya: int = 0
    manifest_disk_uyumsuzlugu: int = 0

    def toplam_hata(self) -> int:
        return (
            self.exif_hatasi
            + self.ad_hatasi
            + self.klasor_hatasi
            + self.lisans_hatasi
            + self.url_hatasi
            + self.kimlik_cakismasi
            + self.bozuk_gorsel
            + self.dis_yakin_kopya
            + self.ic_yakin_kopya
            + self.manifest_disk_uyumsuzlugu
        )

    def sozluk(self) -> dict[str, int]:
        return {
            "exif_hatasi": self.exif_hatasi,
            "ad_kurali_hatasi": self.ad_hatasi,
            "klasor_ayrimi_hatasi": self.klasor_hatasi,
            "yasak_lisans_hatasi": self.lisans_hatasi,
            "izin_disi_url_hatasi": self.url_hatasi,
            "kimlik_cakismasi": self.kimlik_cakismasi,
            "bozuk_gorsel": self.bozuk_gorsel,
            "dis_dhash_yakin_kopya": self.dis_yakin_kopya,
            "ic_dhash_yakin_kopya": self.ic_yakin_kopya,
            "manifest_disk_uyumsuzlugu": self.manifest_disk_uyumsuzlugu,
        }


def lisans_izinli_mi(lisans: str) -> bool:
    """Yalnızca açık, türetmeye izinli lisansları kabul eder (0 ODbL/NC/SA/ND)."""
    temiz = (lisans or "").strip()
    if not temiz or YASAK_LISANS_RE.search(temiz):
        return False
    return bool(IZINLI_LISANS_RE.match(temiz))


def url_izinli_mi(url: str) -> bool:
    """Yalnızca izinli HTTPS kaynaklarına veya yerel ham_cam kaydına izin verir."""
    temiz = (url or "").strip()
    if not temiz:
        return False
    if temiz.startswith(YEREL_SAHA_ONEK):
        return ".." not in temiz and "\\" not in temiz
    parca = urllib.parse.urlparse(temiz)
    if parca.scheme != "https":
        return False
    sunucu = (parca.hostname or "").lower()
    return any(sunucu == s or sunucu.endswith("." + s) for s in IZINLI_SUNUCULAR)


def dosya_adi_gecerli_mi(dosya_adi: str) -> bool:
    """K-17 dosya adı sözleşmesini (<sinif>-<nesneid>_<n>.jpg) denetler."""
    return bool(DOSYA_ADI_RE.match(dosya_adi))


def _yasak_kimlikleri_yukle(bolme_raporu: Path | None) -> set[str]:
    if bolme_raporu is None:
        return set()
    veri = json.loads(bolme_raporu.read_text(encoding="utf-8"))
    val_idler = set(veri.get("val_nesne_kimlikleri", []))
    test_idler = set(veri.get("kilitli_test_nesne_kimlikleri", []))
    return val_idler | test_idler


def _mevcut_indeks_yukle(mevcut_dizinler: list[Path]) -> tuple[list[int], set[str]]:
    hashler: list[int] = []
    ood_seti_idler: set[str] = set()
    for dizin in mevcut_dizinler:
        if not dizin.is_dir():
            raise FileNotFoundError(f"Mevcut veri dizini bulunamadı: {dizin}")
        ood_seti_mi = dizin.name == "ood_seti"
        for yol in sorted(dizin.rglob("*")):
            if yol.is_file() and yol.suffix.lower() in bolme.UZANTILAR:
                hashler.append(bolme.dhash(yol))
                if ood_seti_mi:
                    ood_seti_idler.add(bolme.nesne_kimligi(yol))
    return hashler, ood_seti_idler


def _disk_gorsellerini_listele(paket_dizini: Path) -> set[str]:
    sonuc: set[str] = set()
    for yol in sorted(paket_dizini.rglob("*")):
        if yol.is_file() and yol.suffix.lower() in bolme.UZANTILAR:
            sonuc.add(yol.relative_to(paket_dizini).as_posix())
    return sonuc


def _klasor_uygun_mu(grup: str, goreli_yol: str) -> bool:
    beklenen = GRUP_KLASORLERI.get(grup)
    if not beklenen:
        return False
    parcalar = Path(goreli_yol).parts
    return len(parcalar) == 3 and f"{parcalar[0]}/{parcalar[1]}" == beklenen


def _gorsel_gecerli_mi(yol: Path) -> bool:
    try:
        with Image.open(yol) as im:
            im.verify()
        return True
    except Exception:
        return False


def _kaydi_denetle(
    kayit: dict,
    paket_dizini: Path,
    yasak_idler: set[str],
    mevcut_hashler: list[int],
    paket_hashler: list[int],
    esik: int,
    sayac: _DogrulamaSayaclari,
) -> None:
    grup = str(kayit.get(ALAN_HEDEF_GRUP, ""))
    goreli = str(kayit.get(ALAN_HEDEF_YOL, ""))
    if not _klasor_uygun_mu(grup, goreli):
        sayac.klasor_hatasi += 1
    if not lisans_izinli_mi(str(kayit.get(ALAN_LISANS, ""))):
        sayac.lisans_hatasi += 1
    if not url_izinli_mi(str(kayit.get(ALAN_URL, ""))):
        sayac.url_hatasi += 1

    try:
        tam_yol = bolme.guvenli_yol_coz(goreli, kok=paket_dizini)
    except ValueError:
        sayac.klasor_hatasi += 1
        return
    if not tam_yol.is_file():
        sayac.manifest_disk_uyumsuzlugu += 1
        return

    if not dosya_adi_gecerli_mi(tam_yol.name):
        sayac.ad_hatasi += 1
    if bolme.nesne_kimligi(tam_yol) in yasak_idler:
        sayac.kimlik_cakismasi += 1
    if sfh.jpeg_ustveri_var_mi(tam_yol):
        sayac.exif_hatasi += 1
    if not _gorsel_gecerli_mi(tam_yol):
        sayac.bozuk_gorsel += 1
        return

    h = bolme.dhash(tam_yol)
    if any(bolme.hamming(h, mh) <= esik for mh in mevcut_hashler):
        sayac.dis_yakin_kopya += 1
    if any(bolme.hamming(h, ph) <= esik for ph in paket_hashler):
        sayac.ic_yakin_kopya += 1
    paket_hashler.append(h)


def paketi_dogrula(
    paket_dizini: Path,
    bolme_raporu: Path | None = None,
    mevcut_dizinler: list[Path] | None = None,
    esik: int = 6,
) -> dict:
    """Ek veri paketi v4 klasörünü tüm lisans, EXIF, ad ve sızıntı kapılarından geçirir."""
    manifest_yolu = paket_dizini / MANIFEST_ADI
    if not manifest_yolu.is_file():
        raise FileNotFoundError(f"Manifest bulunamadı: {manifest_yolu}")

    kayitlar = json.loads(manifest_yolu.read_text(encoding="utf-8"))
    if not isinstance(kayitlar, list) or not kayitlar:
        raise ValueError("Manifest en az bir görsel kaydı içermelidir")

    yasak_idler = _yasak_kimlikleri_yukle(bolme_raporu)
    mevcut_hashler, ood_seti_idler = _mevcut_indeks_yukle(mevcut_dizinler or [])
    yasak_idler |= ood_seti_idler

    sayac = _DogrulamaSayaclari()
    disk_gorselleri = _disk_gorsellerini_listele(paket_dizini)
    manifest_gorselleri = {str(k.get(ALAN_HEDEF_YOL, "")) for k in kayitlar}
    fazla_disk = disk_gorselleri - manifest_gorselleri
    sayac.manifest_disk_uyumsuzlugu += len(fazla_disk)

    paket_hashler: list[int] = []
    for kayit in kayitlar:
        _kaydi_denetle(
            kayit, paket_dizini, yasak_idler, mevcut_hashler, paket_hashler, esik, sayac,
        )

    grup_dagilimi = dict(sorted(Counter(str(k.get(ALAN_HEDEF_GRUP, "")) for k in kayitlar).items()))
    kaynak_dagilimi = dict(sorted(Counter(str(k.get(ALAN_KAYNAK, "")) for k in kayitlar).items()))
    lisans_dagilimi = dict(sorted(Counter(str(k.get(ALAN_LISANS, "")) for k in kayitlar).items()))
    benzersiz_nesne = {
        grup: len({
            bolme.nesne_kimligi(Path(str(k.get(ALAN_HEDEF_YOL, ""))))
            for k in kayitlar
            if k.get(ALAN_HEDEF_GRUP) == grup
        })
        for grup in sorted(grup_dagilimi)
    }

    return {
        "durum": DURUM_GECTI if sayac.toplam_hata() == 0 else DURUM_HATALI,
        "toplam_gorsel": len(kayitlar),
        "karsilastirilan_mevcut_gorsel": len(mevcut_hashler),
        "hamming_esigi": esik,
        "grup_dagilimi": grup_dagilimi,
        "benzersiz_nesne_dagilimi": benzersiz_nesne,
        "kaynak_dagilimi": kaynak_dagilimi,
        "lisans_dagilimi": lisans_dagilimi,
        "dogrulama": sayac.sozluk(),
    }


def _argumanlari_coz(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ek veri paketi v4 lisans, EXIF, adlandırma ve dHash sızıntı doğrulayıcısı.",
    )
    p.add_argument("paket_dizini", help="Açılmış game-of-stones-ek-veri-v4 klasörü (çalışma dizini içinde)")
    p.add_argument("--bolme-raporu", help="Kilitli val/test kimliklerini içeren docs/bolme_raporu.json yolu")
    p.add_argument(
        "--mevcut-dizin",
        action="append",
        default=[],
        help="dHash sızıntı kontrolü yapılacak mevcut görüntü klasörü (birden fazla verilebilir)",
    )
    p.add_argument("--hamming", type=int, default=6, help="dHash yakın-kopya eşiği (varsayılan: 6)")
    p.add_argument("--rapor", help="Doğrulama JSON raporunun yazılacağı dosya yolu")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _argumanlari_coz(argv)
        if args.hamming < 0:
            raise ValueError("--hamming negatif olamaz")
        paket_yolu = bolme.guvenli_yol_coz(args.paket_dizini)
        bolme_yolu = bolme.guvenli_yol_coz(args.bolme_raporu) if args.bolme_raporu else None
        mevcut_yollar = [bolme.guvenli_yol_coz(d) for d in args.mevcut_dizin]
        rapor_yolu = bolme.guvenli_yol_coz(args.rapor) if args.rapor else None

        rapor = paketi_dogrula(
            paket_yolu,
            bolme_raporu=bolme_yolu,
            mevcut_dizinler=mevcut_yollar,
            esik=args.hamming,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2

    metin = json.dumps(rapor, ensure_ascii=False, indent=2) + "\n"
    if rapor_yolu is not None:
        rapor_yolu.parent.mkdir(parents=True, exist_ok=True)
        rapor_yolu.write_text(metin, encoding="utf-8", newline="\n")
    print(metin, end="")
    return 0 if rapor["durum"] == DURUM_GECTI else 1


if __name__ == "__main__":
    raise SystemExit(main())
