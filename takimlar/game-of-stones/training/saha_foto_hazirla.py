#!/usr/bin/env python3
"""Saha fotoğraf hazırlama, EXIF temizleme ve doğrulama aracı (SAHA).

G-09 (docs/duzenek.jpg), G-12 (>=200 foto), G-18 (>=400 eğitim/doğrulama + ~120 test) ve
G-19 (>=40 zor/OOD) görevleri için fotoğrafları:
  1. EXIF yön bilgisini (Orientation) piksele işler, ardından tüm EXIF/GPS/XMP/IPTC
     üst verilerini kalıcı olarak temizler (K-45).
  2. training/bolme.py ve olcum/kontrol.py kurallarına uygun '<sinif>-<nesneid>_<n>.jpg'
     biçiminde adlandırır (küçük ASCII, tek '_', K-17).
  3. Sınıf dengesi, EXIF temizliği, çözünürlük, kimlik çakışması ve training/bolme.py
     kuru koşusu (dHash yakın-kopya == 0, K-18) ile doğrular.

Yalnızca Python standart kütüphanesi + numpy + Pillow kullanır (ek paket gerektirmez).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

_TRAINING_DIZINI = Path(__file__).resolve().parent
if str(_TRAINING_DIZINI) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIZINI))
import bolme  # noqa: E402

_RESAMPLING = getattr(Image, "Resampling", Image)
_LANCZOS = _RESAMPLING.LANCZOS
_BILINEAR = _RESAMPLING.BILINEAR

SINIF_PET = "pet"
SINIF_CAM = "cam"
SINIF_METAL = "metal"
SINIF_KAGIT_KARTON = "kagit-karton"
SINIF_OOD = "ood"
SINIF_ZOR = "zor"

GECERLI_SINIFLAR = (SINIF_PET, SINIF_CAM, SINIF_METAL, SINIF_KAGIT_KARTON)
EK_GRUP_SINIFLARI = (SINIF_OOD, SINIF_ZOR)
TUM_KABUL_KLASORLERI = GECERLI_SINIFLAR + EK_GRUP_SINIFLARI

SINIF_ESANLAMLILARI = {
    SINIF_PET: SINIF_PET,
    "plastik": SINIF_PET,
    "plastic": SINIF_PET,
    SINIF_CAM: SINIF_CAM,
    "glass": SINIF_CAM,
    SINIF_METAL: SINIF_METAL,
    "teneke": SINIF_METAL,
    "aluminyum": SINIF_METAL,
    "alüminyum": SINIF_METAL,
    SINIF_KAGIT_KARTON: SINIF_KAGIT_KARTON,
    "kagit_karton": SINIF_KAGIT_KARTON,
    "kagitkarton": SINIF_KAGIT_KARTON,
    "kagit": SINIF_KAGIT_KARTON,
    "kağıt": SINIF_KAGIT_KARTON,
    "kağıt-karton": SINIF_KAGIT_KARTON,
    "kağıt_karton": SINIF_KAGIT_KARTON,
    "karton": SINIF_KAGIT_KARTON,
    "paper": SINIF_KAGIT_KARTON,
    "cardboard": SINIF_KAGIT_KARTON,
    SINIF_OOD: SINIF_OOD,
    "sinif-disi": SINIF_OOD,
    "sinif_disi": SINIF_OOD,
    "sınıf-dışı": SINIF_OOD,
    "bilinmeyen": SINIF_OOD,
    SINIF_ZOR: SINIF_ZOR,
    "hard": SINIF_ZOR,
}

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DESTEKLENMEYEN_UYARI = {".heic", ".heif", ".raw", ".dng", ".cr2", ".nef"}
USTVERI_ANAHTARLARI = ("exif", "xmp", "icc_profile", "photoshop", "comment")

# olcum/kontrol.py ile birebir aynı dosya kökü kuralı
TEST_DOSYA_ADI = re.compile(r"^[a-z0-9_-]+$")
# training/bolme.py uyumu: ilk '_' öncesi nesne kimliği (<sinif>-<nesneid>), sonrası açı no (<n>)
DOSYA_BICIMI = re.compile(
    r"^(pet|cam|metal|kagit-karton|ood|zor)-([a-z0-9]+(?:-[a-z0-9]+)*)_([a-z0-9]+)$"
)

TR_CEVIRI = str.maketrans({
    "ç": "c", "Ç": "c",
    "ğ": "g", "Ğ": "g",
    "ı": "i", "I": "i", "İ": "i",
    "ö": "o", "Ö": "o",
    "ş": "s", "Ş": "s",
    "ü": "u", "Ü": "u",
})

RAPOR_DOSYASI = "hazirlama_raporu.json"
DESTEKLENMEYEN_MESAJ = "Desteklenmeyen biçim atlandı (önce JPG'ye çevirin): "
_TARAMA_ANAHTARLARI = ("ad", "bicim", "exif", "bozuk", "cozunurluk", "parlaklik")


@dataclass(frozen=True)
class HazirlamaAyari:
    max_kenar: int = 1024
    kalite: int = 90
    kuru: bool = False


@dataclass
class DenetimSonucu:
    hatalar: list[str] = field(default_factory=list)
    uyarilar: list[str] = field(default_factory=list)
    ozet: dict = field(default_factory=dict)

    @property
    def basarili(self) -> bool:
        return not self.hatalar


def guvenli_yol_coz(yol: Path | str, kok: Path | None = None) -> Path:
    """Kullanıcı/CLI yolunu çalışma kökü içinde kanonikleştirir (path traversal engeli)."""
    taban = os.path.realpath(str(kok if kok is not None else Path.cwd()))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def ascii_slug(metin: str) -> str:
    temiz = metin.translate(TR_CEVIRI).lower()
    temiz = re.sub(r"[^a-z0-9-]+", "-", temiz)
    temiz = re.sub(r"-{2,}", "-", temiz).strip("-")
    return temiz or "nesne"


def sinif_normalize(ad: str) -> str | None:
    anahtar = ad.strip().lower()
    if anahtar in SINIF_ESANLAMLILARI:
        return SINIF_ESANLAMLILARI[anahtar]
    return SINIF_ESANLAMLILARI.get(ascii_slug(ad))


def _pillow_ustverisi(yol: Path) -> list[str]:
    bulgular: list[str] = []
    with Image.open(yol) as img:
        exif = img.getexif()
        if exif and len(exif) > 0:
            bulgular.append(f"EXIF ({len(exif)} alan)")
        for anahtar in USTVERI_ANAHTARLARI:
            if img.info.get(anahtar):
                bulgular.append(f"info.{anahtar}")
    return bulgular


def _app_segment_etiketi(marker: int, payload: bytes) -> str | None:
    if marker == 0xE1:
        if payload.startswith(b"Exif\x00\x00"):
            return "JPEG APP1/Exif"
        if b"http://ns.adobe.com/xap" in payload[:64]:
            return "JPEG APP1/XMP"
        return "JPEG APP1"
    if marker == 0xED:
        return "JPEG APP13/IPTC"
    if marker == 0xFE:
        return "JPEG COM"
    return None


def _sonraki_jpeg_segmenti(ham: bytes, pos: int) -> tuple[int | None, bytes, int]:
    """JPEG akışında bir sonraki (marker, payload, yeni_pos) üçlüsünü döndürür."""
    n = len(ham)
    if pos + 2 > n or ham[pos] != 0xFF:
        return None, b"", n
    while pos < n and ham[pos] == 0xFF:
        pos += 1
    if pos >= n:
        return None, b"", n
    marker = ham[pos]
    pos += 1
    if marker in (0xD9, 0xDA):  # EOI veya SOS
        return None, b"", n
    if marker == 0x01 or 0xD0 <= marker <= 0xD7:
        return marker, b"", pos
    if pos + 2 > n:
        return None, b"", n
    seg_len = int.from_bytes(ham[pos : pos + 2], "big")
    return marker, ham[pos + 2 : pos + seg_len], pos + seg_len


def _jpeg_segment_ustverisi(ham: bytes) -> list[str]:
    if not ham.startswith(b"\xff\xd8"):
        return []
    bulgular: list[str] = []
    pos = 2
    while pos < len(ham):
        marker, payload, pos = _sonraki_jpeg_segmenti(ham, pos)
        if marker is None:
            break
        etiket = _app_segment_etiketi(marker, payload)
        if etiket:
            bulgular.append(etiket)
    return bulgular


def jpeg_ustveri_var_mi(yol: Path) -> list[str]:
    """Pillow + ham JPEG segment taraması ile kalan EXIF/XMP/IPTC/COM üst verisini saptar."""
    bulgular = _pillow_ustverisi(yol)
    with yol.open("rb") as f:
        bulgular.extend(_jpeg_segment_ustverisi(f.read()))
    return sorted(set(bulgular))


def temiz_jpeg_kaydet(
    kaynak: Path,
    hedef: Path,
    max_kenar: int = 1024,
    kalite: int = 90,
) -> dict:
    """EXIF yönünü piksele uygulayıp tüm üst verileri silerek temiz RGB JPEG yazar."""
    with Image.open(kaynak) as ham:
        orijinal_boyut = ham.size
        duzeltilmis = ImageOps.exif_transpose(ham)
        rgb = duzeltilmis.convert("RGB")
        if max_kenar > 0 and max(rgb.size) > max_kenar:
            rgb.thumbnail((max_kenar, max_kenar), _LANCZOS)
        # Saf piksel kopyası: exif / icc_profile / xmp / comment tamamen dışarıda kalır
        temiz = Image.frombytes("RGB", rgb.size, rgb.tobytes())
        hedef.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        temiz.save(buf, format="JPEG", quality=kalite, optimize=True, subsampling=0)
        with hedef.open("wb") as f:
            f.write(buf.getvalue())
        yeni_boyut = temiz.size

    kalan = jpeg_ustveri_var_mi(hedef)
    if kalan:
        raise RuntimeError(f"EXIF temizliği doğrulanamadı ({hedef}): {', '.join(kalan)}")

    return {
        "kaynak": str(kaynak),
        "hedef": str(hedef),
        "orijinal_boyut": list(orijinal_boyut),
        "yeni_boyut": list(yeni_boyut),
        "bayt": hedef.stat().st_size,
    }


def _goruntu_dosyalari(klasor: Path) -> tuple[list[Path], list[Path]]:
    uygun, desteklenmeyen = [], []
    for yol in sorted(klasor.iterdir()):
        if not yol.is_file():
            continue
        ek = yol.suffix.lower()
        if ek in UZANTILAR:
            uygun.append(yol)
        elif ek in DESTEKLENMEYEN_UYARI:
            desteklenmeyen.append(yol)
    return uygun, desteklenmeyen


def _grup_fotolarini_yaz(
    sinif: str,
    nesne_kodu: str,
    fotolar: list[Path],
    cikti: Path,
    ayar: HazirlamaAyari,
) -> list[dict]:
    kayitlar: list[dict] = []
    for aci_idx, foto in enumerate(fotolar, 1):
        hedef = guvenli_yol_coz(Path(sinif) / f"{sinif}-{nesne_kodu}_{aci_idx}.jpg", kok=cikti)
        kayit = {
            "sinif": sinif,
            "nesne_kimligi": f"{sinif}-{nesne_kodu}",
            "kaynak": str(foto),
            "hedef": str(hedef),
        }
        if not ayar.kuru:
            kayit.update(temiz_jpeg_kaydet(foto, hedef, max_kenar=ayar.max_kenar, kalite=ayar.kalite))
        kayitlar.append(kayit)
    return kayitlar


def _duz_dosyalari_grupla(
    sinif: str,
    sinif_dir: Path,
    duz_dosyalar: list[Path],
    sonraki_id: int,
    nesne_basi_foto: int,
) -> list[tuple[str, list[Path]]]:
    mevcut_gruplar: dict[str, list[Path]] = defaultdict(list)
    eslesmeyen: list[Path] = []
    for foto in duz_dosyalar:
        m = DOSYA_BICIMI.match(foto.stem.lower())
        if m and m.group(1) == sinif:
            mevcut_gruplar[m.group(2)].append(foto)
        else:
            eslesmeyen.append(foto)

    gruplar = [(kod, sorted(yollar)) for kod, yollar in sorted(mevcut_gruplar.items())]
    if not eslesmeyen:
        return gruplar

    if nesne_basi_foto <= 0:
        raise ValueError(
            f"'{sinif_dir}' içinde alt klasörde olmayan ve '<sinif>-<id>_<n>' "
            f"biçimine uymayan {len(eslesmeyen)} dosya var (ör. {eslesmeyen[0].name}). "
            f"Her fiziksel nesneyi ayrı alt klasöre koyun ya da "
            f"'--nesne-basi-foto <adet>' parametresini verin."
        )
    for idx in range(0, len(eslesmeyen), nesne_basi_foto):
        gruplar.append((f"{sonraki_id:03d}", eslesmeyen[idx : idx + nesne_basi_foto]))
        sonraki_id += 1
    return gruplar


def _sinif_klasorunu_isle(
    sinif: str,
    sinif_dir: Path,
    cikti: Path,
    baslangic_id: int,
    nesne_basi_foto: int,
    oneki_koru: bool,
    ayar: HazirlamaAyari,
) -> tuple[list[dict], list[str], dict[str, int]]:
    islemler: list[dict] = []
    uyarilar: list[str] = []
    sonraki_id = baslangic_id
    nesne_sayisi = 0

    nesne_klasorleri = sorted(
        d for d in sinif_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    for ndir in nesne_klasorleri:
        fotolar, desteklenmeyen = _goruntu_dosyalari(ndir)
        uyarilar.extend(f"{DESTEKLENMEYEN_MESAJ}{d}" for d in desteklenmeyen)
        if not fotolar:
            uyarilar.append(f"Boş nesne klasörü atlandı: {ndir}")
            continue
        nesne_kodu = ascii_slug(ndir.name) if oneki_koru else f"{sonraki_id:03d}"
        sonraki_id += 1
        nesne_sayisi += 1
        islemler.extend(_grup_fotolarini_yaz(sinif, nesne_kodu, fotolar, cikti, ayar))

    duz_dosyalar, duz_desteklenmeyen = _goruntu_dosyalari(sinif_dir)
    uyarilar.extend(f"{DESTEKLENMEYEN_MESAJ}{d}" for d in duz_desteklenmeyen)
    if duz_dosyalar:
        gruplar = _duz_dosyalari_grupla(sinif, sinif_dir, duz_dosyalar, sonraki_id, nesne_basi_foto)
        for nesne_kodu, fotolar in gruplar:
            nesne_sayisi += 1
            islemler.extend(_grup_fotolarini_yaz(sinif, nesne_kodu, fotolar, cikti, ayar))

    return islemler, uyarilar, {"nesne": nesne_sayisi, "foto": len(islemler)}


def toplu_hazirla(
    girdi: Path,
    cikti: Path,
    baslangic_id: int = 1,
    nesne_basi_foto: int = 0,
    max_kenar: int = 1024,
    kalite: int = 90,
    oneki_koru: bool = False,
    kuru: bool = False,
) -> dict:
    """Ham sınıf klasörlerini EXIF'siz ve '<sinif>-<nesneid>_<n>.jpg' biçiminde hazırlar."""
    if not girdi.is_dir():
        raise FileNotFoundError(f"Girdi klasörü bulunamadı: {girdi}")

    alt_klasorler = sorted(d for d in girdi.iterdir() if d.is_dir() and not d.name.startswith("."))
    if not alt_klasorler:
        raise ValueError(
            f"Girdi altında sınıf klasörü bulunamadı ({girdi}). "
            f"Beklenenler: {', '.join(GECERLI_SINIFLAR)} (ve opsiyonel ood/zor)."
        )

    ayar = HazirlamaAyari(max_kenar=max_kenar, kalite=kalite, kuru=kuru)
    islemler: list[dict] = []
    uyarilar: list[str] = []
    sinif_sayac: dict[str, dict[str, int]] = {}

    for sinif_dir in alt_klasorler:
        sinif = sinif_normalize(sinif_dir.name)
        if sinif is None:
            uyarilar.append(f"Bilinmeyen klasör atlandı: {sinif_dir.name}")
            continue
        parca, parca_uyari, sayac = _sinif_klasorunu_isle(
            sinif, sinif_dir, cikti, baslangic_id, nesne_basi_foto, oneki_koru, ayar
        )
        islemler.extend(parca)
        uyarilar.extend(parca_uyari)
        sinif_sayac[sinif] = sayac

    rapor = {
        "kuru_calistirma": kuru,
        "girdi": str(girdi),
        "cikti": str(cikti),
        "toplam_foto": len(islemler),
        "siniflar": sinif_sayac,
        "uyarilar": uyarilar,
        "dosyalar": islemler,
    }
    if not kuru:
        cikti.mkdir(parents=True, exist_ok=True)
        with (cikti / RAPOR_DOSYASI).open("w", encoding="utf-8") as f:
            json.dump(rapor, f, ensure_ascii=False, indent=2)
    return rapor


def _dosya_bilgisini_coz(yol: Path, dizin: Path) -> tuple[str, str, str | None]:
    m = DOSYA_BICIMI.match(yol.stem)
    if not m:
        sinif_adi = yol.parent.name if yol.parent != dizin else "bilinmeyen"
        return sinif_adi, yol.stem.split("_")[0], None
    sinif_adi = m.group(1)
    nesne_id = f"{m.group(1)}-{m.group(2)}"
    ebeveyn = yol.parent.name
    uyumsuzluk = None
    if ebeveyn in TUM_KABUL_KLASORLERI and ebeveyn != sinif_adi:
        goreli = yol.relative_to(dizin).as_posix()
        uyumsuzluk = (
            f"Klasör-dosya sınıf uyumsuzluğu: '{goreli}' klasörü '{ebeveyn}', "
            f"dosya öneki '{sinif_adi}'."
        )
    return sinif_adi, nesne_id, uyumsuzluk


def _gorsel_kalite_tara(yol: Path, goreli: str, min_cozunurluk: int) -> dict[str, str | None]:
    bulgu: dict[str, str | None] = {"exif": None, "cozunurluk": None, "parlaklik": None, "bozuk": None}
    try:
        kalan = jpeg_ustveri_var_mi(yol)
        if kalan:
            bulgu["exif"] = f"{goreli} ({', '.join(kalan)})"
        with Image.open(yol) as img:
            w, h = img.size
            if min(w, h) < min_cozunurluk:
                bulgu["cozunurluk"] = f"{goreli} ({w}x{h})"
            gri = np.asarray(img.convert("L").resize((64, 64), _BILINEAR), dtype=np.float32)
            ort = float(gri.mean())
            if ort < 15.0 or ort > 248.0:
                bulgu["parlaklik"] = f"{goreli} (parlaklik={ort:.1f})"
    except Exception as hata:
        bulgu["bozuk"] = f"{goreli}: {hata}"
    return bulgu


def _g12_denetle(
    sinif_fotolari: dict[str, list[Path]],
    sinif_nesneleri: dict[str, dict[str, list[Path]]],
    sonuc: DenetimSonucu,
) -> None:
    ana_toplam = sum(len(sinif_fotolari[s]) for s in GECERLI_SINIFLAR)
    if ana_toplam < 200:
        sonuc.hatalar.append(f"G-12 hedefi >=200 eğitim fotoğrafı; mevcut: {ana_toplam}.")
    for s in GECERLI_SINIFLAR:
        if not sinif_fotolari[s]:
            sonuc.hatalar.append(f"Eksik ana sınıf: '{s}' (0 fotoğraf).")
        elif len(sinif_nesneleri[s]) < 15:
            sonuc.hatalar.append(
                f"G-12 hedefi '{s}' için >=15 farklı nesne; mevcut: {len(sinif_nesneleri[s])}."
            )
    az_acili = [
        f"{nesne} ({len(yollar)} foto)"
        for s in GECERLI_SINIFLAR
        for nesne, yollar in sinif_nesneleri[s].items()
        if len(yollar) < 3
    ]
    if az_acili:
        sonuc.uyarilar.append(f"{len(az_acili)} nesnede 3'ten az açı var (ör. {az_acili[0]}).")


def _g18_denetle(
    sinif_fotolari: dict[str, list[Path]],
    sinif_nesneleri: dict[str, dict[str, list[Path]]],
    sonuc: DenetimSonucu,
) -> None:
    ana_toplam = sum(len(sinif_fotolari[s]) for s in GECERLI_SINIFLAR)
    if ana_toplam < 520:
        sonuc.hatalar.append(
            f"G-18 hedefi >=520 fotoğraf (>=400 eğitim/doğrulama + ~120 test); mevcut: {ana_toplam}."
        )
    for s in GECERLI_SINIFLAR:
        if not sinif_fotolari[s]:
            sonuc.hatalar.append(f"Eksik ana sınıf: '{s}' (0 fotoğraf).")
        elif len(sinif_nesneleri[s]) < 30:
            sonuc.uyarilar.append(
                f"G-18 için '{s}' sınıfında >=30 farklı fiziksel nesne önerilir; "
                f"mevcut: {len(sinif_nesneleri[s])}."
            )


def _g19_denetle(sinif_fotolari: dict[str, list[Path]], sonuc: DenetimSonucu) -> None:
    ood_zor = len(sinif_fotolari[SINIF_OOD]) + len(sinif_fotolari[SINIF_ZOR])
    if ood_zor < 40:
        sonuc.hatalar.append(f"G-19 hedefi >=40 zor/OOD fotoğrafı ('ood/' + 'zor/'); mevcut: {ood_zor}.")
    if len(sinif_fotolari[SINIF_OOD]) < 20:
        sonuc.uyarilar.append(
            "Gerçek OOD test grubu için >=20 sınıf dışı fotoğraf önerilir; "
            f"mevcut: {len(sinif_fotolari[SINIF_OOD])}."
        )


def _gorev_hedeflerini_denetle(
    tur: str,
    sinif_fotolari: dict[str, list[Path]],
    sinif_nesneleri: dict[str, dict[str, list[Path]]],
    sonuc: DenetimSonucu,
) -> None:
    if tur == "g12":
        _g12_denetle(sinif_fotolari, sinif_nesneleri, sonuc)
    elif tur == "g18":
        _g18_denetle(sinif_fotolari, sinif_nesneleri, sonuc)
    elif tur == "g19":
        _g19_denetle(sinif_fotolari, sonuc)


def _bolme_kuru_kosu(
    sinif_fotolari: dict[str, list[Path]],
    hamming_esigi: int,
    sonuc: DenetimSonucu,
) -> dict | None:
    """training/bolme.py fonksiyonlarıyla doğrudan süreç içi dHash yakın-kopya denetimi."""
    dosyalar = sorted(y for s in GECERLI_SINIFLAR for y in sinif_fotolari[s])
    if not dosyalar:
        return None
    gruplar: dict[str, list[Path]] = defaultdict(list)
    for yol in dosyalar:
        gruplar[bolme.nesne_kimligi(yol)].append(yol)
    atama = bolme.bol(list(gruplar), (0.7, 0.15, 0.15), 42)
    bolmeler: dict[str, list[Path]] = {"train": [], "val": [], "test": []}
    for nesne, yollar in gruplar.items():
        bolmeler[atama[nesne]].extend(yollar)

    cift = bolme.yakin_kopyalar(bolmeler, bolme.dhash, hamming_esigi)
    if cift:
        sonuc.hatalar.append(
            f"bolme.py bölmeler arasında {len(cift)} yakın-kopya çifti "
            f"(dHash Hamming <= {hamming_esigi}) buldu!"
        )
    return {
        "nesne_sayisi": len(gruplar),
        "goruntu_sayisi": {k: len(v) for k, v in bolmeler.items()},
        "nesne_sayisi_bolme": {k: sum(1 for o in atama.values() if o == k) for k in bolmeler},
        "hash": "dhash",
        "hamming_esigi": hamming_esigi,
        "tohum": 42,
        "yakin_kopya_cift_sayisi": len(cift),
    }


def _toplu_bulgu_ekle(
    hatalar: list[str],
    uyarilar: list[str],
    listeler: dict[str, list[str]],
    min_cozunurluk: int,
) -> None:
    if listeler["ad"]:
        hatalar.append(
            f"{len(listeler['ad'])} dosya kontrol.py ad kuralına (^[a-z0-9_-]+$) uymuyor "
            f"(ör. {listeler['ad'][0]})."
        )
    if listeler["bicim"]:
        hatalar.append(
            f"{len(listeler['bicim'])} dosya '<sinif>-<nesneid>_<n>.jpg' biçimine uymuyor "
            f"(ör. {listeler['bicim'][0]}). Dikkat: 'kagit_karton' yerine 'kagit-karton' kullanılmalı!"
        )
    if listeler["exif"]:
        hatalar.append(f"{len(listeler['exif'])} dosyada EXIF/üstveri kalıntısı var (ör. {listeler['exif'][0]}).")
    if listeler["bozuk"]:
        hatalar.append(f"{len(listeler['bozuk'])} bozuk/okunamayan görüntü var (ör. {listeler['bozuk'][0]}).")
    if listeler["cozunurluk"]:
        uyarilar.append(
            f"{len(listeler['cozunurluk'])} görüntü {min_cozunurluk}px altında (ör. {listeler['cozunurluk'][0]})."
        )
    if listeler["parlaklik"]:
        uyarilar.append(
            f"{len(listeler['parlaklik'])} görüntü aşırı karanlık/patlak görünüyor (ör. {listeler['parlaklik'][0]})."
        )


def _dosyalari_tara(
    dizin: Path,
    dosyalar: list[Path],
    min_cozunurluk: int,
    sonuc: DenetimSonucu,
) -> tuple[dict[str, list[Path]], dict[str, dict[str, list[Path]]], dict[str, set[str]]]:
    sinif_fotolari: dict[str, list[Path]] = defaultdict(list)
    sinif_nesneleri: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    kimlik_siniflari: dict[str, set[str]] = defaultdict(set)
    listeler: dict[str, list[str]] = {k: [] for k in _TARAMA_ANAHTARLARI}

    for yol in dosyalar:
        goreli = yol.relative_to(dizin).as_posix()
        if not TEST_DOSYA_ADI.match(yol.stem):
            listeler["ad"].append(goreli)
        if not DOSYA_BICIMI.match(yol.stem):
            listeler["bicim"].append(goreli)
        sinif_adi, nesne_id, uyumsuzluk = _dosya_bilgisini_coz(yol, dizin)
        if uyumsuzluk:
            sonuc.hatalar.append(uyumsuzluk)
        sinif_fotolari[sinif_adi].append(yol)
        sinif_nesneleri[sinif_adi][nesne_id].append(yol)
        kimlik_siniflari[nesne_id].add(sinif_adi)
        kalite = _gorsel_kalite_tara(yol, goreli, min_cozunurluk)
        for anahtar in ("exif", "bozuk", "cozunurluk", "parlaklik"):
            if kalite[anahtar]:
                listeler[anahtar].append(kalite[anahtar])

    _toplu_bulgu_ekle(sonuc.hatalar, sonuc.uyarilar, listeler, min_cozunurluk)
    return sinif_fotolari, sinif_nesneleri, kimlik_siniflari


def seti_denetle(
    dizin: Path,
    tur: str = "genel",
    bolme_testi: bool = True,
    hamming_esigi: int = 5,
    min_cozunurluk: int = 224,
) -> DenetimSonucu:
    """Hazırlanan fotoğraf klasörünü tüm Game of Stones kurallarına göre denetler."""
    sonuc = DenetimSonucu()
    if not dizin.is_dir():
        sonuc.hatalar.append(f"Klasör bulunamadı: {dizin}")
        return sonuc

    dosyalar = sorted(y for y in dizin.rglob("*") if y.is_file() and y.suffix.lower() in UZANTILAR)
    if not dosyalar:
        sonuc.hatalar.append(f"Hiç görüntü dosyası bulunamadı: {dizin}")
        return sonuc

    if (dizin / "goruntuler" / SINIF_OOD).is_dir() or (dizin.name == "goruntuler" and (dizin / SINIF_OOD).is_dir()):
        sonuc.hatalar.append(
            "OOD örnekleri 'goruntuler/ood/' altına konmamalı (kontrol.py siniflar.txt uyarısı verir); "
            "ayrı bir 'ood/' klasöründe tutulmalı."
        )

    sinif_fotolari, sinif_nesneleri, kimlik_siniflari = _dosyalari_tara(dizin, dosyalar, min_cozunurluk, sonuc)
    for nesne_id, siniflar in sorted(kimlik_siniflari.items()):
        if len(siniflar) > 1:
            sonuc.hatalar.append(
                f"Aynı nesne kimliği birden çok sınıfta kullanılmış: '{nesne_id}' -> {sorted(siniflar)}"
            )

    _gorev_hedeflerini_denetle(tur, sinif_fotolari, sinif_nesneleri, sonuc)

    ana_toplam_foto = sum(len(sinif_fotolari[s]) for s in GECERLI_SINIFLAR)
    ana_toplam_nesne = sum(len(sinif_nesneleri[s]) for s in GECERLI_SINIFLAR)
    bolme_raporu = None
    if bolme_testi and ana_toplam_nesne >= 3 and tur != "g19":
        bolme_raporu = _bolme_kuru_kosu(sinif_fotolari, hamming_esigi, sonuc)

    sonuc.ozet = {
        "dizin": str(dizin),
        "tur": tur,
        "toplam_foto": len(dosyalar),
        "ana_sinif_foto": ana_toplam_foto,
        "ana_sinif_nesne": ana_toplam_nesne,
        "sinif_dagilimi": {
            s: {"nesne": len(sinif_nesneleri[s]), "foto": len(sinif_fotolari[s])}
            for s in sorted(sinif_fotolari)
        },
        "bolme_kuru_kosu": bolme_raporu,
        "hata_sayisi": len(sonuc.hatalar),
        "uyari_sayisi": len(sonuc.uyarilar),
    }
    return sonuc


def argumanlari_al() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Game of Stones (SAHA) saha fotoğraf hazırlama, EXIF temizleme ve doğrulama aracı."
    )
    sub = ap.add_subparsers(dest="komut", required=True)

    p_tekil = sub.add_parser("tekil", help="Tek fotoğrafı EXIF'siz temiz JPEG'e çevir (ör. docs/duzenek.jpg).")
    p_tekil.add_argument("kaynak", type=Path, help="Ham fotoğraf yolu (çalışma dizini içinde)")
    p_tekil.add_argument("--cikti", type=Path, required=True, help="Temiz JPEG hedef yolu")
    p_tekil.add_argument("--max-kenar", type=int, default=1600, help="En uzun kenar piksel sınırı (0=değiştirme)")
    p_tekil.add_argument("--kalite", type=int, default=90, help="JPEG kalitesi (varsayılan: 90)")

    p_haz = sub.add_parser("hazirla", help="Ham sınıf klasörlerinden EXIF'siz ve standart adlı set üret.")
    p_haz.add_argument("girdi", type=Path, help="Ham fotoğraf kök klasörü (<sinif>/<nesne>/*.jpg)")
    p_haz.add_argument("--cikti", type=Path, required=True, help="Temiz çıktı klasörü")
    p_haz.add_argument("--baslangic-id", type=int, default=1, help="Nesne sayaç başlangıcı (ör. 2. turda 16)")
    p_haz.add_argument("--nesne-basi-foto", type=int, default=0, help="Düz klasörde N'li gruplama (0=kapalı)")
    p_haz.add_argument("--max-kenar", type=int, default=1024, help="En uzun kenar piksel sınırı (0=değiştirme)")
    p_haz.add_argument("--kalite", type=int, default=90, help="JPEG kalitesi (varsayılan: 90)")
    p_haz.add_argument("--oneki-koru", action="store_true", help="Nesne alt klasör adını kimlik olarak koru")
    p_haz.add_argument("--kuru", action="store_true", help="Dosya yazmadan önizleme raporu çıkar")

    p_den = sub.add_parser("denetle", help="Hazır fotoğraf klasörünü tüm kurallar + bolme.py ile doğrula.")
    p_den.add_argument("dizin", type=Path, help="Denetlenecek fotoğraf klasörü")
    p_den.add_argument("--tur", choices=("genel", "g12", "g18", "g19"), default="genel")
    p_den.add_argument("--bolme-atla", action="store_true", help="bolme.py kuru koşusunu atla")
    p_den.add_argument("--hamming", type=int, default=5, help="bolme.py dHash Hamming eşiği")
    p_den.add_argument("--json-cikti", type=Path, default=None, help="JSON rapor kayıt yolu")

    return ap.parse_args()


def _calistir_tekil(a: argparse.Namespace) -> int:
    kaynak = guvenli_yol_coz(a.kaynak)
    cikti = guvenli_yol_coz(a.cikti)
    bilgi = temiz_jpeg_kaydet(kaynak, cikti, max_kenar=a.max_kenar, kalite=a.kalite)
    print(json.dumps(bilgi, ensure_ascii=False, indent=2))
    print(f"OK: EXIF temizlendi -> {cikti}")
    return 0


def _calistir_hazirla(a: argparse.Namespace) -> int:
    girdi = guvenli_yol_coz(a.girdi)
    cikti = guvenli_yol_coz(a.cikti)
    rapor = toplu_hazirla(
        girdi,
        cikti,
        baslangic_id=a.baslangic_id,
        nesne_basi_foto=a.nesne_basi_foto,
        max_kenar=a.max_kenar,
        kalite=a.kalite,
        oneki_koru=a.oneki_koru,
        kuru=a.kuru,
    )
    print(json.dumps({k: v for k, v in rapor.items() if k != "dosyalar"}, ensure_ascii=False, indent=2))
    return 0


def _calistir_denetle(a: argparse.Namespace) -> int:
    dizin = guvenli_yol_coz(a.dizin)
    sonuc = seti_denetle(
        dizin,
        tur=a.tur,
        bolme_testi=not a.bolme_atla,
        hamming_esigi=a.hamming,
    )
    if a.json_cikti is not None:
        rapor_yolu = guvenli_yol_coz(a.json_cikti)
        with rapor_yolu.open("w", encoding="utf-8") as f:
            json.dump(
                {"ozet": sonuc.ozet, "hatalar": sonuc.hatalar, "uyarilar": sonuc.uyarilar},
                f,
                ensure_ascii=False,
                indent=2,
            )
    print(json.dumps(sonuc.ozet, ensure_ascii=False, indent=2))
    for u in sonuc.uyarilar:
        print(f"UYARI: {u}", file=sys.stderr)
    for h in sonuc.hatalar:
        print(f"HATA: {h}", file=sys.stderr)
    return 0 if sonuc.basarili else 1


def main() -> int:
    a = argumanlari_al()
    if a.komut == "tekil":
        return _calistir_tekil(a)
    if a.komut == "hazirla":
        return _calistir_hazirla(a)
    if a.komut == "denetle":
        return _calistir_denetle(a)
    return 2


if __name__ == "__main__":
    sys.exit(main())
