#!/usr/bin/env python3
"""Nesne-grubu bölme ve K2 kapısı doğrulama aracı.

Girdi klasöründeki fotoğrafların dosya adı nesne kimliğiyle başlar (ör. pet-0123_a.jpg ->
nesne "pet-0123"; kimlik = ilk '_' öncesi). Aynı nesnenin tüm fotoğrafları aynı bölmeye
(train/val/test) düşer; böylece test setine aynı nesneden sızıntı olmaz. Ardından bölmeler
arası yakın-kopya denetimi (dHash/aHash, Hamming <= eşik) yapılır ve rapor yazılır.

İki çalışma modu vardır:
  1. Standart mod: girdi klasörünü --oran (train, val, test) ile böler.
  2. Kilitli test (K2) modu (--kilitli-test): test-seti/goruntuler/ kilitli tutulur;
     eğitim havuzu (bir veya daha çok klasör) sınıf ve kaynak tabakalı biçimde train/val
     olarak bölünür, havuz içi yakın-kopya kümeleri atomik atanır ve train/val/test
     arasında 0 yakın-kopya + 0 nesne kimliği çakışması + siniflar.txt eşlemesi doğrulanır.

Komut satırı yolları çalışma dizini içinde olmalıdır.
Varsayılan: kopyalama yapmaz (kuru çalıştırma); --kopyala ile dosyaları yazar.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOLME_TRAIN = "train"
BOLME_VAL = "val"
BOLME_TEST = "test"
BOLME_ADLARI = (BOLME_TRAIN, BOLME_VAL, BOLME_TEST)
HASH_DHASH = "dhash"
HASH_AHASH = "ahash"
ANAHTAR_YAKIN_KOPYALAR = "yakin_kopyalar"
TEST_DOSYA_ADI = re.compile(r"^[a-z0-9_-]+$")
TEST_SETI_SINIRI = 500
_RESAMPLING = getattr(Image, "Resampling", Image)
_BILINEAR = _RESAMPLING.BILINEAR

_TRAINING_DIZINI = Path(__file__).resolve().parent
if str(_TRAINING_DIZINI) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIZINI))
try:
    import saha_foto_hazirla as _sfh  # noqa: E402
except ImportError:
    _sfh = None


# G-20 / K2 değişikliği: Önceki iskeletteki nesne_kimligi, ahash, dhash, bitler, hamming,
# bol, yakin_kopyalar işlevleri ve standart --oran CLI arayüzü (saha_foto_hazirla.py ve
# acik_veri_hazirla.py uyumu için) korunmuştur. Eklenenler:
#   1. guvenli_yol_coz(): CLI yollarında path-traversal koruması (SonarCloud S8707).
#   2. --kilitli-test (K2) modu: PR #55 ile main'e giren 120 görsellik test-seti/ dokunulmadan
#      kilitli tutulur; TrashNet düz stüdyo arka planındaki 51 görsel yakın-kopya kümesi
#      (düz bölmede 734 train<->val çifti üretiyordu) atomik kümelenip (kaynak, sınıf) tabakalı
#      bölünerek 0 yakın-kopya ve deterministik val_nesne_kimlikleri sağlanır.
def guvenli_yol_coz(yol: Path | str, kok: Path | None = None) -> Path:
    """CLI yolunu çalışma kökü içinde kanonikleştirir (path traversal engeli)."""
    taban = os.path.realpath(str(kok if kok is not None else Path.cwd()))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def nesne_kimligi(yol: Path) -> str:
    return yol.stem.split("_")[0]


def ahash(yol: Path, boyut: int = 8) -> int:
    with Image.open(yol) as img:
        g = np.asarray(img.convert("L").resize((boyut, boyut), _BILINEAR), dtype=np.float32)
    return bitler(g > g.mean())


def dhash(yol: Path, boyut: int = 8) -> int:
    with Image.open(yol) as img:
        g = np.asarray(img.convert("L").resize((boyut + 1, boyut), _BILINEAR), dtype=np.float32)
    return bitler(g[:, 1:] > g[:, :-1])


def bitler(maske: np.ndarray) -> int:
    return int("".join("1" if b else "0" for b in maske.flatten()), 2)


def hamming(a: int, b: int) -> int:
    # G-20: bin(a ^ b).count("1") ile birebir aynı sonucu verir, 2.700+ görselde daha hızlıdır.
    return (a ^ b).bit_count()


def _hash_fonksiyonu(hash_adi: str):
    return dhash if hash_adi == HASH_DHASH else ahash


def _gorsel_dosyalari(dizin: Path) -> list[Path]:
    return sorted(y for y in dizin.rglob("*") if y.is_file() and y.suffix.lower() in UZANTILAR)


def bol(nesneler: list[str], oranlar: tuple[float, float, float], tohum: int) -> dict[str, str]:
    nesneler = sorted(nesneler)
    random.Random(tohum).shuffle(nesneler)
    n = len(nesneler)
    n_train = round(n * oranlar[0])
    n_val = round(n * oranlar[1])
    atama = {}
    for i, o in enumerate(nesneler):
        if i < n_train:
            atama[o] = BOLME_TRAIN
        elif i < n_train + n_val:
            atama[o] = BOLME_VAL
        else:
            atama[o] = BOLME_TEST
    return atama


def _rapor_yolu(yol: Path, goreli_kok: Path | None) -> str:
    if goreli_kok is not None:
        try:
            return yol.resolve().relative_to(goreli_kok.resolve()).as_posix()
        except ValueError:
            pass
    return f"{yol.parent.name}/{yol.name}"


def _capraz_hash_eslesmeleri(
    hashler: list[tuple[str, Path, int]],
    esik: int,
    goreli_kok: Path | None = None,
) -> list[tuple[str, str, str, str, int]]:
    cift = []
    n = len(hashler)
    for i in range(n):
        ad_i, yol_i, h_i = hashler[i]
        for j in range(i + 1, n):
            ad_j, yol_j, h_j = hashler[j]
            if ad_i == ad_j:
                continue
            mesafe = (h_i ^ h_j).bit_count()
            if mesafe <= esik:
                cift.append((
                    ad_i,
                    _rapor_yolu(yol_i, goreli_kok),
                    ad_j,
                    _rapor_yolu(yol_j, goreli_kok),
                    mesafe,
                ))
    return cift


def yakin_kopyalar(
    bolmeler: dict[str, list[Path]],
    hash_fn,
    esik: int,
    hash_onbellek: dict[Path, int] | None = None,
    goreli_kok: Path | None = None,
):
    """Farklı bölmeler arasındaki, Hamming <= esik olan görüntü çiftleri."""
    hashler = [
        (ad, yol, hash_onbellek[yol] if hash_onbellek is not None and yol in hash_onbellek else hash_fn(yol))
        for ad, yollar in bolmeler.items()
        for yol in yollar
    ]
    if goreli_kok is None and hash_onbellek is None:
        return [
            (ad_i, str(yol_i), ad_j, str(yol_j), (h_i ^ h_j).bit_count())
            for i, (ad_i, yol_i, h_i) in enumerate(hashler)
            for ad_j, yol_j, h_j in hashler[i + 1 :]
            if ad_i != ad_j and (h_i ^ h_j).bit_count() <= esik
        ]
    return _capraz_hash_eslesmeleri(hashler, esik, goreli_kok=goreli_kok)


def siniflari_oku(siniflar_yolu: Path) -> list[str]:
    """siniflar.txt dosyasını okur, sırasını koruyarak doğrular."""
    if not siniflar_yolu.is_file():
        raise FileNotFoundError(f"siniflar.txt bulunamadı: {siniflar_yolu}")
    siniflar = [s.strip() for s in siniflar_yolu.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(siniflar) < 2:
        raise ValueError("siniflar.txt en az 2 sınıf içermelidir")
    if len(set(siniflar)) != len(siniflar):
        raise ValueError("siniflar.txt içinde yinelenen sınıf adı var")
    return siniflar


def _exif_bulgu_var_mi(yol: Path) -> bool:
    if _sfh is not None:
        return bool(_sfh.jpeg_ustveri_var_mi(yol))
    with Image.open(yol) as img:
        exif = img.getexif()
        return bool(exif and len(exif) > 0)


def _test_gorseli_denetle(yol: Path) -> tuple[bool, bool, bool]:
    """Tek test görseli için (ad_hatali, exif_hatali, okuma_hatali) döndürür."""
    ad_hatali = not bool(TEST_DOSYA_ADI.match(yol.stem))
    try:
        with Image.open(yol) as img:
            img.convert("RGB").load()
        exif_hatali = _exif_bulgu_var_mi(yol)
        return ad_hatali, exif_hatali, False
    except (OSError, ValueError):
        return ad_hatali, False, True


def _test_dosyalarini_tara(
    test_dir: Path,
    siniflar: list[str],
) -> tuple[list[Path], dict[str, int], dict[str, int], list[str]]:
    dosyalar: list[Path] = []
    sinif_basina: dict[str, int] = {}
    sayac = {"ad": 0, "exif": 0, "okuma": 0}
    hatalar: list[str] = []

    for sinif in siniflar:
        klasor = test_dir / sinif
        sinif_dosyalari = _gorsel_dosyalari(klasor) if klasor.is_dir() else []
        sinif_basina[sinif] = len(sinif_dosyalari)
        if not sinif_dosyalari:
            hatalar.append(f"K-15: '{sinif}' test sınıfında hiç görüntü yok")
        for yol in sinif_dosyalari:
            ad_h, exif_h, okuma_h = _test_gorseli_denetle(yol)
            sayac["ad"] += int(ad_h)
            sayac["exif"] += int(exif_h)
            sayac["okuma"] += int(okuma_h)
            dosyalar.append(yol)
    return dosyalar, sinif_basina, sayac, hatalar


def kilitli_testi_dogrula(test_dir: Path, siniflar: list[str]) -> tuple[list[Path], dict, list[str]]:
    """Kilitli test-seti/goruntuler klasörünü K-15, K-16, K-17, K-19 ve K-45'e göre doğrular."""
    if not test_dir.is_dir():
        return [], {}, [f"Kilitli test klasörü bulunamadı: {test_dir}"]

    alt_klasorler = sorted(d.name for d in test_dir.iterdir() if d.is_dir() and not d.name.startswith("."))
    eksik_siniflar = [s for s in siniflar if s not in alt_klasorler]
    fazla_klasorler = [k for k in alt_klasorler if k not in siniflar]
    hatalar: list[str] = []
    if eksik_siniflar:
        hatalar.append(f"K-15: eksik test sınıf klasörleri: {', '.join(eksik_siniflar)}")
    if fazla_klasorler:
        hatalar.append(f"K-16/K-19: siniflar.txt dışı klasörler: {', '.join(fazla_klasorler)}")

    dosyalar, sinif_basina, sayac, tarama_hatalari = _test_dosyalarini_tara(test_dir, siniflar)
    hatalar.extend(tarama_hatalari)
    if not dosyalar or len(dosyalar) > TEST_SETI_SINIRI:
        hatalar.append(f"K-15: kilitli test örnek sayısı 1-{TEST_SETI_SINIRI} aralığında olmalı, mevcut: {len(dosyalar)}")
    if sayac["ad"]:
        hatalar.append(f"K-17: {sayac['ad']} test dosyası ad kuralına uymuyor")
    if sayac["exif"]:
        hatalar.append(f"K-45: {sayac['exif']} test dosyasında EXIF/üstveri kalıntısı var")
    if sayac["okuma"]:
        hatalar.append(f"{sayac['okuma']} test görüntüsü açılamadı")

    ozet = {
        "toplam_goruntu": len(dosyalar),
        "sinif_basina": sinif_basina,
        "siniflar_txt_uyumlu": not eksik_siniflar and not fazla_klasorler,
        "ood_klasoru_yok": "ood" not in alt_klasorler,
        "ad_kurali_hatasi": sayac["ad"],
        "exif_hatasi": sayac["exif"],
        "okuma_hatasi": sayac["okuma"],
    }
    return dosyalar, ozet, hatalar


def _union_find_bul(ebeveyn: dict[str, str], x: str) -> str:
    while ebeveyn.get(x, x) != x:
        ebeveyn[x] = ebeveyn.get(ebeveyn[x], ebeveyn[x])
        x = ebeveyn[x]
    return x


def _union_find_birlestir(ebeveyn: dict[str, str], a: str, b: str) -> None:
    ra = _union_find_bul(ebeveyn, a)
    rb = _union_find_bul(ebeveyn, b)
    if ra != rb:
        ebeveyn[rb] = ra


def yakin_kopya_kumeleri(
    gruplar: dict[str, list[Path]],
    hash_haritasi: dict[Path, int],
    esik: int,
) -> list[list[str]]:
    """Hamming <= esik yakın-kopya çifti paylaşan nesneleri atomik kümelerde birleştirir.

    G-20 gerekçesi: TrashNet beyaz stüdyo arka planı nedeniyle farklı nesneler dHash <= 5
    mesafesinde kümelenebiliyor; kümeyi bölmeden tek tarafa atamak görsel silmeden
    train<->val yakın-kopya sızıntısını 0'a indirir.
    """
    ebeveyn = {nesne: nesne for nesne in gruplar}
    ornekler = [(nesne, hash_haritasi[yol]) for nesne in sorted(gruplar) for yol in gruplar[nesne]]
    n = len(ornekler)
    for i in range(n):
        nesne_i, h_i = ornekler[i]
        for j in range(i + 1, n):
            nesne_j, h_j = ornekler[j]
            if nesne_i != nesne_j and (h_i ^ h_j).bit_count() <= esik:
                _union_find_birlestir(ebeveyn, nesne_i, nesne_j)

    kumeler: dict[str, list[str]] = defaultdict(list)
    for nesne in sorted(gruplar):
        kumeler[_union_find_bul(ebeveyn, nesne)].append(nesne)
    return sorted((sorted(uyeler) for uyeler in kumeler.values()), key=lambda u: (-len(u), u[0]))


def _stratum_hedefleri(
    nesne_kaynak: dict[str, str],
    nesne_sinif: dict[str, str],
    gruplar: dict[str, list[Path]],
    val_orani: float,
) -> dict[tuple[str, str], int]:
    toplam: dict[tuple[str, str], int] = defaultdict(int)
    for nesne, yollar in gruplar.items():
        toplam[(nesne_kaynak[nesne], nesne_sinif[nesne])] += len(yollar)
    return {
        anahtar: (max(1, round(adet * val_orani)) if adet >= 2 and val_orani > 0 else 0)
        for anahtar, adet in toplam.items()
    }


def _kume_stratum_anahtari(
    uyeler: list[str],
    gruplar: dict[str, list[Path]],
    nesne_kaynak: dict[str, str],
    nesne_sinif: dict[str, str],
    hedefler: dict[tuple[str, str], int],
) -> tuple[str, str] | None:
    siniflar = {nesne_sinif[u] for u in uyeler}
    kaynaklar = {nesne_kaynak[u] for u in uyeler}
    if len(siniflar) != 1 or len(kaynaklar) != 1:
        return None
    anahtar = (next(iter(kaynaklar)), next(iter(siniflar)))
    kume_foto = sum(len(gruplar[u]) for u in uyeler)
    return anahtar if kume_foto <= max(3, hedefler[anahtar] // 4) else None


def _stratum_ata(
    adaylar: list[list[str]],
    gruplar: dict[str, list[Path]],
    hedef: int,
    rng: random.Random,
    atama: dict[str, str],
) -> None:
    karisik = list(adaylar)
    rng.shuffle(karisik)
    secilen_foto = 0
    for uyeler in karisik:
        kume_foto = sum(len(gruplar[u]) for u in uyeler)
        val_uygun = secilen_foto < hedef and secilen_foto + kume_foto <= hedef + max(1, kume_foto - 1)
        bolme_adi = BOLME_VAL if val_uygun else BOLME_TRAIN
        if val_uygun:
            secilen_foto += kume_foto
        for u in uyeler:
            atama[u] = bolme_adi


def tabakali_train_val_bol(
    gruplar: dict[str, list[Path]],
    nesne_kaynak: dict[str, str],
    nesne_sinif: dict[str, str],
    kumeler: list[list[str]],
    val_orani: float,
    tohum: int,
) -> dict[str, str]:
    """Atomik görsel kümeleri koruyarak (kaynak, sınıf) tabakalı train/val ataması yapar."""
    hedefler = _stratum_hedefleri(nesne_kaynak, nesne_sinif, gruplar, val_orani)
    stratum_adaylari: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
    atama: dict[str, str] = {}

    for uyeler in kumeler:
        anahtar = _kume_stratum_anahtari(uyeler, gruplar, nesne_kaynak, nesne_sinif, hedefler)
        if anahtar is not None:
            stratum_adaylari[anahtar].append(uyeler)
        else:
            for u in uyeler:
                atama[u] = BOLME_TRAIN

    rng = random.Random(tohum)
    for anahtar in sorted(stratum_adaylari):
        _stratum_ata(stratum_adaylari[anahtar], gruplar, hedefler[anahtar], rng, atama)
    return atama


def _sinif_havuzunu_ekle(
    sinif_dir: Path,
    kaynak: str,
    sinif: str,
    gruplar: dict[str, list[Path]],
    nesne_kaynak: dict[str, str],
    nesne_sinif: dict[str, str],
) -> list[str]:
    hatalar: list[str] = []
    if not sinif_dir.is_dir():
        return hatalar
    for yol in _gorsel_dosyalari(sinif_dir):
        nesne = nesne_kimligi(yol)
        if nesne in nesne_sinif and nesne_sinif[nesne] != sinif:
            hatalar.append(f"K-18: '{nesne}' nesnesi birden çok sınıfta bulunuyor")
        gruplar[nesne].append(yol)
        nesne_sinif[nesne] = sinif
        nesne_kaynak.setdefault(nesne, kaynak)
    return hatalar


def _havuz_topla(
    girdiler: list[Path],
    siniflar: list[str],
) -> tuple[dict[str, list[Path]], dict[str, str], dict[str, str], list[str]]:
    gruplar: dict[str, list[Path]] = defaultdict(list)
    nesne_kaynak: dict[str, str] = {}
    nesne_sinif: dict[str, str] = {}
    hatalar: list[str] = []

    for girdi in girdiler:
        for sinif in siniflar:
            hatalar.extend(
                _sinif_havuzunu_ekle(girdi / sinif, girdi.name, sinif, gruplar, nesne_kaynak, nesne_sinif)
            )
    if not gruplar:
        hatalar.append("Eğitim havuzunda siniflar.txt ile eşleşen görüntü bulunamadı")
    return gruplar, nesne_kaynak, nesne_sinif, hatalar


def _sinif_sayimlari(
    bolmeler: dict[str, list[Path]],
    siniflar: list[str],
) -> dict[str, dict[str, int]]:
    sonuc: dict[str, dict[str, int]] = {}
    for bolme_adi in BOLME_ADLARI:
        sayac = {s: 0 for s in siniflar}
        for yol in bolmeler[bolme_adi]:
            sinif = yol.parent.name
            if sinif in sayac:
                sayac[sinif] += 1
        sonuc[bolme_adi] = sayac
    return sonuc


def _kaynak_sinif_sayimlari(
    bolmeler: dict[str, list[Path]],
    yol_kaynak: dict[Path, str],
    siniflar: list[str],
) -> dict[str, dict[str, dict[str, int]]]:
    sonuc: dict[str, dict[str, dict[str, int]]] = {}
    for bolme_adi in BOLME_ADLARI:
        kaynak_map: dict[str, dict[str, int]] = {}
        for yol in bolmeler[bolme_adi]:
            kaynak = yol_kaynak[yol]
            sinif = yol.parent.name
            kaynak_map.setdefault(kaynak, {s: 0 for s in siniflar})
            if sinif in kaynak_map[kaynak]:
                kaynak_map[kaynak][sinif] += 1
        sonuc[bolme_adi] = dict(sorted(kaynak_map.items()))
    return sonuc


def _ood_test_denetle(
    ood_dizinleri: list[Path],
    test_dosyalar: list[Path],
    test_nesneleri: set[str],
    hash_fn,
    hash_haritasi: dict[Path, int],
    esik: int,
) -> tuple[int, int]:
    ood_dosyalar = [y for d in ood_dizinleri if d.is_dir() for y in _gorsel_dosyalari(d)]
    if not ood_dosyalar:
        return 0, 0
    ood_nesneleri = {nesne_kimligi(y) for y in ood_dosyalar}
    id_cakisma = len(ood_nesneleri & test_nesneleri)
    for y in ood_dosyalar:
        hash_haritasi[y] = hash_fn(y)
    cift = yakin_kopyalar(
        {"ood": ood_dosyalar, BOLME_TEST: test_dosyalar},
        hash_fn,
        esik,
        hash_onbellek=hash_haritasi,
    )
    return id_cakisma, len(cift)


def kilitli_test_bol(
    girdiler: list[Path],
    kilitli_test: Path,
    siniflar_yolu: Path,
    val_orani: float = 0.15,
    tohum: int = 42,
    hash_adi: str = HASH_DHASH,
    hamming_esigi: int = 5,
    ood_dizinleri: list[Path] | None = None,
) -> tuple[dict, dict[str, list[Path]], list[str]]:
    """K2 kapısı: kilitli test setini doğrular, havuzu 0 yakın-kopya ile train/val böler."""
    siniflar = siniflari_oku(siniflar_yolu)
    test_dosyalar, test_ozet, hatalar = kilitli_testi_dogrula(kilitli_test, siniflar)
    gruplar, nesne_kaynak, nesne_sinif, havuz_hatalari = _havuz_topla(girdiler, siniflar)
    hatalar.extend(havuz_hatalari)
    if hatalar:
        return {}, {k: [] for k in BOLME_ADLARI}, hatalar

    test_nesneleri = {nesne_kimligi(y) for y in test_dosyalar}
    id_cakisma = sorted(set(gruplar) & test_nesneleri)
    if id_cakisma:
        hatalar.append(f"K-18: eğitim havuzu ile kilitli test arasında {len(id_cakisma)} nesne kimliği çakışıyor")

    hash_fn = _hash_fonksiyonu(hash_adi)
    havuz_dosyalar = [y for nesne in sorted(gruplar) for y in gruplar[nesne]]
    hash_haritasi = {y: hash_fn(y) for y in havuz_dosyalar + test_dosyalar}

    kumeler = yakin_kopya_kumeleri(gruplar, hash_haritasi, hamming_esigi)
    atama = tabakali_train_val_bol(gruplar, nesne_kaynak, nesne_sinif, kumeler, val_orani, tohum)

    bolmeler: dict[str, list[Path]] = {BOLME_TRAIN: [], BOLME_VAL: [], BOLME_TEST: list(test_dosyalar)}
    for nesne in sorted(gruplar):
        bolmeler[atama[nesne]].extend(gruplar[nesne])

    cift = yakin_kopyalar(bolmeler, hash_fn, hamming_esigi, hash_onbellek=hash_haritasi)
    ood_id_cakisma, ood_kopya = _ood_test_denetle(
        ood_dizinleri or [], test_dosyalar, test_nesneleri, hash_fn, hash_haritasi, hamming_esigi
    )
    if ood_id_cakisma:
        hatalar.append(f"K-18: OOD seti ile kilitli test arasında {ood_id_cakisma} nesne kimliği çakışıyor")
    if ood_kopya:
        hatalar.append(f"K-18: OOD seti ile kilitli test arasında {ood_kopya} yakın-kopya çifti bulundu")

    yol_kaynak = {y: nesne_kaynak[n] for n, yollar in gruplar.items() for y in yollar}
    for y in test_dosyalar:
        yol_kaynak[y] = "kilitli_test_seti"

    coklu_kumeler = [k for k in kumeler if len(k) > 1]
    test_ozet["nesne_kimligi_cakismasi"] = len(id_cakisma) + ood_id_cakisma
    test_ozet["ood_capraz_yakin_kopya"] = ood_kopya

    val_nesneleri = sorted(n for n, b in atama.items() if b == BOLME_VAL)
    rapor = {
        "mod": "kilitli-test",
        "nesne_sayisi": len(gruplar) + len(test_nesneleri),
        "goruntu_sayisi": {k: len(v) for k, v in bolmeler.items()},
        "nesne_sayisi_bolme": {
            BOLME_TRAIN: sum(1 for b in atama.values() if b == BOLME_TRAIN),
            BOLME_VAL: len(val_nesneleri),
            BOLME_TEST: len(test_nesneleri),
        },
        "hash": hash_adi,
        "hamming_esigi": hamming_esigi,
        "tohum": tohum,
        "val_orani": val_orani,
        "sinif_sirasi": siniflar,
        "class_to_idx": {s: i for i, s in enumerate(siniflar)},
        "sinif_dagilimi": _sinif_sayimlari(bolmeler, siniflar),
        "kaynak_sinif_dagilimi": _kaynak_sinif_sayimlari(bolmeler, yol_kaynak, siniflar),
        "yakin_kopya_kumeleme": {
            "tekil_nesne_sayisi": sum(1 for k in kumeler if len(k) == 1),
            "coklu_kume_sayisi": len(coklu_kumeler),
            "kume_ici_goruntu_sayisi": sum(len(gruplar[n]) for k in coklu_kumeler for n in k),
            "en_buyuk_kume_boyutu": max((len(k) for k in kumeler), default=0),
        },
        "kilitli_test_dogrulama": test_ozet,
        "yakin_kopya_cift_sayisi": len(cift),
        ANAHTAR_YAKIN_KOPYALAR: [dict(zip(("bolme_a", "dosya_a", "bolme_b", "dosya_b", "mesafe"), x)) for x in cift],
        "val_nesne_kimlikleri": val_nesneleri,
        "kilitli_test_nesne_kimlikleri": sorted(test_nesneleri),
    }
    return rapor, bolmeler, hatalar


def _bolmeleri_kopyala(bolmeler: dict[str, list[Path]], cikti: Path, kaynak_kok: Path | None) -> None:
    for ad, yollar in bolmeler.items():
        for y in yollar:
            goreli = y.relative_to(kaynak_kok) if kaynak_kok is not None else Path(y.parent.name) / y.name
            hedef = guvenli_yol_coz(Path(ad) / goreli, kok=cikti)
            hedef.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(y, hedef)


def _standart_calistir(a: argparse.Namespace, kok: Path) -> int:
    if abs(sum(a.oran) - 1.0) > 1e-6:
        print("HATA: oranların toplamı 1 olmalı", file=sys.stderr)
        return 2
    girdi = guvenli_yol_coz(a.girdi[0], kok=kok)
    dosyalar = _gorsel_dosyalari(girdi)
    if not dosyalar:
        print("HATA: görüntü bulunamadı", file=sys.stderr)
        return 2

    gruplar = defaultdict(list)
    for y in dosyalar:
        gruplar[nesne_kimligi(y)].append(y)
    atama = bol(list(gruplar), tuple(a.oran), a.tohum)
    bolmeler = {k: [] for k in BOLME_ADLARI}
    for nesne, yollar in gruplar.items():
        bolmeler[atama[nesne]].extend(yollar)

    cift = yakin_kopyalar(bolmeler, _hash_fonksiyonu(a.hash), a.hamming)
    rapor = {
        "nesne_sayisi": len(gruplar),
        "goruntu_sayisi": {k: len(v) for k, v in bolmeler.items()},
        "nesne_sayisi_bolme": {k: sum(1 for o in atama.values() if o == k) for k in bolmeler},
        "hash": a.hash,
        "hamming_esigi": a.hamming,
        "tohum": a.tohum,
        "yakin_kopya_cift_sayisi": len(cift),
        ANAHTAR_YAKIN_KOPYALAR: [dict(zip(("bolme_a", "dosya_a", "bolme_b", "dosya_b", "mesafe"), c)) for c in cift],
    }
    rapor_yolu = guvenli_yol_coz(a.rapor, kok=kok)
    rapor_yolu.parent.mkdir(parents=True, exist_ok=True)
    rapor_yolu.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in rapor.items() if k != ANAHTAR_YAKIN_KOPYALAR}, ensure_ascii=False))
    if cift:
        print(f"UYARI: {len(cift)} yakın-kopya çifti bölmeler arasında; ayrıntı: {rapor_yolu}", file=sys.stderr)

    if a.kopyala:
        if not a.cikti:
            print("HATA: --kopyala için --cikti gerekli", file=sys.stderr)
            return 2
        _bolmeleri_kopyala(bolmeler, guvenli_yol_coz(a.cikti, kok=kok), kaynak_kok=girdi)
    return 1 if cift else 0


def _kilitli_test_calistir(a: argparse.Namespace, kok: Path) -> int:
    if not (0.0 < a.val_orani < 0.5):
        print("HATA: --val-orani 0 ile 0.5 arasında olmalı", file=sys.stderr)
        return 2
    girdiler = [guvenli_yol_coz(g, kok=kok) for g in a.girdi]
    kilitli_test = guvenli_yol_coz(a.kilitli_test, kok=kok)
    siniflar_yolu = guvenli_yol_coz(a.siniflar or (a.kilitli_test.parent / "siniflar.txt"), kok=kok)
    ood_dizinleri = [guvenli_yol_coz(d, kok=kok) for d in (a.ood_kontrol or [])]

    rapor, bolmeler, hatalar = kilitli_test_bol(
        girdiler=girdiler,
        kilitli_test=kilitli_test,
        siniflar_yolu=siniflar_yolu,
        val_orani=a.val_orani,
        tohum=a.tohum,
        hash_adi=a.hash,
        hamming_esigi=a.hamming,
        ood_dizinleri=ood_dizinleri,
    )
    for h in hatalar:
        print(f"HATA: {h}", file=sys.stderr)
    if not rapor:
        return 1

    rapor_yolu = guvenli_yol_coz(a.rapor, kok=kok)
    rapor_yolu.parent.mkdir(parents=True, exist_ok=True)
    rapor_yolu.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ozet_disi = {ANAHTAR_YAKIN_KOPYALAR, "val_nesne_kimlikleri", "kilitli_test_nesne_kimlikleri"}
    print(json.dumps({k: v for k, v in rapor.items() if k not in ozet_disi}, ensure_ascii=False, indent=2))
    if rapor["yakin_kopya_cift_sayisi"]:
        print(
            f"UYARI: {rapor['yakin_kopya_cift_sayisi']} yakın-kopya çifti bölmeler arasında; ayrıntı: {rapor_yolu}",
            file=sys.stderr,
        )
    if a.kopyala:
        if not a.cikti:
            print("HATA: --kopyala için --cikti gerekli", file=sys.stderr)
            return 2
        _bolmeleri_kopyala(bolmeler, guvenli_yol_coz(a.cikti, kok=kok), kaynak_kok=None)
    return 1 if hatalar or rapor["yakin_kopya_cift_sayisi"] else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("girdi", type=Path, nargs="+", help="Görüntü klasörü (kilitli test modunda birden çok olabilir)")
    ap.add_argument("--cikti", type=Path, help="Bölmelerin kopyalanacağı klasör (--kopyala ile)")
    ap.add_argument("--oran", type=float, nargs=3, default=(0.7, 0.15, 0.15), metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--kilitli-test", type=Path, default=None, help="Kilitli test-seti/goruntuler klasörü (K2 modu)")
    ap.add_argument("--siniflar", type=Path, default=None, help="siniflar.txt yolu (varsayılan: kilitli-test/../siniflar.txt)")
    ap.add_argument("--val-orani", type=float, default=0.15, help="Kilitli test modunda doğrulama oranı")
    ap.add_argument("--ood-kontrol", type=Path, nargs="*", default=None, help="Kilitli test ile çapraz denetlenecek OOD klasörleri")
    ap.add_argument("--tohum", type=int, default=42)
    ap.add_argument("--hash", choices=(HASH_DHASH, HASH_AHASH), default=HASH_DHASH)
    ap.add_argument("--hamming", type=int, default=5)
    ap.add_argument("--kopyala", action="store_true")
    ap.add_argument("--rapor", type=Path, default=Path("bolme_raporu.json"))
    a = ap.parse_args()

    kok = Path.cwd()
    try:
        if a.kilitli_test is not None:
            return _kilitli_test_calistir(a, kok)
        return _standart_calistir(a, kok)
    except (ValueError, FileNotFoundError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
