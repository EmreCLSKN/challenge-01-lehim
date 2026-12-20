#!/usr/bin/env python3
"""Açık lisanslı (TrashNet MIT + TACO CC BY 4.0) tekrarlanabilir veri hazırlama betiği.

Eğitim/doğrulama ve OOD verilerini repoya kopyalamadan (K-20) belirtilen yerel klasörde
hazırlar; kilitli test seti ile sıfır image_id ve sıfır dHash çakışması sağlar:
  - trashnet_egitim/  : TrashNet (MIT, 4 sınıf: pet, cam, metal, kagit-karton)
  - trashnet_ood/     : TrashNet 'trash' sınıfı (MIT)
  - taco_ek_egitim/   : TACO bbox kırpımları (CC BY 4.0, testten ayrı image_id)
  - kilitli_test_seti/: TACO bbox kırpımları (CC BY 4.0, sınıf başı 30 = 120 foto)
  - ood_seti/         : Dengeli TACO OOD kırpımları (CC BY 4.0, kategori başı sınır)

Yalnızca Python 3.10+ standart kütüphanesi + numpy + Pillow kullanır.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

_TRAINING_DIZINI = Path(__file__).resolve().parent
if str(_TRAINING_DIZINI) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIZINI))
import bolme  # noqa: E402
import saha_foto_hazirla as sfh  # noqa: E402

USER_AGENT = "GameOfStonesEdgeAI/1.0 (T3 Gemstone Challenge-1 open-source dataset builder)"
TRASHNET_ZIP_URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
TACO_ANNOTATIONS_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"

IZINLI_SUNUCULAR = (
    "raw.githubusercontent.com",
    "img.tacodataset.org",
    "staticflickr.com",
)

LISANS_MIT = "MIT"
LISANS_CC_BY = "TACO (CC BY 4.0 / arXiv:2003.06975)"
LISANS_TACO_CC = "CC (TACO)"
YASAK_LISANS_ANAHTARLARI = ("ODBL", "OPENLITTERMAP", "BY-NC", "BY-SA", "NONCOMMERCIAL", "SHAREALIKE")
# K-46: okunabilir kargo adresi (kişisel veri) içeren TACO görüntü kimlikleri
HARIC_TACO_IDLER = frozenset({820, 1151})
BOLME_TRASHNET_EGITIM = "trashnet_egitim"
BOLME_TRASHNET_OOD = "trashnet_ood"
BOLME_TACO_EGITIM = "taco_ek_egitim"
BOLME_KILITLI_TEST = "kilitli_test_seti"
BOLME_OOD = "ood_seti"
TACO_YAZAR = "Pedro Proenca & TACO Contributors"
TRASHNET_YAZAR = "Gary Thung & Mindy Yang (Stanford CS229)"
TRASHNET_URL = "https://github.com/garythung/trashnet"

TRASHNET_ESLEME = {
    "plastic": sfh.SINIF_PET,
    "glass": sfh.SINIF_CAM,
    "metal": sfh.SINIF_METAL,
    "paper": sfh.SINIF_KAGIT_KARTON,
    "cardboard": sfh.SINIF_KAGIT_KARTON,
    "trash": sfh.SINIF_OOD,
}

TACO_ESLEME = {
    "Clear plastic bottle": sfh.SINIF_PET,
    "Other plastic bottle": sfh.SINIF_PET,
    "Glass bottle": sfh.SINIF_CAM,
    "Glass jar": sfh.SINIF_CAM,
    "Drink can": sfh.SINIF_METAL,
    "Food Can": sfh.SINIF_METAL,
    "Drink carton": sfh.SINIF_KAGIT_KARTON,
    "Other carton": sfh.SINIF_KAGIT_KARTON,
    "Corrugated carton": sfh.SINIF_KAGIT_KARTON,
    "Egg carton": sfh.SINIF_KAGIT_KARTON,
    "Meal carton": sfh.SINIF_KAGIT_KARTON,
    "Normal paper": sfh.SINIF_KAGIT_KARTON,
    "Paper bag": sfh.SINIF_KAGIT_KARTON,
    "Paper cup": sfh.SINIF_KAGIT_KARTON,
    # Dengeli gerçek saha OOD (DOA ve mavi kutu dışı)
    "Styrofoam piece": sfh.SINIF_OOD,
    "Single-use carrier bag": sfh.SINIF_OOD,
    "Crisp packet": sfh.SINIF_OOD,
    "Food waste": sfh.SINIF_OOD,
    "Shoe": sfh.SINIF_OOD,
    "Battery": sfh.SINIF_OOD,
    "Rope & strings": sfh.SINIF_OOD,
    "Plastic straw": sfh.SINIF_OOD,
    "Foam cup": sfh.SINIF_OOD,
    "Disposable plastic cup": sfh.SINIF_OOD,
    "Blister pack": sfh.SINIF_OOD,
    "Squeezable tube": sfh.SINIF_OOD,
    "Aluminium foil": sfh.SINIF_OOD,
}

_RESAMPLING = getattr(Image, "Resampling", Image)
_LANCZOS = _RESAMPLING.LANCZOS
_BILINEAR = _RESAMPLING.BILINEAR


def url_dogrula(url: str) -> str:
    """Yalnızca izinli HTTPS kaynaklarından veri indirilmesine izin verir."""
    parca = urllib.parse.urlparse(url)
    sunucu = (parca.hostname or "").lower()
    if parca.scheme != "https":
        raise ValueError(f"Yalnızca https desteklenir: {url}")
    if not any(sunucu == s or sunucu.endswith("." + s) for s in IZINLI_SUNUCULAR):
        raise ValueError(f"İzin verilmeyen veri sunucusu: {sunucu}")
    return url


def _http_get(url: str, timeout: int = 30) -> bytes:
    guvenli_url = url_dogrula(url)
    req = urllib.request.Request(guvenli_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def kare_kirp(
    img: Image.Image,
    bbox: list[float],
    orig_w: int,
    orig_h: int,
    marj: float = 0.22,
) -> Image.Image | None:
    """COCO bbox [x, y, w, h] etrafından bağlam marjlı temiz kare kırpım alır."""
    aw, ah = img.size
    if (orig_w > orig_h) != (aw > ah) and abs(orig_w - orig_h) > 50:
        return None
    sx = aw / max(orig_w, 1)
    sy = ah / max(orig_h, 1)
    x, y, w, h = bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy
    if max(w, h) < 40 or min(w, h) < 20:
        return None
    kenar = max(w, h) * (1.0 + 2.0 * marj)
    cx, cy = x + w / 2.0, y + h / 2.0
    x1, y1 = max(0, int(round(cx - kenar / 2.0))), max(0, int(round(cy - kenar / 2.0)))
    x2, y2 = min(aw, int(round(cx + kenar / 2.0))), min(ah, int(round(cy + kenar / 2.0)))
    if (x2 - x1) < 60 or (y2 - y1) < 60:
        return None
    kirp = img.crop((x1, y1, x2, y2)).convert("RGB")
    if min(kirp.size) < 224:
        olcek = 256.0 / min(kirp.size)
        kirp = kirp.resize((int(round(kirp.width * olcek)), int(round(kirp.height * olcek))), _LANCZOS)
    elif max(kirp.size) > 768:
        kirp.thumbnail((768, 768), _LANCZOS)
    return kirp


def kalite_uygun_mu(img: Image.Image) -> bool:
    gri = np.asarray(img.convert("L").resize((64, 64), _BILINEAR), dtype=np.float32)
    ort = float(gri.mean())
    return 20.0 <= ort <= 245.0 and float(gri.std()) >= 12.0


def temiz_pil_kaydet(img: Image.Image, hedef: Path, kok: Path, kalite: int = 90) -> Path:
    guvenli_hedef = sfh.guvenli_yol_coz(hedef, kok=kok)
    rgb = img.convert("RGB")
    temiz = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    guvenli_hedef.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    temiz.save(buf, format="JPEG", quality=kalite, optimize=True, subsampling=0)
    with guvenli_hedef.open("wb") as f:
        f.write(buf.getvalue())
    kalan = sfh.jpeg_ustveri_var_mi(guvenli_hedef)
    if kalan:
        raise RuntimeError(f"EXIF temizliği doğrulanamadı ({guvenli_hedef}): {kalan}")
    return guvenli_hedef


def dhash_cakisma_var_mi(h: int, mevcut_hashler: list[int], esik: int = 6) -> bool:
    return any(bolme.hamming(h, m) <= esik for m in mevcut_hashler)


def _guvenli_zip_ac(zip_yolu: Path, hedef_dir: Path) -> None:
    hedef_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_yolu, "r") as zf:
        for uye in zf.infolist():
            if uye.is_dir() or "__MACOSX" in Path(uye.filename).parts:
                continue
            hedef = sfh.guvenli_yol_coz(uye.filename, kok=hedef_dir)
            hedef.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(uye) as kaynak, hedef.open("wb") as cikis:
                cikis.write(kaynak.read())


def taco_lisans_etiketi(ham_lisans: str | None) -> str:
    """TACO annotations.json içindeki gerçek görüntü lisansını korur."""
    metin = (ham_lisans or "").strip()
    if not metin:
        return LISANS_CC_BY
    if metin.upper() == "CC":
        return LISANS_TACO_CC
    return metin


def taco_lisans_uygun_mu(im: dict) -> bool:
    """Share-Alike (ODbL/SA), NC, K-46 hariç listesi veya izinli sunucu dışı TACO görsellerini dışlar."""
    if im.get("id") in HARIC_TACO_IDLER:
        return False
    lic = (im.get("license") or "").upper()
    if any(k in lic for k in YASAK_LISANS_ANAHTARLARI):
        return False
    kaynak_url = im.get("flickr_url") or im.get("flickr_640_url") or ""
    if not kaynak_url:
        return False
    try:
        url_dogrula(kaynak_url)
    except ValueError:
        return False
    return True


def _goruntu_siniflarini_esle(annotations: list[dict], cats: dict[int, str]) -> dict[int, set[str]]:
    """Her TACO image_id içinde bulunan eşlenmiş sınıfları toplar."""
    sonuc: dict[int, set[str]] = defaultdict(set)
    for ann in annotations:
        sinif = TACO_ESLEME.get(cats.get(ann["category_id"], ""))
        if sinif:
            sonuc[ann["image_id"]].add(sinif)
    return sonuc


def trashnet_hazirla(veri_koku: Path, mevcut_hashler: list[int]) -> list[dict]:
    veri_koku = veri_koku.resolve()
    onbellek = sfh.guvenli_yol_coz("_indirme_onbellek", kok=veri_koku)
    onbellek.mkdir(parents=True, exist_ok=True)
    zip_yolu = sfh.guvenli_yol_coz("trashnet-dataset-resized.zip", kok=onbellek)
    if not zip_yolu.is_file():
        with zip_yolu.open("wb") as f:
            f.write(_http_get(TRASHNET_ZIP_URL, timeout=120))

    ham_dir = sfh.guvenli_yol_coz("trashnet_extracted", kok=onbellek)
    if not ham_dir.is_dir():
        _guvenli_zip_ac(zip_yolu, ham_dir)

    sayac: dict[str, int] = defaultdict(int)
    kayitlar: list[dict] = []
    tum_dosyalar = sorted(
        y for y in ham_dir.rglob("*")
        if y.is_file()
        and y.suffix.lower() in sfh.UZANTILAR
        and "__MACOSX" not in y.parts
        and not y.name.startswith("._")
    )
    for yol in tum_dosyalar:
        sinif = TRASHNET_ESLEME.get(yol.parent.name.lower())
        if sinif is None:
            continue
        sayac[sinif] += 1
        bolme_adi = BOLME_TRASHNET_OOD if sinif == sfh.SINIF_OOD else BOLME_TRASHNET_EGITIM
        hedef = sfh.guvenli_yol_coz(Path(bolme_adi) / sinif / f"{sinif}-tn{sayac[sinif]:04d}_1.jpg", kok=veri_koku)
        if not hedef.is_file():
            sfh.temiz_jpeg_kaydet(yol, hedef, max_kenar=1024, kalite=90)
        h = bolme.dhash(hedef)
        mevcut_hashler.append(h)
        kayitlar.append({
            "bolme": bolme_adi,
            "sinif": sinif,
            "dosya": hedef.relative_to(veri_koku).as_posix(),
            "kaynak_veri_seti": "TrashNet",
            "lisans": LISANS_MIT,
            "yazar": TRASHNET_YAZAR,
            "kaynak_url": TRASHNET_URL,
            "dhash": f"{h:016x}",
        })
    return kayitlar


def _ann_aday_olustur(
    ann: dict,
    imgs: dict[int, dict],
    cats: dict[int, str],
    goruntu_siniflari: dict[int, set[str]] | None = None,
) -> tuple[str, dict] | None:
    ham_kat = cats.get(ann["category_id"], "")
    sinif = TACO_ESLEME.get(ham_kat)
    im = imgs.get(ann["image_id"]) if sinif else None
    if not sinif or not im or not taco_lisans_uygun_mu(im):
        return None
    if sinif == sfh.SINIF_OOD and goruntu_siniflari and goruntu_siniflari.get(im["id"]) != {sfh.SINIF_OOD}:
        return None
    url = im.get("flickr_640_url") or im.get("flickr_url")
    w, h = ann["bbox"][2], ann["bbox"][3]
    oran = w / max(h, 1.0)
    if not url or max(w, h) < 160 or min(w, h) < 75 or not (0.2 <= oran <= 5.0):
        return None
    return sinif, {
        "image_id": im["id"],
        "ham_kat": ham_kat,
        "bbox": ann["bbox"],
        "orig_w": im["width"],
        "orig_h": im["height"],
        "url": url,
        "flickr_url": im.get("flickr_url") or url,
        "lisans": taco_lisans_etiketi(im.get("license")),
        "alan": w * h,
    }


def _taco_adaylarini_topla(data: dict, test_sinif_basi: int, ek_egitim_sinif_basi: int, ood_hedef: int) -> dict[str, list[dict]]:
    imgs = {im["id"]: im for im in data["images"]}
    cats = {c["id"]: c["name"] for c in data["categories"]}
    goruntu_siniflari = _goruntu_siniflarini_esle(data["annotations"], cats)
    sinif_en_iyi: dict[str, dict[int, dict]] = defaultdict(dict)

    for ann in data["annotations"]:
        sonuc = _ann_aday_olustur(ann, imgs, cats, goruntu_siniflari)
        if sonuc is None:
            continue
        sinif, aday = sonuc
        iid = aday["image_id"]
        if iid not in sinif_en_iyi[sinif] or aday["alan"] > sinif_en_iyi[sinif][iid]["alan"]:
            sinif_en_iyi[sinif][iid] = aday

    secili: dict[str, list[dict]] = {}
    for sinif, sozluk in sinif_en_iyi.items():
        sirali = sorted(sozluk.values(), key=lambda a: -a["alan"])
        limit = (ood_hedef * 4) if sinif == sfh.SINIF_OOD else ((test_sinif_basi + ek_egitim_sinif_basi) * 2)
        secili[sinif] = sirali[:limit]
    return secili


def _taco_resim_indir(img_id: int, url: str, onbellek_dir: Path) -> tuple[int, Path | None]:
    hedef = sfh.guvenli_yol_coz(f"taco_{img_id:04d}.jpg", kok=onbellek_dir)
    if hedef.is_file() and hedef.stat().st_size > 1000:
        return img_id, hedef
    try:
        veri = _http_get(url, timeout=20)
        if len(veri) > 1000:
            with hedef.open("wb") as f:
                f.write(veri)
            return img_id, hedef
    except Exception:
        pass
    return img_id, None


def _taco_kaynaklari_indir(secili: dict[str, list[dict]], taco_img_dir: Path) -> dict[int, Path]:
    gerekli = {a["image_id"]: a["url"] for liste in secili.values() for a in liste}
    indirilen: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=10) as havuz:
        gorevler = [havuz.submit(_taco_resim_indir, iid, url, taco_img_dir) for iid, url in gerekli.items()]
        for g in as_completed(gorevler):
            iid, yol = g.result()
            if yol is not None:
                indirilen[iid] = yol
    return indirilen


def _kirp_ve_kaydet(
    aday: dict,
    kaynak_yol: Path,
    hedef_goreli: Path,
    veri_koku: Path,
    mevcut_hashler: list[int],
) -> tuple[Path, int] | None:
    try:
        with Image.open(kaynak_yol) as im:
            kirp = kare_kirp(ImageOps.exif_transpose(im), aday["bbox"], aday["orig_w"], aday["orig_h"])
        if kirp is None or not kalite_uygun_mu(kirp):
            return None
    except Exception:
        return None
    hedef = temiz_pil_kaydet(kirp, hedef_goreli, kok=veri_koku)
    h = bolme.dhash(hedef)
    if dhash_cakisma_var_mi(h, mevcut_hashler, esik=6):
        hedef.unlink(missing_ok=True)
        return None
    mevcut_hashler.append(h)
    return hedef, h


def _taco_bolme_doldur(
    adaylar: list[dict],
    indirilen: dict[int, Path],
    yasak_idler: set[int],
    hedef_adet: int,
    bolme_adi: str,
    sinif: str,
    veri_koku: Path,
    mevcut_hashler: list[int],
    kat_siniri: int = 0,
) -> tuple[list[dict], set[int]]:
    veri_koku = veri_koku.resolve()
    kayitlar: list[dict] = []
    secilen_idler: set[int] = set()
    kat_sayac: dict[str, int] = defaultdict(int)
    alt_kok = Path(bolme_adi) / ("goruntuler" if bolme_adi == BOLME_KILITLI_TEST else "")

    for aday in adaylar:
        if len(kayitlar) >= hedef_adet:
            break
        iid = aday["image_id"]
        ham_kat = aday["ham_kat"]
        if iid in yasak_idler or iid in secilen_idler or iid not in indirilen:
            continue
        if kat_siniri > 0 and kat_sayac[ham_kat] >= kat_siniri:
            continue
        hedef_goreli = alt_kok / sinif / f"{sinif}-tc{iid:04d}_1.jpg"
        sonuc = _kirp_ve_kaydet(aday, indirilen[iid], hedef_goreli, veri_koku, mevcut_hashler)
        if sonuc is None:
            continue
        hedef, h = sonuc
        secilen_idler.add(iid)
        kat_sayac[ham_kat] += 1
        kayitlar.append({
            "bolme": bolme_adi,
            "sinif": sinif,
            "taco_kategori": ham_kat,
            "image_id": iid,
            "dosya": hedef.relative_to(veri_koku).as_posix(),
            "kaynak_veri_seti": "TACO",
            "lisans": aday.get("lisans") or LISANS_CC_BY,
            "yazar": TACO_YAZAR,
            "kaynak_url": aday["flickr_url"],
            "dhash": f"{h:016x}",
        })
    return kayitlar, secilen_idler


def taco_hazirla(
    veri_koku: Path,
    mevcut_hashler: list[int],
    test_sinif_basi: int = 30,
    ek_egitim_sinif_basi: int = 80,
    ood_hedef: int = 60,
    ood_kategori_siniri: int = 8,
) -> list[dict]:
    veri_koku = veri_koku.resolve()
    onbellek = sfh.guvenli_yol_coz("_indirme_onbellek", kok=veri_koku)
    taco_img_dir = sfh.guvenli_yol_coz("taco_imgs", kok=onbellek)
    taco_img_dir.mkdir(parents=True, exist_ok=True)
    ann_yolu = sfh.guvenli_yol_coz("taco_annotations.json", kok=onbellek)
    if not ann_yolu.is_file():
        with ann_yolu.open("wb") as f:
            f.write(_http_get(TACO_ANNOTATIONS_URL, timeout=60))
    data = json.loads(ann_yolu.read_text(encoding="utf-8"))

    secili = _taco_adaylarini_topla(data, test_sinif_basi, ek_egitim_sinif_basi, ood_hedef)
    indirilen = _taco_kaynaklari_indir(secili, taco_img_dir)

    kayitlar: list[dict] = []
    kullanilan_idler: set[int] = set()

    for sinif in sfh.GECERLI_SINIFLAR:
        parca, idler = _taco_bolme_doldur(
            secili.get(sinif, []), indirilen, kullanilan_idler, test_sinif_basi,
            BOLME_KILITLI_TEST, sinif, veri_koku, mevcut_hashler,
        )
        kayitlar.extend(parca)
        kullanilan_idler.update(idler)

    for sinif in sfh.GECERLI_SINIFLAR:
        parca, idler = _taco_bolme_doldur(
            secili.get(sinif, []), indirilen, kullanilan_idler, ek_egitim_sinif_basi,
            BOLME_TACO_EGITIM, sinif, veri_koku, mevcut_hashler,
        )
        kayitlar.extend(parca)
        kullanilan_idler.update(idler)

    ood_parca, _ = _taco_bolme_doldur(
        secili.get(sfh.SINIF_OOD, []), indirilen, kullanilan_idler, ood_hedef,
        BOLME_OOD, sfh.SINIF_OOD, veri_koku, mevcut_hashler, kat_siniri=ood_kategori_siniri,
    )
    kayitlar.extend(ood_parca)
    return kayitlar


def atif_belgesi_metni(kayitlar: list[dict]) -> str:
    bolme_sayac: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    lisans_sayac: dict[str, int] = defaultdict(int)
    for k in kayitlar:
        bolme_sayac[k["bolme"]][k["sinif"]] += 1
        lisans_sayac[k["lisans"]] += 1

    satirlar = [
        "# Açık Lisanslı Veri Seti Kaynakları ve Atıf Tablosu",
        "",
        "Tüm görseller dağıtıma izin veren açık lisanslıdır (**MIT** ve **CC BY 4.0 / CC**; `ODbL`/`NC`/`SA` içermez).",
        "Kilitli test seti ile eğitim setleri arasında **0 `image_id` çakışması** ve **0 `dHash` yakın-kopya** doğrulanmıştır.",
        "",
        "## Özet Dağılım",
        "",
        "| Bölme | pet | cam | metal | kagit-karton | ood | Toplam |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for b in (BOLME_TRASHNET_EGITIM, BOLME_TACO_EGITIM, BOLME_KILITLI_TEST, BOLME_OOD, BOLME_TRASHNET_OOD):
        d = bolme_sayac.get(b, {})
        toplam = sum(d.values())
        if toplam:
            satirlar.append(
                f"| `{b}` | {d.get(sfh.SINIF_PET, 0)} | {d.get(sfh.SINIF_CAM, 0)} | "
                f"{d.get(sfh.SINIF_METAL, 0)} | {d.get(sfh.SINIF_KAGIT_KARTON, 0)} | "
                f"{d.get(sfh.SINIF_OOD, 0)} | **{toplam}** |"
            )

    satirlar += ["", "## Kullanılan Lisanslar", ""]
    for lis, adet in sorted(lisans_sayac.items(), key=lambda kv: -kv[1]):
        satirlar.append(f"- **{lis}:** {adet} görsel")

    satirlar += [
        "",
        "## Ana Kaynaklar",
        "",
        f"- **TrashNet ({LISANS_MIT}):** {TRASHNET_YAZAR} — {TRASHNET_URL}",
        f"- **TACO ({LISANS_CC_BY}):** {TACO_YAZAR} — https://github.com/pedropro/TACO",
        "",
        "## Kilitli Test Seti Tekil Görsel Atıfları",
        "",
        "| Dosya | Sınıf | TACO Alt Kategori | Lisans | Kaynak URL |",
        "|---|---|---|---|---|",
    ]
    for k in sorted((x for x in kayitlar if x["bolme"] == BOLME_KILITLI_TEST), key=lambda x: x["dosya"]):
        satirlar.append(
            f"| `{Path(k['dosya']).name}` | `{k['sinif']}` | {k.get('taco_kategori', '-')} | "
            f"{k['lisans']} | {k['kaynak_url']} |"
        )
    return "\n".join(satirlar) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="TrashNet (MIT) + TACO BBox (CC BY 4.0) veri hazırlayıcı.")
    ap.add_argument("--cikti", type=Path, default=Path("veri_seti"), help="Çıktı klasörü (çalışma dizini içinde)")
    ap.add_argument("--test-sinif-basi", type=int, default=30)
    ap.add_argument("--ek-egitim-sinif-basi", type=int, default=80)
    ap.add_argument("--ood-adet", type=int, default=60)
    ap.add_argument("--ood-kategori-siniri", type=int, default=8, help="OOD alt kategori başı üst sınır")
    a = ap.parse_args()

    veri_koku = sfh.guvenli_yol_coz(a.cikti)
    veri_koku.mkdir(parents=True, exist_ok=True)

    mevcut_hashler: list[int] = []
    kayitlar = trashnet_hazirla(veri_koku, mevcut_hashler)
    kayitlar.extend(
        taco_hazirla(
            veri_koku,
            mevcut_hashler,
            test_sinif_basi=a.test_sinif_basi,
            ek_egitim_sinif_basi=a.ek_egitim_sinif_basi,
            ood_hedef=a.ood_adet,
            ood_kategori_siniri=a.ood_kategori_siniri,
        )
    )

    siniflar_yolu = sfh.guvenli_yol_coz(Path(BOLME_KILITLI_TEST) / "siniflar.txt", kok=veri_koku)
    siniflar_yolu.parent.mkdir(parents=True, exist_ok=True)
    with siniflar_yolu.open("w", encoding="utf-8") as f:
        f.write("\n".join(sfh.GECERLI_SINIFLAR) + "\n")

    manifest_yolu = sfh.guvenli_yol_coz("manifest.json", kok=veri_koku)
    with manifest_yolu.open("w", encoding="utf-8") as f:
        json.dump(kayitlar, f, ensure_ascii=False, indent=2)

    atif_yolu = sfh.guvenli_yol_coz("LISANS_VE_ATIFLAR.md", kok=veri_koku)
    with atif_yolu.open("w", encoding="utf-8") as f:
        f.write(atif_belgesi_metni(kayitlar))

    print(f"Tamamlandı: {len(kayitlar)} temiz açık lisanslı görsel -> {veri_koku}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
