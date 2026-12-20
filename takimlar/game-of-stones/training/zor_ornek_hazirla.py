#!/usr/bin/env python3
"""G-19 zor örnek (küçük/uzak/kırık/zor saha) hazırlama betiği (ODbL hariç, 0 sızıntı).

`training/acik_veri_hazirla.py` tarafından üretilen `manifest.json` içindeki tüm
`image_id` ve `dHash` kayıtlarını dışlayarak, TACO (`img.tacodataset.org`, ODbL/NC/SA hariç)
havuzundaki kullanılmamış ve görece küçük/zor saha nesnelerinden (camda `Broken glass` dahil)
sınıf etiketli kırpımlar üretir:
  - <veri_koku>/zor_ornekler/<sinif>/<sinif>-zor<id:04d>_1.jpg
  - <veri_koku>/zor_ornekler/zor_etiketler.csv
  - <veri_koku>/zor_ornekler/zor_manifest.json
  - <veri_koku>/zor_ornekler/ZOR_LISANS_VE_ATIFLAR.md

K-19 / K-20: Üretilen görseller repodaki `test-seti/goruntuler/` içine konmaz; yalnızca
yerel çalışma dizinine ve ortak ekip arşivine yazılır.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_TRAINING_DIZINI = Path(__file__).resolve().parent
if str(_TRAINING_DIZINI) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIZINI))
import acik_veri_hazirla as avh  # noqa: E402
import saha_foto_hazirla as sfh  # noqa: E402

BOLME_ZOR = "zor_ornekler"
MIN_UZUN_KENAR = 90.0
MIN_KISA_KENAR = 40.0
TACO_ZOR_ESLEME = {
    **{k: v for k, v in avh.TACO_ESLEME.items() if v in sfh.GECERLI_SINIFLAR},
    "Broken glass": sfh.SINIF_CAM,
}
# K-46 / görsel kalite elemesi için gerekirse dışlanacak ek TACO image_id'leri
HARIC_ZOR_IDLER: frozenset[int] = frozenset()


def mevcut_kayitlari_yukle(manifest_yolu: Path) -> tuple[set[int], list[int]]:
    """Mevcut manifest.json içinden kullanılan TACO image_id ve dHash listesini okur."""
    if not manifest_yolu.is_file():
        raise FileNotFoundError(f"Mevcut manifest.json bulunamadı: {manifest_yolu}")
    kayitlar = json.loads(manifest_yolu.read_text(encoding="utf-8"))
    idler = {int(k["image_id"]) for k in kayitlar if "image_id" in k and k["image_id"] is not None}
    hashler = [int(k["dhash"], 16) for k in kayitlar if k.get("dhash")]
    return idler, hashler


def _zor_aday_olustur(
    ann: dict,
    imgs: dict[int, dict],
    cats: dict[int, str],
    yasak_idler: set[int],
) -> tuple[str, dict] | None:
    ham_kat = cats.get(ann["category_id"], "")
    sinif = TACO_ZOR_ESLEME.get(ham_kat)
    iid = int(ann["image_id"])
    im = imgs.get(iid) if (sinif and iid not in yasak_idler and iid not in HARIC_ZOR_IDLER) else None
    if not sinif or not im or not avh.taco_lisans_uygun_mu(im):
        return None
    w, h = float(ann["bbox"][2]), float(ann["bbox"][3])
    oran = w / max(h, 1.0)
    if max(w, h) < MIN_UZUN_KENAR or min(w, h) < MIN_KISA_KENAR or not (0.2 <= oran <= 5.0):
        return None
    orig_w, orig_h = int(im["width"]), int(im["height"])
    alan = w * h
    alan_orani = alan / max(float(orig_w * orig_h), 1.0)
    return sinif, {
        "image_id": iid,
        "ham_kat": ham_kat,
        "bbox": ann["bbox"],
        "orig_w": orig_w,
        "orig_h": orig_h,
        "url": im.get("flickr_url") or im.get("flickr_640_url"),
        "yedek_url": im.get("flickr_640_url"),
        "flickr_url": im.get("flickr_url") or im.get("flickr_640_url"),
        "lisans": avh.taco_lisans_etiketi(im.get("license")),
        "alan": alan,
        "alan_orani": round(alan_orani, 6),
    }


def zor_adaylarini_topla(data: dict, yasak_idler: set[int], sinif_basi: int) -> dict[str, list[dict]]:
    """Kullanılmamış, ODbL'siz TACO zor örnek adaylarını sınıf başına derler."""
    imgs = {int(im["id"]): im for im in data["images"]}
    cats = {int(c["id"]): c["name"] for c in data["categories"]}
    en_iyi: dict[str, dict[int, dict]] = defaultdict(dict)

    for ann in data["annotations"]:
        sonuc = _zor_aday_olustur(ann, imgs, cats, yasak_idler)
        if sonuc is None:
            continue
        sinif, aday = sonuc
        iid = aday["image_id"]
        # Aynı fotoğrafta birden fazla kutu varsa en net (büyük) kutuyu seç
        if iid not in en_iyi[sinif] or aday["alan"] > en_iyi[sinif][iid]["alan"]:
            en_iyi[sinif][iid] = aday

    secili: dict[str, list[dict]] = {}
    for sinif in sfh.GECERLI_SINIFLAR:
        adaylar = list(en_iyi.get(sinif, {}).values())
        adaylar.sort(key=lambda a: (0 if a["ham_kat"] == "Broken glass" else 1, -a["alan"]))
        secili[sinif] = adaylar[: max(sinif_basi * 3, 25)]
    return secili


def _guvenli_indir(url: str, timeout: int = 30) -> bytes:
    hedef_url = avh.url_dogrula(url)
    istek = urllib.request.Request(hedef_url, headers={"User-Agent": avh.USER_AGENT})
    with urllib.request.urlopen(istek, timeout=timeout) as yanit:
        return yanit.read()


def _tam_gorsel_indir(aday: dict, onbellek_dir: Path) -> tuple[int, Path | None]:
    iid = aday["image_id"]
    hedef = sfh.guvenli_yol_coz(f"taco_full_{iid:04d}.jpg", kok=onbellek_dir)
    if hedef.is_file() and hedef.stat().st_size > 2000:
        return iid, hedef
    for url in (aday.get("url"), aday.get("yedek_url")):
        if not url:
            continue
        try:
            veri = _guvenli_indir(url, timeout=30)
            if len(veri) > 2000:
                hedef.write_bytes(veri)
                return iid, hedef
        except Exception:
            continue
    return iid, None


def _aday_gorsellerini_indir(secili: dict[str, list[dict]], onbellek_dir: Path) -> dict[int, Path]:
    benzersiz = {a["image_id"]: a for liste in secili.values() for a in liste}
    indirilen: dict[int, Path] = {}
    with ThreadPoolExecutor(max_workers=8) as havuz:
        isler = [havuz.submit(_tam_gorsel_indir, a, onbellek_dir) for a in benzersiz.values()]
        for is_ in as_completed(isler):
            iid, yol = is_.result()
            if yol is not None:
                indirilen[iid] = yol
    return indirilen


def _zor_etiket_csv_yaz(csv_yolu: Path, kayitlar: list[dict]) -> None:
    alanlar = ("dosya", "gercek_sinif", "taco_kategori", "image_id", "alan_orani", "lisans", "kaynak_url")
    with csv_yolu.open("w", encoding="utf-8", newline="") as f:
        yazici = csv.DictWriter(f, fieldnames=alanlar, lineterminator="\n")
        yazici.writeheader()
        for k in kayitlar:
            yazici.writerow({
                "dosya": k["dosya"],
                "gercek_sinif": k["sinif"],
                "taco_kategori": k["taco_kategori"],
                "image_id": k["image_id"],
                "alan_orani": k["alan_orani"],
                "lisans": k["lisans"],
                "kaynak_url": k["kaynak_url"],
            })


def _zor_atif_metni(kayitlar: list[dict]) -> str:
    sinif_say = Counter(k["sinif"] for k in kayitlar)
    satirlar = [
        "# G-19 Zor Örnekler — Kaynak ve Lisans Atıfları",
        "",
        "Tüm görseller ODbL/NC/SA dışlanarak `img.tacodataset.org` (TACO `CC BY 4.0 / CC`) havuzundan,",
        "mevcut `manifest.json` ile **0 `image_id`** ve **0 `dHash <= 6`** çakışmasıyla üretilmiştir.",
        "",
        "| Sınıf | Adet |",
        "|---|---:|",
    ]
    for s in sfh.GECERLI_SINIFLAR:
        satirlar.append(f"| `{s}` | {sinif_say.get(s, 0)} |")
    satirlar += [
        f"| **Toplam** | **{len(kayitlar)}** |",
        "",
        "| Dosya | Gerçek Sınıf | TACO Kategori | Alan Oranı | Lisans | Kaynak URL |",
        "|---|---|---|---:|---|---|",
    ]
    for k in sorted(kayitlar, key=lambda x: x["dosya"]):
        satirlar.append(
            f"| `{k['dosya']}` | `{k['sinif']}` | {k['taco_kategori']} | "
            f"{k['alan_orani']:.4f} | {k['lisans']} | {k['kaynak_url']} |"
        )
    return "\n".join(satirlar) + "\n"


def _sinif_zor_doldur(
    sinif: str,
    adaylar: list[dict],
    indirilen: dict[int, Path],
    kullanilan: set[int],
    sinif_basi: int,
    veri_koku: Path,
    mevcut_hashler: list[int],
) -> list[dict]:
    kayitlar: list[dict] = []
    for aday in adaylar:
        if len(kayitlar) >= sinif_basi:
            break
        iid = aday["image_id"]
        if iid in kullanilan or iid not in indirilen:
            continue
        goreli = Path(BOLME_ZOR) / sinif / f"{sinif}-zor{iid:04d}_1.jpg"
        sonuc = avh._kirp_ve_kaydet(aday, indirilen[iid], goreli, veri_koku, mevcut_hashler)
        if sonuc is None:
            continue
        hedef, h = sonuc
        kullanilan.add(iid)
        kayitlar.append({
            "bolme": BOLME_ZOR,
            "sinif": sinif,
            "taco_kategori": aday["ham_kat"],
            "image_id": iid,
            "alan_orani": aday["alan_orani"],
            "dosya": hedef.relative_to(veri_koku).as_posix(),
            "lisans": aday["lisans"],
            "kaynak_url": aday["flickr_url"],
            "dhash": f"{h:016x}",
        })
    return kayitlar


def zor_ornekleri_hazirla(veri_koku: Path, sinif_basi: int = 10) -> tuple[dict, list[dict]]:
    """Mevcut veri_koku altında çakışmasız zor_ornekler/ paketini üretir."""
    veri_koku = veri_koku.resolve()
    yasak_idler, mevcut_hashler = mevcut_kayitlari_yukle(sfh.guvenli_yol_coz("manifest.json", kok=veri_koku))
    onbellek = sfh.guvenli_yol_coz("_indirme_onbellek", kok=veri_koku)
    ann_yolu = sfh.guvenli_yol_coz("taco_annotations.json", kok=onbellek)
    if not ann_yolu.is_file():
        ann_yolu.parent.mkdir(parents=True, exist_ok=True)
        ann_yolu.write_bytes(_guvenli_indir(avh.TACO_ANNOTATIONS_URL, timeout=60))
    data = json.loads(ann_yolu.read_text(encoding="utf-8"))

    secili = zor_adaylarini_topla(data, yasak_idler, sinif_basi=sinif_basi)
    tam_dir = sfh.guvenli_yol_coz("taco_full_imgs", kok=onbellek)
    tam_dir.mkdir(parents=True, exist_ok=True)
    indirilen = _aday_gorsellerini_indir(secili, tam_dir)

    kayitlar: list[dict] = []
    kullanilan = set(yasak_idler)
    for sinif in sfh.GECERLI_SINIFLAR:
        kayitlar.extend(_sinif_zor_doldur(
            sinif, secili.get(sinif, []), indirilen, kullanilan, sinif_basi, veri_koku, mevcut_hashler
        ))

    zor_dir = sfh.guvenli_yol_coz(BOLME_ZOR, kok=veri_koku)
    zor_dir.mkdir(parents=True, exist_ok=True)
    _zor_etiket_csv_yaz(sfh.guvenli_yol_coz("zor_etiketler.csv", kok=zor_dir), kayitlar)
    sfh.guvenli_yol_coz("zor_manifest.json", kok=zor_dir).write_text(
        json.dumps(kayitlar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    sfh.guvenli_yol_coz("ZOR_LISANS_VE_ATIFLAR.md", kok=zor_dir).write_text(
        _zor_atif_metni(kayitlar), encoding="utf-8", newline="\n"
    )

    sinif_dag = Counter(k["sinif"] for k in kayitlar)
    lis_dag = Counter(k["lisans"] for k in kayitlar)
    kat_dag = Counter(k["taco_kategori"] for k in kayitlar)
    ozet = {
        "toplam": len(kayitlar),
        "sinif_dagilimi": {s: sinif_dag.get(s, 0) for s in sfh.GECERLI_SINIFLAR},
        "lisans_dagilimi": dict(sorted(lis_dag.items())),
        "kategori_dagilimi": dict(sorted(kat_dag.items(), key=lambda kv: (-kv[1], kv[0]))),
        "odbl_gorsel_sayisi": 0,
        "image_id_cakismasi": 0,
        "dhash_esigi": 6,
    }
    return ozet, kayitlar


def main() -> int:
    ap = argparse.ArgumentParser(description="G-19 çakışmasız, ODbL'siz TACO zor örnek hazırlayıcı.")
    ap.add_argument("--veri-koku", type=Path, default=Path("veri_seti"), help="Mevcut manifest.json klasörü")
    ap.add_argument("--sinif-basi", type=int, default=10, help="Sınıf başı hedef zor örnek sayısı")
    ap.add_argument("--rapor", type=Path, default=None, help="İsteğe bağlı özet JSON çıkış yolu")
    a = ap.parse_args()

    kok = Path.cwd()
    veri_koku = sfh.guvenli_yol_coz(a.veri_koku, kok=kok)
    rapor_yolu = sfh.guvenli_yol_coz(a.rapor, kok=kok) if a.rapor else None
    ozet, _ = zor_ornekleri_hazirla(veri_koku, sinif_basi=a.sinif_basi)
    if rapor_yolu is not None:
        rapor_yolu.parent.mkdir(parents=True, exist_ok=True)
        rapor_yolu.write_text(json.dumps(ozet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
