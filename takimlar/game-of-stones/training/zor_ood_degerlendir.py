#!/usr/bin/env python3
"""G-34 / K-19 zor örnek ve 4 sınıf dışı (OOD) değerlendirme aracı.

`model/model.onnx` (isteğe bağlı olarak TIDL `model/artifacts/` ile) ve `model/esik.json`
kullanarak:
  - G-19 zor örnekleri (`zor_ornekler/`, sınıf bazlı + TACO kategori bazlı + 2'li DOA/mavi kutu
    kararı + enerji reddi / seçici doğruluk),
  - 4 sınıf dışı OOD setlerini (`ood_seti/`, `trashnet_ood/`, red oranı + yanlış DOA kabul
    oranı + ID-vs-OOD AUROC + TACO OOD kategori dökümü)
ölçer; makine-okunur JSON ve README'ye hazır Türkçe Markdown rapor üretir.

K-19 / K-20: Ham görseller repoya konmaz; yalnızca yerel çalışma dizininden okunur.
Komut satırı yolları çalışma dizini içinde olmalıdır (S8707).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_TRAINING_DIZINI = Path(__file__).resolve().parent
_TAKIM_DIZINI = _TRAINING_DIZINI.parent
for _yol in (str(_TAKIM_DIZINI / "src"), str(_TRAINING_DIZINI)):
    if _yol not in sys.path:
        sys.path.insert(0, _yol)

import kalibre  # noqa: E402
import karar  # noqa: E402
import onisleme  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SAGLAYICI_CPU = "CPUExecutionProvider"
SAGLAYICI_TIDL = "TIDLExecutionProvider"
BILINMEYEN_KATEGORI = "bilinmiyor"

K_DOGRULUK = "dogruluk"
K_RED_ORANI = "red_orani"
K_KABUL_DOGRULUK = "kabul_dogruluk"
K_ENERJI_ORT = "enerji_ortalama"
K_KATEGORI_BAZLI = "kategori_bazli"
K_YANLIS_DOA = "yanlis_doa_kabul_orani"
K_YANLIS_MAVI = "yanlis_mavi_kabul_orani"
K_TACO_KATEGORI = "taco_kategori"


def guvenli_yol_coz(yol: Path | str, kok: Path | None = None) -> Path:
    """CLI yolunu çalışma kökü içinde kanonikleştirir (path traversal engeli)."""
    taban = os.path.realpath(str(kok if kok is not None else Path.cwd()))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def _opsiyonel_yol(yol: Path | None, kok: Path) -> Path | None:
    return guvenli_yol_coz(yol, kok) if yol is not None else None


def siniflari_oku(siniflar_yolu: Path) -> list[str]:
    if not siniflar_yolu.is_file():
        raise FileNotFoundError(f"siniflar.txt bulunamadı: {siniflar_yolu}")
    siniflar = [s.strip() for s in siniflar_yolu.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(siniflar) < 2:
        raise ValueError("siniflar.txt en az 2 sınıf içermelidir")
    return siniflar


def _oturum_ac(model_yolu: Path, artifacts: Path | None, tidl_zorunlu: bool):
    import onnxruntime as ort

    mevcut = ort.get_available_providers()
    tidl_istendi = artifacts is not None and artifacts.is_dir()
    if tidl_istendi and SAGLAYICI_TIDL in mevcut:
        oturum = ort.InferenceSession(
            str(model_yolu),
            providers=[SAGLAYICI_TIDL, SAGLAYICI_CPU],
            provider_options=[{"artifacts_folder": str(artifacts), "debug_level": 0}, {}],
        )
        etkin = oturum.get_providers()[0]
        if tidl_zorunlu and etkin != SAGLAYICI_TIDL:
            raise RuntimeError(f"TIDLExecutionProvider etkinleşmedi (etkin: {etkin})")
        return oturum, etkin
    if tidl_zorunlu:
        raise RuntimeError(f"TIDL kullanılamıyor (sağlayıcılar: {mevcut}, artifacts: {artifacts})")
    oturum = ort.InferenceSession(str(model_yolu), providers=[SAGLAYICI_CPU])
    return oturum, oturum.get_providers()[0]


def _cikarim_yap(oturum, dosyalar: list[Path]) -> np.ndarray:
    girdi_adi = oturum.get_inputs()[0].name
    cikislar = []
    for yol in dosyalar:
        x = onisleme.yukle(yol)
        cikislar.append(np.asarray(oturum.run(None, {girdi_adi: x})[0], dtype=np.float64).reshape(-1))
    return np.stack(cikislar, axis=0)


def zor_etiketleri_yukle(csv_yolu: Path | None) -> dict[str, dict[str, str]]:
    """zor_etiketler.csv içinden dosya adı -> üstveri eşlemesini okur."""
    if csv_yolu is None or not csv_yolu.is_file():
        return {}
    sonuc: dict[str, dict[str, str]] = {}
    with csv_yolu.open("r", encoding="utf-8", newline="") as f:
        for satir in csv.DictReader(f):
            ad = Path(satir.get("dosya", "")).name
            if ad:
                sonuc[ad] = dict(satir)
    return sonuc


def manifest_ood_kategorileri_yukle(manifest_yolu: Path | None) -> dict[str, str]:
    """manifest.json içinden dosya adı -> TACO kategori eşlemesini okur."""
    if manifest_yolu is None or not manifest_yolu.is_file():
        return {}
    kayitlar = json.loads(manifest_yolu.read_text(encoding="utf-8"))
    esleme: dict[str, str] = {}
    for k in kayitlar:
        ad = Path(str(k.get("dosya", ""))).name
        kat = k.get(K_TACO_KATEGORI)
        if ad and kat:
            esleme[ad] = str(kat)
    return esleme


def _makro_f1(gercek: np.ndarray, tahmin: np.ndarray, sinif_sayisi: int) -> float:
    f1ler: list[float] = []
    for i in range(sinif_sayisi):
        tp = int(np.sum((gercek == i) & (tahmin == i)))
        fp = int(np.sum((gercek != i) & (tahmin == i)))
        fn = int(np.sum((gercek == i) & (tahmin != i)))
        if tp + fn > 0:
            payda = 2 * tp + fp + fn
            f1ler.append((2.0 * tp / payda) if payda > 0 else 0.0)
    return float(np.mean(f1ler)) if f1ler else 0.0


def _doa_eslesme(sinif_adi: str) -> str:
    return karar.KARAR_DOA if sinif_adi in karar.DOA_SINIFLARI else karar.KARAR_MAVI


def _enerji_ozeti(enerjiler: np.ndarray) -> dict[str, float]:
    e = np.asarray(enerjiler, dtype=np.float64)
    return {
        "ortalama": round(float(np.mean(e)), 4),
        "medyan": round(float(np.median(e)), 4),
        "p90": round(float(np.percentile(e, 90)), 4),
    }


def _zor_kategori_ozetle(
    dosya_adlari: list[str],
    dogru: np.ndarray,
    red: np.ndarray,
    etiket_bilgi: dict[str, dict[str, str]],
) -> dict[str, dict[str, object]]:
    gruplar: dict[str, list[int]] = defaultdict(list)
    for i, ad in enumerate(dosya_adlari):
        kat = etiket_bilgi.get(ad, {}).get(K_TACO_KATEGORI, BILINMEYEN_KATEGORI)
        gruplar[kat].append(i)

    ozet: dict[str, dict[str, object]] = {}
    for kat, idxler in sorted(gruplar.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ind = np.asarray(idxler, dtype=int)
        alanlar = [
            float(etiket_bilgi[dosya_adlari[i]]["alan_orani"])
            for i in idxler
            if dosya_adlari[i] in etiket_bilgi and etiket_bilgi[dosya_adlari[i]].get("alan_orani")
        ]
        kabul_ind = ind[~red[ind]]
        ozet[kat] = {
            "adet": len(idxler),
            K_DOGRULUK: round(float(np.mean(dogru[ind])), 4),
            K_RED_ORANI: round(float(np.mean(red[ind])), 4),
            K_KABUL_DOGRULUK: round(float(np.mean(dogru[kabul_ind])), 4) if len(kabul_ind) else None,
            "ort_alan_orani": round(float(np.mean(alanlar)), 4) if alanlar else None,
        }
    return ozet


def _karisiklik_matrisi(gercek: np.ndarray, tahmin: np.ndarray, n_sinif: int) -> list[list[int]]:
    matris = np.zeros((n_sinif, n_sinif), dtype=int)
    for g, t in zip(gercek, tahmin):
        matris[int(g), int(t)] += 1
    return matris.tolist()


def _sinif_bazli_ozetle(
    y: np.ndarray,
    dogru: np.ndarray,
    red: np.ndarray,
    enerjiler: np.ndarray,
    siniflar: list[str],
) -> dict[str, dict[str, object]]:
    kabul = ~red
    sinif_bazli: dict[str, dict[str, object]] = {}
    for idx, ad in enumerate(siniflar):
        m = y == idx
        km = m & kabul
        var = bool(np.any(m))
        sinif_bazli[ad] = {
            "adet": int(np.sum(m)),
            K_DOGRULUK: round(float(np.mean(dogru[m])), 4) if var else 0.0,
            K_RED_ORANI: round(float(np.mean(red[m])), 4) if var else 0.0,
            K_KABUL_DOGRULUK: round(float(np.mean(dogru[km])), 4) if np.any(km) else None,
            K_ENERJI_ORT: round(float(np.mean(enerjiler[m])), 4) if var else None,
        }
    return sinif_bazli


def _yuvarla_veya_yok(deger: float | None) -> float | None:
    return round(float(deger), 4) if deger is not None else None


def _maskeli_ortalama(degerler: np.ndarray, maske: np.ndarray) -> float | None:
    return round(float(np.mean(degerler[maske])), 4) if np.any(maske) else None


def zor_ornekleri_analiz_et(
    logitler: np.ndarray,
    gercek: np.ndarray,
    dosya_adlari: list[str],
    siniflar: list[str],
    esik_ayar: dict,
    etiket_bilgi: dict[str, dict[str, str]] | None = None,
    ref_val_enerji: np.ndarray | None = None,
) -> dict[str, object]:
    """Zor örnek logitlerinden doğruluk, DOA, red, sınıf ve kategori dökümü üretir."""
    sicaklik = float(esik_ayar["T"])
    esik = None if esik_ayar.get("esik") is None else float(esik_ayar["esik"])
    y = np.asarray(gercek, dtype=int)
    tahmin = np.argmax(logitler, axis=1)
    dogru = tahmin == y
    enerjiler = karar.enerji(logitler, sicaklik)
    red = np.zeros(len(y), dtype=bool) if esik is None else (enerjiler > esik)
    kabul = ~red

    gercek_doa = np.array([_doa_eslesme(siniflar[i]) for i in y])
    tahmin_doa = np.array([_doa_eslesme(siniflar[i]) for i in tahmin])
    doa_dogru = gercek_doa == tahmin_doa

    n_sinif = len(siniflar)
    hata_auroc = kalibre.auroc_hesapla(enerjiler[dogru], enerjiler[~dogru])
    val_kiyas_auroc = (
        kalibre.auroc_hesapla(ref_val_enerji, enerjiler) if ref_val_enerji is not None else None
    )
    e_ozet = _enerji_ozeti(enerjiler)
    e_ozet["dogru_ortalama"] = _maskeli_ortalama(enerjiler, dogru)
    e_ozet["hatali_ortalama"] = _maskeli_ortalama(enerjiler, ~dogru)

    return {
        "ornek_sayisi": int(len(y)),
        K_DOGRULUK: round(float(np.mean(dogru)), 4),
        "makro_f1": round(_makro_f1(y, tahmin, n_sinif), 4),
        "doa_3lu_dogruluk": round(float(np.mean(doa_dogru)), 4),
        "emin_degilim_orani": round(float(np.mean(red)), 4),
        "kabul_sayisi": int(np.sum(kabul)),
        "red_sayisi": int(np.sum(red)),
        "kabul_edilenlerde_dogruluk": _maskeli_ortalama(dogru, kabul) or 0.0,
        "kabul_edilenlerde_doa_dogruluk": _maskeli_ortalama(doa_dogru, kabul) or 0.0,
        "hata_ayirma_auroc": _yuvarla_veya_yok(hata_auroc),
        "val_vs_zor_enerji_auroc": _yuvarla_veya_yok(val_kiyas_auroc),
        "enerji_ozeti": e_ozet,
        "sinif_bazli": _sinif_bazli_ozetle(y, dogru, red, enerjiler, siniflar),
        K_KATEGORI_BAZLI: _zor_kategori_ozetle(dosya_adlari, dogru, red, etiket_bilgi or {}),
        "karisiklik_matrisi": _karisiklik_matrisi(y, tahmin, n_sinif),
    }


def _ood_kategori_ozetle(
    dosya_adlari: list[str],
    tahmin_sinif: list[str],
    red: np.ndarray,
    enerjiler: np.ndarray,
    kat_esleme: dict[str, str],
) -> dict[str, dict[str, object]]:
    gruplar: dict[str, list[int]] = defaultdict(list)
    for i, ad in enumerate(dosya_adlari):
        gruplar[kat_esleme.get(ad, BILINMEYEN_KATEGORI)].append(i)

    ozet: dict[str, dict[str, object]] = {}
    for kat, idxler in sorted(gruplar.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        ind = np.asarray(idxler, dtype=int)
        kabul_tahmin = [tahmin_sinif[i] for i in idxler if not red[i]]
        yanlis_doa = sum(1 for s in kabul_tahmin if s in karar.DOA_SINIFLARI)
        en_sik = Counter(kabul_tahmin).most_common(1)[0][0] if kabul_tahmin else None
        ozet[kat] = {
            "adet": len(idxler),
            K_RED_ORANI: round(float(np.mean(red[ind])), 4),
            K_YANLIS_DOA: round(yanlis_doa / len(idxler), 4),
            "en_sik_kabul_tahmini": en_sik,
            K_ENERJI_ORT: round(float(np.mean(enerjiler[ind])), 4),
        }
    return ozet


def ood_grubu_analiz_et(
    logitler: np.ndarray,
    dosya_adlari: list[str],
    siniflar: list[str],
    esik_ayar: dict,
    ref_val_enerji: np.ndarray | None = None,
    kat_esleme: dict[str, str] | None = None,
) -> tuple[dict[str, object], np.ndarray, np.ndarray, list[str]]:
    """Tek bir OOD grubu için red oranı, yanlış DOA kabul oranı ve kategori dökümü üretir."""
    sicaklik = float(esik_ayar["T"])
    esik = None if esik_ayar.get("esik") is None else float(esik_ayar["esik"])
    tahmin_idx = np.argmax(logitler, axis=1)
    tahmin_sinif = [siniflar[int(i)] for i in tahmin_idx]
    enerjiler = karar.enerji(logitler, sicaklik)
    red = np.zeros(len(tahmin_idx), dtype=bool) if esik is None else (enerjiler > esik)
    kabul = ~red

    kabul_siniflar = [tahmin_sinif[i] for i in range(len(tahmin_sinif)) if kabul[i]]
    yanlis_doa = sum(1 for s in kabul_siniflar if s in karar.DOA_SINIFLARI)
    yanlis_mavi = sum(1 for s in kabul_siniflar if s not in karar.DOA_SINIFLARI)
    auroc = kalibre.auroc_hesapla(ref_val_enerji, enerjiler) if ref_val_enerji is not None else None

    sonuc: dict[str, object] = {
        "ornek_sayisi": len(dosya_adlari),
        "red_sayisi": int(np.sum(red)),
        "kabul_sayisi": int(np.sum(kabul)),
        K_RED_ORANI: round(float(np.mean(red)), 4),
        K_YANLIS_DOA: round(yanlis_doa / len(dosya_adlari), 4),
        K_YANLIS_MAVI: round(yanlis_mavi / len(dosya_adlari), 4),
        "auroc_id_vs_ood": round(auroc, 4) if auroc is not None else None,
        "enerji_ozeti": _enerji_ozeti(enerjiler),
        "kabul_edilen_sinif_dagilimi": dict(sorted(Counter(kabul_siniflar).items())),
    }
    if kat_esleme and any(ad in kat_esleme for ad in dosya_adlari):
        sonuc[K_KATEGORI_BAZLI] = _ood_kategori_ozetle(
            dosya_adlari, tahmin_sinif, red, enerjiler, kat_esleme
        )
    return sonuc, enerjiler, red, tahmin_sinif


def _zor_dosyalari_topla(zor_dizin: Path, siniflar: list[str]) -> tuple[list[Path], np.ndarray]:
    dosyalar: list[Path] = []
    gercek: list[int] = []
    for idx, sinif in enumerate(siniflar):
        klasor = zor_dizin / sinif
        if not klasor.is_dir():
            continue
        for yol in sorted(klasor.rglob("*")):
            if yol.is_file() and yol.suffix.lower() in UZANTILAR:
                dosyalar.append(yol)
                gercek.append(idx)
    if not dosyalar:
        raise ValueError(f"Zor örnek dizininde görüntü bulunamadı: {zor_dizin}")
    return dosyalar, np.asarray(gercek, dtype=int)


def _ood_dosyalari_topla(ood_dizin: Path) -> list[Path]:
    dosyalar = [
        yol
        for yol in sorted(ood_dizin.rglob("*"))
        if yol.is_file() and yol.suffix.lower() in UZANTILAR
    ]
    if not dosyalar:
        raise ValueError(f"OOD dizininde görüntü bulunamadı: {ood_dizin}")
    return dosyalar


def _yuzde(deger: float | None) -> str:
    return "-" if deger is None else f"%{deger * 100:.2f}"


def _md_zor_bolumu(zor: dict) -> list[str]:
    satirlar = [
        f"## 1. Zor Örnekler (`n = {zor['ornek_sayisi']}`, TACO kırık/küçük/uzak saha nesneleri)",
        "",
        "| Metrik | Değer |",
        "|---|---:|",
        f"| 4-Sınıf Top-1 Doğruluk (tümü) | **{_yuzde(zor[K_DOGRULUK])}** |",
        f"| 4-Sınıf Makro-F1 (tümü) | **{_yuzde(zor['makro_f1'])}** |",
        # Issue #42 inceleme notu: eşiksiz ölçüm yalnız DOA vs. mavi kutu (2'li) karşılaştırır;
        # JSON anahtarı (`doa_3lu_dogruluk`) geriye dönük uyumluluk için korunmuştur.
        f"| DOA / Mavi Kutu Karar Doğruluğu (2'li, eşiksiz) | **{_yuzde(zor['doa_3lu_dogruluk'])}** |",
        f"| \"Emin değilim\" Red Oranı | {_yuzde(zor['emin_degilim_orani'])} ({zor['red_sayisi']}/{zor['ornek_sayisi']}) |",
        f"| Kabul Edilenlerde 4-Sınıf Doğruluk | **{_yuzde(zor['kabul_edilenlerde_dogruluk'])}** ({zor['kabul_sayisi']}/{zor['ornek_sayisi']}) |",
        f"| Kabul Edilenlerde DOA Doğruluğu | **{_yuzde(zor['kabul_edilenlerde_doa_dogruluk'])}** |",
        f"| Hata Ayırma AUROC (Enerji) | `{zor['hata_ayirma_auroc']}` |",
        "",
        "### Sınıf Bazlı Zor Örnek Dökümü",
        "",
        "| Sınıf | Adet | Doğruluk | Red Oranı | Kabul Doğruluğu | Ort. Enerji |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sinif, d in zor["sinif_bazli"].items():
        satirlar.append(
            f"| `{sinif}` | {d['adet']} | {_yuzde(d[K_DOGRULUK])} | "
            f"{_yuzde(d[K_RED_ORANI])} | {_yuzde(d[K_KABUL_DOGRULUK])} | {d[K_ENERJI_ORT]} |"
        )
    katlar = zor.get(K_KATEGORI_BAZLI)
    if katlar:
        satirlar.extend([
            "",
            "### TACO Kategori Bazlı Zor Örnek Dökümü",
            "",
            "| TACO Kategorisi | Adet | Doğruluk | Red Oranı | Kabul Doğruluğu |",
            "|---|---:|---:|---:|---:|",
        ])
        for kat, d in katlar.items():
            satirlar.append(
                f"| {kat} | {d['adet']} | {_yuzde(d[K_DOGRULUK])} | "
                f"{_yuzde(d[K_RED_ORANI])} | {_yuzde(d[K_KABUL_DOGRULUK])} |"
            )
    satirlar.append("")
    return satirlar


def _md_ood_kategori_tablosu(g_ad: str, katlar: dict) -> list[str]:
    satirlar = [
        "",
        f"### TACO Saf OOD Kategori Dökümü (`{g_ad}`)",
        "",
        "| OOD Kategorisi | Adet | Red Oranı | Yanlış DOA Kabulü | En Sık Kabul Tahmini | Ort. Enerji |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for kat, kd in katlar.items():
        en_sik = f"`{kd['en_sik_kabul_tahmini']}`" if kd["en_sik_kabul_tahmini"] else "-"
        satirlar.append(
            f"| {kat} | {kd['adet']} | {_yuzde(kd[K_RED_ORANI])} | "
            f"{_yuzde(kd[K_YANLIS_DOA])} | {en_sik} | {kd[K_ENERJI_ORT]} |"
        )
    return satirlar


def _md_ood_bolumu(ood: dict) -> list[str]:
    satirlar = [
        f"## 2. 4 Sınıf Dışı (OOD) Değerlendirme (`n = {ood['toplam_ornek']}`)",
        "",
        "| Grup | Adet | Red Oranı (`emin değilim`) | Yanlış DOA Kabulü | Yanlış Mavi Kutu | ID vs. OOD AUROC | Ort. Enerji |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g_ad, d in ood["gruplar"].items():
        satirlar.append(
            f"| `{g_ad}` | {d['ornek_sayisi']} | **{_yuzde(d[K_RED_ORANI])}** | "
            f"{_yuzde(d[K_YANLIS_DOA])} | {_yuzde(d[K_YANLIS_MAVI])} | "
            f"`{d['auroc_id_vs_ood']}` | {d['enerji_ozeti']['ortalama']} |"
        )
    satirlar.append(
        f"| **Birleşik OOD** | **{ood['toplam_ornek']}** | **{_yuzde(ood['birlesik_red_orani'])}** | "
        f"**{_yuzde(ood['birlesik_yanlis_doa_kabul_orani'])}** | {_yuzde(ood['birlesik_yanlis_mavi_kabul_orani'])} | "
        f"**`{ood['birlesik_auroc']}`** | {ood['birlesik_enerji_ozeti']['ortalama']} |"
    )
    for g_ad, d in ood["gruplar"].items():
        katlar = d.get(K_KATEGORI_BAZLI)
        if katlar:
            satirlar.extend(_md_ood_kategori_tablosu(g_ad, katlar))
    satirlar.append("")
    return satirlar


def markdown_rapor_olustur(rapor: dict[str, object]) -> str:
    """JSON rapordan README/DOK kullanımına hazır Türkçe Markdown özeti üretir."""
    satirlar = [
        "# Zor Örnek ve OOD Değerlendirme Raporu (`G-34` / `K-19`)",
        "",
        f"- **Sağlayıcı:** `{rapor['saglayici']}` | **Sıcaklık (`T`):** `{rapor['sicaklik_T']}` | **Enerji Eşiği:** `{rapor['enerji_esigi']}`",
        f"- **Referans `val` enerji eşlemesi:** `{rapor['val_referans_kaynagi']}`",
        "- **Not (`K-19` / `K-25`):** Tüm zor örnek ve OOD görselleri `test-seti/goruntuler/` dışındadır. "
        "Uzaktan/kendi O1 kartında `#31` sonrası nihai TIDL `esik.json` ile aynı betik yeniden çalıştırılarak "
        "son kart metrikleri güncellenebilir.",
        "",
    ]
    zor = rapor.get("zor_ornekler")
    if isinstance(zor, dict):
        satirlar.extend(_md_zor_bolumu(zor))
    ood = rapor.get("ood_degerlendirme")
    if isinstance(ood, dict):
        satirlar.extend(_md_ood_bolumu(ood))
    return "\n".join(satirlar) + "\n"


def _arguman_ayristirici() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Zor örnek ve OOD değerlendirme betiği (G-34 / K-19).")
    ap.add_argument("--model", type=Path, default=Path("model/model.onnx"))
    ap.add_argument("--artifacts", type=Path, default=None, help="İsteğe bağlı TIDL artifacts klasörü")
    ap.add_argument("--tidl-zorunlu", action="store_true", help="TIDL kullanılamazsa hata ver")
    ap.add_argument("--esik", type=Path, default=Path("model/esik.json"))
    ap.add_argument("--siniflar", type=Path, default=Path("test-seti/siniflar.txt"))
    ap.add_argument("--zor-dizin", type=Path, default=None, help="zor_ornekler/ kök dizini")
    ap.add_argument("--ood-dizinleri", type=Path, nargs="*", default=[], help="OOD klasörleri")
    ap.add_argument("--manifest", type=Path, default=None, help="OOD kategori dökümü için manifest.json")
    ap.add_argument("--val-logitler", type=Path, default=None, help="ID vs OOD AUROC için val .npz yolu")
    ap.add_argument("--bolme-raporu", type=Path, default=None, help="val .npz K-12 denetimi için bolme_raporu.json")
    ap.add_argument("--cikti-json", type=Path, default=Path("docs/zor_ood_raporu.json"))
    ap.add_argument("--cikti-md", type=Path, default=Path("docs/zor_ood_raporu.md"))
    return ap


def _ood_bolumunu_calistir(
    oturum,
    ood_dizinleri: list[Path],
    siniflar: list[str],
    esik_ayar: dict,
    ref_val_enerji: np.ndarray | None,
    kat_esleme: dict[str, str],
) -> dict[str, object] | None:
    if not ood_dizinleri:
        return None
    gruplar: dict[str, dict[str, object]] = {}
    tum_enerji: list[np.ndarray] = []
    tum_red: list[np.ndarray] = []
    tum_tahmin: list[str] = []

    for ood_dizin in ood_dizinleri:
        dosyalar = _ood_dosyalari_topla(ood_dizin)
        logitler = _cikarim_yap(oturum, dosyalar)
        adlar = [p.name for p in dosyalar]
        grup_sonuc, enerji, red, tahmin_sinif = ood_grubu_analiz_et(
            logitler, adlar, siniflar, esik_ayar, ref_val_enerji, kat_esleme
        )
        gruplar[ood_dizin.name] = grup_sonuc
        tum_enerji.append(enerji)
        tum_red.append(red)
        tum_tahmin.extend(tahmin_sinif)

    birlesik_e = np.concatenate(tum_enerji)
    birlesik_red = np.concatenate(tum_red)
    kabul_tahmin = [tum_tahmin[i] for i in range(len(tum_tahmin)) if not birlesik_red[i]]
    yanlis_doa = sum(1 for s in kabul_tahmin if s in karar.DOA_SINIFLARI)
    yanlis_mavi = sum(1 for s in kabul_tahmin if s not in karar.DOA_SINIFLARI)
    birlesik_auroc = (
        kalibre.auroc_hesapla(ref_val_enerji, birlesik_e) if ref_val_enerji is not None else None
    )
    return {
        "toplam_ornek": int(len(birlesik_e)),
        "birlesik_red_orani": round(float(np.mean(birlesik_red)), 4),
        "birlesik_yanlis_doa_kabul_orani": round(yanlis_doa / len(birlesik_e), 4),
        "birlesik_yanlis_mavi_kabul_orani": round(yanlis_mavi / len(birlesik_e), 4),
        "birlesik_auroc": round(birlesik_auroc, 4) if birlesik_auroc is not None else None,
        "birlesik_enerji_ozeti": _enerji_ozeti(birlesik_e),
        "gruplar": gruplar,
    }


def main() -> int:
    a = _arguman_ayristirici().parse_args()
    kok = Path.cwd()
    model_yolu = guvenli_yol_coz(a.model, kok)
    artifacts = _opsiyonel_yol(a.artifacts, kok)
    esik_yolu = guvenli_yol_coz(a.esik, kok)
    siniflar_yolu = guvenli_yol_coz(a.siniflar, kok)
    zor_dizin = _opsiyonel_yol(a.zor_dizin, kok)
    ood_dizinleri = [guvenli_yol_coz(d, kok) for d in a.ood_dizinleri]
    manifest_yolu = _opsiyonel_yol(a.manifest, kok)
    val_logit_yolu = _opsiyonel_yol(a.val_logitler, kok)
    bolme_yolu = _opsiyonel_yol(a.bolme_raporu, kok)
    cikti_json = guvenli_yol_coz(a.cikti_json, kok)
    cikti_md = _opsiyonel_yol(a.cikti_md, kok)

    if zor_dizin is None and not ood_dizinleri:
        raise ValueError("En az bir --zor-dizin veya --ood-dizinleri verilmelidir")

    siniflar = siniflari_oku(siniflar_yolu)
    ayar = karar.esik_yukle(esik_yolu)
    sicaklik = float(ayar["T"])
    esik = None if ayar["esik"] is None else float(ayar["esik"])

    ref_val_enerji: np.ndarray | None = None
    val_kaynak = "yok"
    if val_logit_yolu is not None:
        val_logitler, _, _, val_kaynak = kalibre._npz_logit_yukle(val_logit_yolu, bolme_yolu)
        ref_val_enerji = karar.enerji(val_logitler, sicaklik)

    oturum, saglayici = _oturum_ac(model_yolu, artifacts, a.tidl_zorunlu)

    zor_sonuc: dict[str, object] | None = None
    if zor_dizin is not None:
        zor_dosyalar, zor_gercek = _zor_dosyalari_topla(zor_dizin, siniflar)
        zor_logitler = _cikarim_yap(oturum, zor_dosyalar)
        etiket_bilgi = zor_etiketleri_yukle(zor_dizin / "zor_etiketler.csv")
        zor_sonuc = zor_ornekleri_analiz_et(
            zor_logitler,
            zor_gercek,
            [p.name for p in zor_dosyalar],
            siniflar,
            ayar,
            etiket_bilgi=etiket_bilgi,
            ref_val_enerji=ref_val_enerji,
        )

    kat_esleme = manifest_ood_kategorileri_yukle(manifest_yolu)
    ood_sonuc = _ood_bolumunu_calistir(
        oturum, ood_dizinleri, siniflar, ayar, ref_val_enerji, kat_esleme
    )

    rapor: dict[str, object] = {
        "gorev": "G-34",
        "saglayici": saglayici,
        "sicaklik_T": round(sicaklik, 6),
        "enerji_esigi": round(esik, 6) if esik is not None else None,
        "val_referans_kaynagi": val_kaynak,
        "k19_test_seti_disinda": True,
        "zor_ornekler": zor_sonuc,
        "ood_degerlendirme": ood_sonuc,
    }
    cikti_json.parent.mkdir(parents=True, exist_ok=True)
    cikti_json.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    if cikti_md is not None:
        cikti_md.parent.mkdir(parents=True, exist_ok=True)
        cikti_md.write_text(markdown_rapor_olustur(rapor), encoding="utf-8", newline="\n")

    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as hata:
        print(f"HATA: {type(hata).__name__}: {hata}", file=sys.stderr)
        sys.exit(1)
