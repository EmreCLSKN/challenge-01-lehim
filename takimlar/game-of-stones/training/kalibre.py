#!/usr/bin/env python3
"""Sıcaklık ölçekleme (T), enerji eşiği ve risk-kapsam kalibrasyon aracı (G-27 / G-34).

K-12 sözleşmesine sıkı biçimde uyar:
  - Sıcaklık T > 0 (NLL minimizasyonu) ve enerji eşiği `esik` (hedef ID kapsam yüzdeliği)
    yalnızca doğrulama (`val`) logitleri üzerinden kalibre edilir; kilitli `test-seti/`
    kalibrasyona kesinlikle girmez.
  - Enerji skoru ve olasılık hesaplamaları doğrudan `src/karar.py` işlevlerini kullanır.
  - Yalnızca Python standart kütüphanesi + NumPy (+ ONNX çıkarımı istendiğinde Pillow ve
    onnxruntime) gerektirir; SciPy gerektirmez.

Komut satırı yolları çalışma dizini içinde olmalıdır.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

_TRAINING_DIZINI = Path(__file__).resolve().parent
_TAKIM_DIZINI = _TRAINING_DIZINI.parent
for _yol in (str(_TAKIM_DIZINI / "src"), str(_TRAINING_DIZINI)):
    if _yol not in sys.path:
        sys.path.insert(0, _yol)

import bolme  # noqa: E402
import karar  # noqa: E402
import onisleme  # noqa: E402

KAPSAM_ADIMLARI = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 1.00)
ALTIN_ORAN = (5.0 ** 0.5 - 1.0) / 2.0


def guvenli_yol_coz(yol: Path | str, kok: Path | None = None) -> Path:
    """CLI yolunu çalışma kökü içinde kanonikleştirir (path traversal engeli)."""
    taban = os.path.realpath(str(kok if kok is not None else Path.cwd()))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def nll_hesapla(logitler: np.ndarray, gercek: np.ndarray, sicaklik: float) -> float:
    """Doğrulama logitleri üzerinde negatif log-olabilirlik (NLL) hesaplar."""
    z = np.asarray(logitler, dtype=np.float64) / float(sicaklik)
    y = np.asarray(gercek, dtype=int)
    lse = karar.logsumexp(z, eksen=-1)
    log_p = z[np.arange(len(y)), y] - lse
    return float(-np.mean(log_p))


def sicaklik_kalibre_et(
    logitler: np.ndarray,
    gercek: np.ndarray,
    alt: float = 0.05,
    ust: float = 10.0,
    iterasyon: int = 80,
) -> float:
    """1D altın kesit aramasıyla val NLL'sini en aza indiren sıcaklık T > 0 değerini bulur."""
    a, b = float(alt), float(ust)
    c = b - ALTIN_ORAN * (b - a)
    d = a + ALTIN_ORAN * (b - a)
    fc = nll_hesapla(logitler, gercek, c)
    fd = nll_hesapla(logitler, gercek, d)
    for _ in range(iterasyon):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - ALTIN_ORAN * (b - a)
            fc = nll_hesapla(logitler, gercek, c)
        else:
            a, c, fc = c, d, fd
            d = a + ALTIN_ORAN * (b - a)
            fd = nll_hesapla(logitler, gercek, d)
    return float(0.5 * (a + b))


def ece_ve_kutular(
    logitler: np.ndarray,
    gercek: np.ndarray,
    sicaklik: float,
    kutu_sayisi: int = 10,
) -> tuple[float, list[dict]]:
    """Beklenen Kalibrasyon Hatası (ECE) ve güvenilirlik eğrisi kutularını hesaplar."""
    olas = karar.olasilik(logitler, float(sicaklik))
    guven = np.max(olas, axis=1)
    tahmin = np.argmax(olas, axis=1)
    dogru = (tahmin == np.asarray(gercek, dtype=int)).astype(np.float64)
    sinirlar = np.linspace(0.0, 1.0, kutu_sayisi + 1)

    ece_toplam = 0.0
    kutular: list[dict] = []
    for i in range(kutu_sayisi):
        alt_s, ust_s = float(sinirlar[i]), float(sinirlar[i + 1])
        maske = (guven >= alt_s) & (guven <= ust_s) if i == 0 else (guven > alt_s) & (guven <= ust_s)
        adet = int(np.sum(maske))
        if adet > 0:
            ort_guven = float(np.mean(guven[maske]))
            dogruluk = float(np.mean(dogru[maske]))
            ece_toplam += (adet / len(dogru)) * abs(dogruluk - ort_guven)
        else:
            ort_guven = None
            dogruluk = None
        kutular.append({
            "alt": round(alt_s, 2),
            "ust": round(ust_s, 2),
            "adet": adet,
            "ort_guven": round(ort_guven, 4) if ort_guven is not None else None,
            "dogruluk": round(dogruluk, 4) if dogruluk is not None else None,
        })
    return float(ece_toplam), kutular


def auroc_hesapla(negatif: np.ndarray, pozitif: np.ndarray) -> float | None:
    """Mann-Whitney U ile AUROC (yüksek skor = pozitif / hata / OOD) hesaplar."""
    neg = np.asarray(negatif, dtype=np.float64)
    pos = np.asarray(pozitif, dtype=np.float64)
    if neg.size == 0 or pos.size == 0:
        return None
    u = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return float(u / (neg.size * pos.size))


def risk_kapsam_egrisi(
    enerjiler: np.ndarray,
    dogru_maske: np.ndarray,
    adimlar: tuple[float, ...] = KAPSAM_ADIMLARI,
) -> tuple[list[dict], float]:
    """Enerji skoru sıralamasıyla risk-kapsam eğrisi noktalarını ve AURC değerini hesaplar."""
    e = np.asarray(enerjiler, dtype=np.float64)
    dogru = np.asarray(dogru_maske, dtype=bool)
    sirali_idx = np.argsort(e)
    e_sirali = e[sirali_idx]
    dogru_sirali = dogru[sirali_idx]
    n = len(e_sirali)

    egri: list[dict] = []
    for hedef in adimlar:
        k = max(1, min(n, round(n * hedef)))
        secici_dog = float(np.mean(dogru_sirali[:k]))
        egri.append({
            "hedef_kapsam": round(float(hedef), 2),
            "gercek_kapsam": round(k / n, 4),
            "kabul_adedi": int(k),
            "esik": round(float(e_sirali[k - 1]), 6),
            "secici_dogruluk": round(secici_dog, 4),
            "risk": round(1.0 - secici_dog, 4),
        })

    # Tam AURC (tüm k = 1..n risk değerlerinin ortalaması)
    kum_dogru = np.cumsum(dogru_sirali, dtype=np.float64)
    riskler = 1.0 - (kum_dogru / np.arange(1, n + 1, dtype=np.float64))
    aurc = float(np.mean(riskler))
    return egri, aurc


def esik_sec(enerjiler: np.ndarray, kapsam_hedefi: float) -> float:
    """Doğrulama enerji dağılımından hedef kapsam oranına karşılık gelen eşiği seçer."""
    if not (0.5 <= kapsam_hedefi < 1.0):
        raise ValueError(f"kapsam_hedefi [0.5, 1.0) aralığında olmalı, bulundu: {kapsam_hedefi}")
    deger = float(np.percentile(np.asarray(enerjiler, dtype=np.float64), kapsam_hedefi * 100.0))
    if not math.isfinite(deger):
        raise ValueError("Sonlu enerji eşiği hesaplanamadı")
    return deger


def _onnx_logit_cikar(model_yolu: Path, dosyalar: list[Path]) -> np.ndarray:
    import onnxruntime as ort

    oturum = ort.InferenceSession(str(model_yolu), providers=["CPUExecutionProvider"])
    girdi_adi = oturum.get_inputs()[0].name
    cikislar = []
    for yol in dosyalar:
        x = onisleme.yukle(yol)
        cikislar.append(np.asarray(oturum.run(None, {girdi_adi: x})[0], dtype=np.float64).reshape(-1))
    return np.stack(cikislar, axis=0)


def _npz_logit_yukle(val_logit_yolu: Path, bolme_raporu: Path | None) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    veri = np.load(val_logit_yolu, allow_pickle=False)
    logitler = np.asarray(veri["logitler"], dtype=np.float64)
    gercek = np.asarray(veri["gercek"], dtype=int)
    siniflar = [str(s) for s in veri["siniflar"]] if "siniflar" in veri else []
    if "nesne_id" in veri and bolme_raporu is not None and bolme_raporu.is_file():
        rap = json.loads(bolme_raporu.read_text(encoding="utf-8"))
        test_idler = set(rap.get("kilitli_test_nesne_kimlikleri", []))
        if {str(x) for x in veri["nesne_id"]} & test_idler:
            raise ValueError("K-12 ihlali: val logit dosyası kilitli test nesnesi içeriyor")
    return logitler, gercek, siniflar, "val_logit_npz"


def _sinif_val_dosyalari_ekle(
    sdir: Path,
    idx: int,
    val_idler: set[str],
    test_idler: set[str],
    dosyalar: list[Path],
    gercekler: list[int],
) -> None:
    if not sdir.is_dir():
        return
    for yol in sorted(sdir.rglob("*")):
        if not yol.is_file() or yol.suffix.lower() not in bolme.UZANTILAR:
            continue
        nid = bolme.nesne_kimligi(yol)
        if nid in test_idler:
            raise ValueError(f"K-12 ihlali: kilitli test nesnesi val havuzunda: {nid}")
        if nid in val_idler:
            dosyalar.append(yol)
            gercekler.append(idx)


def _val_logitleri_hazirla(
    val_logit_yolu: Path | None,
    model_yolu: Path | None,
    val_dizinleri: list[Path],
    bolme_raporu: Path | None,
    siniflar_yolu: Path | None,
) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    if val_logit_yolu is not None:
        return _npz_logit_yukle(val_logit_yolu, bolme_raporu)
    if model_yolu is None or not val_dizinleri or bolme_raporu is None or siniflar_yolu is None:
        raise ValueError("--val-logitler verilmediyse --model, --val-dizinleri, --bolme-raporu ve --siniflar gerekir")

    rap = json.loads(bolme_raporu.read_text(encoding="utf-8"))
    val_idler = set(rap.get("val_nesne_kimlikleri", []))
    test_idler = set(rap.get("kilitli_test_nesne_kimlikleri", []))
    siniflar = [s.strip() for s in siniflar_yolu.read_text(encoding="utf-8").splitlines() if s.strip()]
    dosyalar: list[Path] = []
    gercekler: list[int] = []
    for dizin in val_dizinleri:
        for idx, sinif in enumerate(siniflar):
            _sinif_val_dosyalari_ekle(dizin / sinif, idx, val_idler, test_idler, dosyalar, gercekler)
    if not dosyalar:
        raise ValueError("Doğrulama (val) görüntüsü bulunamadı")
    return _onnx_logit_cikar(model_yolu, dosyalar), np.asarray(gercekler, dtype=int), siniflar, "onnx_fp32_val"


def _ood_degerlendir(
    ood_dizinleri: list[Path],
    model_yolu: Path | None,
    val_enerjileri: np.ndarray,
    sicaklik: float,
    esik: float,
) -> dict | None:
    if not ood_dizinleri or model_yolu is None:
        return None
    gruplar: dict[str, dict] = {}
    tum_ood_enerji: list[np.ndarray] = []
    for dizin in ood_dizinleri:
        if not dizin.is_dir():
            continue
        dosyalar = sorted(y for y in dizin.rglob("*") if y.is_file() and y.suffix.lower() in bolme.UZANTILAR)
        if not dosyalar:
            continue
        logitler = _onnx_logit_cikar(model_yolu, dosyalar)
        enerji = karar.enerji(logitler, sicaklik)
        tum_ood_enerji.append(enerji)
        gruplar[dizin.name] = {
            "ornek_sayisi": len(dosyalar),
            "enerji_ortalama": round(float(np.mean(enerji)), 4),
            "enerji_medyan": round(float(np.median(enerji)), 4),
            "red_orani": round(float(np.mean(enerji > esik)), 4),
            "auroc_id_vs_ood": round(auroc_hesapla(val_enerjileri, enerji) or 0.0, 4),
        }
    if not tum_ood_enerji:
        return None
    birlesik = np.concatenate(tum_ood_enerji)
    return {
        "toplam_ornek": int(birlesik.size),
        "birlesik_red_orani": round(float(np.mean(birlesik > esik)), 4),
        "birlesik_auroc": round(auroc_hesapla(val_enerjileri, birlesik) or 0.0, 4),
        "gruplar": gruplar,
    }


def kalibre_et(
    val_logitler: np.ndarray,
    val_gercek: np.ndarray,
    kapsam_hedefi: float = 0.90,
    kaynak_etiketi: str = "fp32_val",
    ood_sonucu: dict | None = None,
) -> tuple[dict, dict]:
    """Val logitlerinden sıcaklık T, enerji eşiği, güvenilirlik ve risk-kapsam raporu üretir."""
    nll_once = nll_hesapla(val_logitler, val_gercek, 1.0)
    ece_once, kutular_once = ece_ve_kutular(val_logitler, val_gercek, 1.0)

    sicaklik = sicaklik_kalibre_et(val_logitler, val_gercek)
    nll_sonra = nll_hesapla(val_logitler, val_gercek, sicaklik)
    ece_sonra, kutular_sonra = ece_ve_kutular(val_logitler, val_gercek, sicaklik)

    enerjiler = karar.enerji(val_logitler, sicaklik)
    tahmin = np.argmax(val_logitler, axis=1)
    dogru = tahmin == np.asarray(val_gercek, dtype=int)
    esik = esik_sec(enerjiler, kapsam_hedefi)

    kabul = enerjiler <= esik
    secici_dog = float(np.mean(dogru[kabul])) if np.any(kabul) else 0.0
    egri, aurc = risk_kapsam_egrisi(enerjiler, dogru)
    hata_auroc = auroc_hesapla(enerjiler[dogru], enerjiler[~dogru])

    esik_ayar = {
        "T": round(sicaklik, 4),
        "esik": round(esik, 4),
        "_not": (
            f"G-27 taslak kalibrasyon ({kaynak_etiketi}, n={len(val_gercek)}, "
            f"hedef_kapsam={kapsam_hedefi:.2f}, K-12 test-seti haric). "
            "O1 TIDL val logitleriyle G-34'te yeniden dogrulanir."
        ),
    }
    rapor = {
        "gorev": "G-27",
        "kaynak": kaynak_etiketi,
        "val_ornek_sayisi": int(len(val_gercek)),
        "k12_test_seti_haric": True,
        "sicaklik_olcekleme": {
            "T_once": 1.0,
            "T_kalibre": round(sicaklik, 4),
            "nll_once": round(nll_once, 4),
            "nll_sonra": round(nll_sonra, 4),
            "ece_once": round(ece_once, 4),
            "ece_sonra": round(ece_sonra, 4),
        },
        "enerji_esigi": {
            "kapsam_hedefi": round(kapsam_hedefi, 4),
            "esik": round(esik, 4),
            "val_tum_dogruluk": round(float(np.mean(dogru)), 4),
            "val_kapsam": round(float(np.mean(kabul)), 4),
            "val_emin_degilim_orani": round(float(np.mean(~kabul)), 4),
            "val_secici_dogruluk": round(secici_dog, 4),
            "hata_ayirma_auroc": round(hata_auroc, 4) if hata_auroc is not None else None,
            "aurc": round(aurc, 4),
            "enerji_ozeti": {
                "val_ortalama": round(float(np.mean(enerjiler)), 4),
                "val_dogru_ortalama": round(float(np.mean(enerjiler[dogru])), 4) if np.any(dogru) else None,
                "val_hatali_ortalama": round(float(np.mean(enerjiler[~dogru])), 4) if np.any(~dogru) else None,
            },
        },
        "guvenilirlik_kutulari_once": kutular_once,
        "guvenilirlik_kutulari_sonra": kutular_sonra,
        "risk_kapsam_egrisi": egri,
        "ood_degerlendirme": ood_sonucu,
    }
    return esik_ayar, rapor


def argumanlari_al() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Val logitleriyle sıcaklık T ve enerji eşiği kalibrasyonu (G-27 / G-34).")
    ap.add_argument("--val-logitler", type=Path, default=None, help="Hazır val logit .npz yolu")
    ap.add_argument("--model", type=Path, default=None, help="ONNX model yolu (val veya OOD çıkarımı için)")
    ap.add_argument("--val-dizinleri", type=Path, nargs="*", default=[], help="Eğitim havuzu klasörleri (--val-logitler yoksa)")
    ap.add_argument("--ood-dizinleri", type=Path, nargs="*", default=[], help="Raporlama için OOD klasörleri (eşik fitinde kullanılmaz)")
    ap.add_argument("--bolme-raporu", type=Path, default=Path("docs/bolme_raporu.json"))
    ap.add_argument("--siniflar", type=Path, default=Path("test-seti/siniflar.txt"))
    ap.add_argument("--kapsam-hedefi", type=float, default=0.90, help="Val kabul kapsam hedefi (varsayılan: 0.90)")
    ap.add_argument("--esik-cikti", type=Path, default=Path("model/esik.json"))
    ap.add_argument("--rapor-cikti", type=Path, default=Path("docs/kalibrasyon_raporu.json"))
    return ap.parse_args()


def main() -> int:
    a = argumanlari_al()
    kok = Path.cwd()
    try:
        val_logit_yolu = guvenli_yol_coz(a.val_logitler, kok) if a.val_logitler else None
        model_yolu = guvenli_yol_coz(a.model, kok) if a.model else None
        val_dizinleri = [guvenli_yol_coz(d, kok) for d in a.val_dizinleri]
        ood_dizinleri = [guvenli_yol_coz(d, kok) for d in a.ood_dizinleri]
        bolme_raporu = guvenli_yol_coz(a.bolme_raporu, kok) if a.bolme_raporu else None
        siniflar_yolu = guvenli_yol_coz(a.siniflar, kok) if a.siniflar else None
        esik_cikti = guvenli_yol_coz(a.esik_cikti, kok)
        rapor_cikti = guvenli_yol_coz(a.rapor_cikti, kok)

        val_logitler, val_gercek, _, kaynak = _val_logitleri_hazirla(
            val_logit_yolu, model_yolu, val_dizinleri, bolme_raporu, siniflar_yolu
        )
        sicaklik = sicaklik_kalibre_et(val_logitler, val_gercek)
        val_enerji = karar.enerji(val_logitler, sicaklik)
        esik = esik_sec(val_enerji, a.kapsam_hedefi)
        ood_sonucu = _ood_degerlendir(ood_dizinleri, model_yolu, val_enerji, sicaklik, esik)
        esik_ayar, rapor = kalibre_et(val_logitler, val_gercek, a.kapsam_hedefi, kaynak, ood_sonucu)
    except (ValueError, FileNotFoundError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        return 2

    esik_cikti.parent.mkdir(parents=True, exist_ok=True)
    esik_cikti.write_text(json.dumps(esik_ayar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rapor_cikti.parent.mkdir(parents=True, exist_ok=True)
    rapor_cikti.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"esik_json": esik_ayar, "sicaklik": rapor["sicaklik_olcekleme"], "enerji_esigi": rapor["enerji_esigi"], "ood": ood_sonucu}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
