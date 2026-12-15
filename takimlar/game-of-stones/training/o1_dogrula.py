#!/usr/bin/env python3
"""T3 Gemstone O1 kartında (veya Docker TIDL emülasyonunda) CPU vs. TIDL doğrulama aracı (G-31 / G-36).

Özellikler:
  - Ortamdaki Edge AI paket sürümlerini (`dpkg`) ve kullanılabilir ONNX sağlayıcılarını kaydeder.
  - `src/onisleme.py` ile (`K-26`) `ISINMA=5` ısınma koşusu sonrası CPU vs. TIDL doğruluk,
    makro-F1, ortalama/p95 gecikme (ms), FPS, hızlanma katı ve logit farklarını ölçer.
  - `--bolme-raporu` + `--yalnizca-val` ile yalnız K2 `val` setini seçer; kilitli `test-seti/`
    nesneleri görülürse `ValueError` verir (`K-12` / `K-18` koruması).
  - `--val-logit-cikti` ile `training/kalibre.py --val-logitler` uyumlu `.npz` üretir (`G-34`).

Örnek (`#31` val logit çıkarma — çoklu eğitim havuzu klasörüyle):
  python3 training/o1_dogrula.py \
    --dizin veri_seti/trashnet_egitim veri_seti/taco_ek_egitim \
    --bolme-raporu docs/bolme_raporu.json \
    --yalnizca-val \
    --val-logit-cikti cikti/o1_val_logitler.npz \
    --rapor cikti/o1_val_rapor.json

Örnek (`#36` kilitli test-seti CPU vs. TIDL tablosu):
  python3 training/o1_dogrula.py \
    --dizin test-seti/goruntuler \
    --rapor cikti/o1_cpu_tidl.json \
    --markdown-cikti cikti/o1_cpu_tidl.md
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_TRAINING_DIZINI = Path(__file__).resolve().parent
_TAKIM_DIZINI = _TRAINING_DIZINI.parent
for _yol in (str(_TAKIM_DIZINI / "src"), str(_TRAINING_DIZINI)):
    if _yol not in sys.path:
        sys.path.insert(0, _yol)

import bolme  # noqa: E402
import onisleme  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
EDGEAI_PAKETLERI = ("t3-gem-o1-edgeai", "t3-edgeai-dev", "arm-tidl-j722s", "t3-onnxruntime")
ISINMA_VARSAYILAN = 5


def guvenli_yol_coz(yol: Path | str, kok: Path | None = None) -> Path:
    """CLI yolunu çalışma kökü içinde kanonikleştirir (path traversal engeli)."""
    taban = os.path.realpath(str(kok if kok is not None else Path.cwd()))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def _goreli_yol(yol: Path, kok: Path | None = None) -> str:
    taban = (kok if kok is not None else Path.cwd()).resolve()
    try:
        return yol.resolve().relative_to(taban).as_posix()
    except ValueError:
        return yol.name


def siniflari_oku(siniflar_yolu: Path) -> list[str]:
    if not siniflar_yolu.is_file():
        raise FileNotFoundError(f"siniflar.txt bulunamadı: {siniflar_yolu}")
    siniflar = [s.strip() for s in siniflar_yolu.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(siniflar) < 2 or len(set(siniflar)) != len(siniflar):
        raise ValueError("siniflar.txt en az 2 benzersiz sınıf içermelidir")
    return siniflar


def bolme_kimlikleri_oku(rapor_yolu: Path) -> tuple[set[str], set[str]]:
    if not rapor_yolu.is_file():
        raise FileNotFoundError(f"Bölme raporu bulunamadı: {rapor_yolu}")
    veri = json.loads(rapor_yolu.read_text(encoding="utf-8"))
    val_liste = veri.get("val_nesne_kimlikleri")
    test_liste = veri.get("kilitli_test_nesne_kimlikleri")
    if not isinstance(val_liste, list) or not isinstance(test_liste, list):
        raise ValueError("bolme_raporu.json içinde val_nesne_kimlikleri ve kilitli_test_nesne_kimlikleri listeleri gerekir")
    return {str(x) for x in val_liste}, {str(x) for x in test_liste}


def _klasor_ornekleri(
    klasor: Path,
    sinif_idx: int,
    val_idler: set[str] | None,
    test_idler: set[str] | None,
) -> list[tuple[Path, int, str]]:
    if not klasor.is_dir():
        return []
    secilen: list[tuple[Path, int, str]] = []
    for yol in sorted(klasor.rglob("*")):
        if not yol.is_file() or yol.suffix.lower() not in UZANTILAR:
            continue
        nid = bolme.nesne_kimligi(yol)
        if test_idler and nid in test_idler:
            raise ValueError(f"K-12/K-18 ihlali: kilitli test nesnesi seçim havuzunda: {nid}")
        if val_idler is not None and nid not in val_idler:
            continue
        secilen.append((yol, sinif_idx, nid))
    return secilen


def ornekleri_topla(
    dizinler: Path | list[Path],
    siniflar: list[str],
    val_idler: set[str] | None = None,
    test_idler: set[str] | None = None,
) -> list[tuple[Path, int, str]]:
    """Bir veya birden çok sınıf klasörü kökünden (yol, sinif_idx, nesne_id) toplar."""
    kok_listesi = [dizinler] if isinstance(dizinler, Path) else list(dizinler)
    for dizin in kok_listesi:
        if not dizin.is_dir():
            raise FileNotFoundError(f"Görüntü dizini bulunamadı: {dizin}")
    ornekler: list[tuple[Path, int, str]] = []
    for dizin in kok_listesi:
        for idx, sinif in enumerate(siniflar):
            ornekler.extend(_klasor_ornekleri(dizin / sinif, idx, val_idler, test_idler))
    if not ornekler:
        raise ValueError(f"Seçim kriterlerine uyan görüntü bulunamadı: {kok_listesi}")
    return ornekler


def dpkg_surumu(paket: str) -> str | None:
    """Debian/Ubuntu üzerinde kurulu paket sürümünü döndürür; yoksa None."""
    try:
        sonuc = subprocess.run(
            ["dpkg-query", "-W", "-f=${Status}|${Version}", paket],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return None
    if sonuc.returncode != 0:
        return None
    durum, _, surum = sonuc.stdout.partition("|")
    return surum if durum.split()[-1:] == ["installed"] else None


def ortam_bilgisi_topla() -> dict[str, object]:
    """O1 Edge AI paket sürümlerini ve mevcut ONNX Runtime sağlayıcılarını toplar."""
    paketler = {p: dpkg_surumu(p) for p in EDGEAI_PAKETLERI}
    saglayicilar: list[str] = []
    ort_surum: str | None = None
    try:
        import onnxruntime as ort

        saglayicilar = list(ort.get_available_providers())
        ort_surum = getattr(ort, "__version__", None)
    except ImportError:
        pass
    return {
        "onnxruntime_surumu": ort_surum,
        "saglayicilar": saglayicilar,
        "edgeai_paketleri": paketler,
    }


def _oturum_olustur(model_yolu: Path, saglayici: str, artifacts_dizini: Path):
    import onnxruntime as ort

    if saglayici == "TIDLExecutionProvider":
        if not artifacts_dizini.is_dir():
            raise FileNotFoundError(f"TIDL artifacts klasörü bulunamadı: {artifacts_dizini}")
        oturum = ort.InferenceSession(
            str(model_yolu),
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[{"artifacts_folder": str(artifacts_dizini), "debug_level": 0}, {}],
        )
        etkin = oturum.get_providers()
        if not etkin or etkin[0] != "TIDLExecutionProvider":
            raise RuntimeError(f"TIDLExecutionProvider etkinleşmedi (etkin: {etkin})")
        return oturum
    return ort.InferenceSession(str(model_yolu), providers=["CPUExecutionProvider"])


def oturum_cikarim(
    model_yolu: Path,
    saglayici: str,
    artifacts_dizini: Path,
    ornekler: list[tuple[Path, int, str]],
    isinma: int = ISINMA_VARSAYILAN,
) -> tuple[np.ndarray, np.ndarray]:
    """Tek sağlayıcı üzerinde çıkarım yapar; (logitler [N,C], sureler_ms [N]) döndürür."""
    oturum = _oturum_olustur(model_yolu, saglayici, artifacts_dizini)
    girdi_adi = oturum.get_inputs()[0].name
    logitler: list[np.ndarray] = []
    sureler: list[float] = []
    isindi = False
    for yol, _, _ in ornekler:
        x = onisleme.yukle(yol)
        if not isindi:
            for _ in range(max(0, isinma)):
                oturum.run(None, {girdi_adi: x})
            isindi = True
        t0 = time.perf_counter()
        cikis = oturum.run(None, {girdi_adi: x})[0]
        sureler.append((time.perf_counter() - t0) * 1000.0)
        logitler.append(np.asarray(cikis, dtype=np.float64).reshape(-1))
    return np.stack(logitler, axis=0), np.asarray(sureler, dtype=np.float64)


def _sinif_f1_ortalamasi(gercek: np.ndarray, tahmin: np.ndarray, sinif_sayisi: int) -> float:
    f1ler: list[float] = []
    for i in range(sinif_sayisi):
        tp = int(np.sum((gercek == i) & (tahmin == i)))
        fp = int(np.sum((gercek != i) & (tahmin == i)))
        fn = int(np.sum((gercek == i) & (tahmin != i)))
        if (tp + fn) > 0:
            payda = 2 * tp + fp + fn
            f1ler.append((2.0 * tp / payda) if payda > 0 else 0.0)
    return float(np.mean(f1ler)) if f1ler else 0.0


def _tekil_saglayici_ham(gercek: np.ndarray, logitler: np.ndarray, sure_ms: np.ndarray, sinif_sayisi: int) -> dict[str, float]:
    tahmin = np.argmax(logitler, axis=1)
    ort_ms = float(np.mean(sure_ms))
    return {
        "dogruluk": float(np.mean(tahmin == gercek)),
        "makro_f1": _sinif_f1_ortalamasi(gercek, tahmin, sinif_sayisi),
        "gecikme_ort_ms": ort_ms,
        "gecikme_p95_ms": float(np.percentile(sure_ms, 95)),
        "fps": 1000.0 / ort_ms if ort_ms > 0 else 0.0,
    }


def _tekil_saglayici_yuvarla(ham: dict[str, float]) -> dict[str, float]:
    return {
        "dogruluk": round(ham["dogruluk"], 6),
        "makro_f1": round(ham["makro_f1"], 6),
        "gecikme_ort_ms": round(ham["gecikme_ort_ms"], 3),
        "gecikme_p95_ms": round(ham["gecikme_p95_ms"], 3),
        "fps": round(ham["fps"], 3),
    }


def metrik_ozetle(
    gercek: np.ndarray,
    logit_cpu: np.ndarray,
    sure_cpu_ms: np.ndarray,
    logit_tidl: np.ndarray | None,
    sure_tidl_ms: np.ndarray | None,
    siniflar: list[str],
) -> dict[str, object]:
    """CPU ve (varsa) TIDL metriklerini birleştirip fark ve hızlanma oranlarını hesaplar."""
    n_sinif = len(siniflar)
    cpu_ham = _tekil_saglayici_ham(gercek, logit_cpu, sure_cpu_ms, n_sinif)
    sonuc: dict[str, object] = {
        "ornek_sayisi": int(len(gercek)),
        "siniflar": list(siniflar),
        "cpu": _tekil_saglayici_yuvarla(cpu_ham),
        "tidl": None,
        "karsilastirma": None,
    }
    if logit_tidl is not None and sure_tidl_ms is not None:
        tidl_ham = _tekil_saglayici_ham(gercek, logit_tidl, sure_tidl_ms, n_sinif)
        cpu_tahmin = np.argmax(logit_cpu, axis=1)
        tidl_tahmin = np.argmax(logit_tidl, axis=1)
        fark = np.abs(logit_cpu - logit_tidl)
        sonuc["tidl"] = _tekil_saglayici_yuvarla(tidl_ham)
        sonuc["karsilastirma"] = {
            "dogruluk_farki": round(cpu_ham["dogruluk"] - tidl_ham["dogruluk"], 6),
            "makro_f1_farki": round(cpu_ham["makro_f1"] - tidl_ham["makro_f1"], 6),
            "top1_uyum_orani": round(float(np.mean(cpu_tahmin == tidl_tahmin)), 6),
            "ort_logit_farki": round(float(np.mean(fark)), 6),
            "maks_logit_farki": round(float(np.max(fark)), 6),
            "hizlanma_kati": round(cpu_ham["gecikme_ort_ms"] / tidl_ham["gecikme_ort_ms"] if tidl_ham["gecikme_ort_ms"] > 0 else 0.0, 3),
        }
    return sonuc


def val_logit_kaydet(
    cikti_yolu: Path,
    logitler: np.ndarray,
    gercek: np.ndarray,
    siniflar: list[str],
    nesne_idler: list[str],
    saglayici: str = "TIDLExecutionProvider",
) -> None:
    """training/kalibre.py --val-logitler biçimiyle birebir uyumlu .npz kaydeder."""
    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cikti_yolu,
        logitler=np.asarray(logitler, dtype=np.float64),
        gercek=np.asarray(gercek, dtype=int),
        siniflar=np.asarray(siniflar, dtype=str),
        nesne_id=np.asarray(nesne_idler, dtype=str),
        saglayici=np.asarray(saglayici, dtype=str),
    )


def markdown_tablo_olustur(ozet: dict[str, object]) -> str:
    """CPU vs. TIDL karşılaştırması için README uyumlu Markdown tablosu üretir."""
    cpu = ozet["cpu"]
    tidl = ozet.get("tidl")
    kars = ozet.get("karsilastirma")
    satirlar = [
        "| Sağlayıcı | Örnek | Doğruluk | Makro-F1 | Ort. Gecikme (ms) | P95 (ms) | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| CPU (`CPUExecutionProvider`) | {ozet['ornek_sayisi']} | "
            f"%{cpu['dogruluk'] * 100:.2f} | %{cpu['makro_f1'] * 100:.2f} | "
            f"{cpu['gecikme_ort_ms']:.2f} | {cpu['gecikme_p95_ms']:.2f} | {cpu['fps']:.2f} |"
        ),
    ]
    if isinstance(tidl, dict) and isinstance(kars, dict):
        satirlar.extend(
            [
                (
                    f"| TIDL (`TIDLExecutionProvider`) | {ozet['ornek_sayisi']} | "
                    f"%{tidl['dogruluk'] * 100:.2f} | %{tidl['makro_f1'] * 100:.2f} | "
                    f"{tidl['gecikme_ort_ms']:.2f} | {tidl['gecikme_p95_ms']:.2f} | {tidl['fps']:.2f} |"
                ),
                "",
                (
                    f"- Hızlanma: **{kars['hizlanma_kati']}x**, "
                    f"Doğruluk farkı (CPU - TIDL): **{kars['dogruluk_farki'] * 100:+.2f} puan** "
                    f"({kars['dogruluk_farki']:+.4f}), "
                    f"Top-1 uyumu: **%{kars['top1_uyum_orani'] * 100:.2f}**"
                ),
            ]
        )
    return "\n".join(satirlar) + "\n"


def _arguman_ayristirici() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="O1 kartı / TIDL CPU vs. hızlandırıcı doğrulama ve val logit aracı")
    ap.add_argument(
        "--dizin",
        type=Path,
        nargs="+",
        default=[Path("test-seti/goruntuler")],
        help="Bir veya birden çok sınıf alt klasörlü görsel dizini",
    )
    ap.add_argument("--siniflar", type=Path, default=Path("test-seti/siniflar.txt"), help="siniflar.txt yolu")
    ap.add_argument("--model", type=Path, default=Path("model/model.onnx"), help="ONNX model yolu")
    ap.add_argument("--artifacts", type=Path, default=Path("model/artifacts"), help="TIDL artifacts klasörü")
    ap.add_argument("--bolme-raporu", type=Path, default=None, help="val/test kimlikleri için bolme_raporu.json")
    ap.add_argument("--yalnizca-val", action="store_true", help="Yalnızca val_nesne_kimlikleri örneklerini çalıştır")
    ap.add_argument("--isinma", type=int, default=ISINMA_VARSAYILAN, help="İlk örnekte ısınma çalıştırması sayısı")
    ap.add_argument("--cpu-izin", action="store_true", help="TIDLExecutionProvider yoksa yalnızca CPU ile devam et")
    ap.add_argument("--val-logit-cikti", type=Path, default=None, help="kalibre.py --val-logitler için .npz çıkış yolu")
    ap.add_argument("--rapor", type=Path, default=None, help="JSON rapor çıkış yolu")
    ap.add_argument("--markdown-cikti", type=Path, default=None, help="Markdown tablo çıkış yolu")
    return ap


def _dosya_yaz(yol: Path | None, icerik: str) -> None:
    if yol is None:
        return
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(icerik, encoding="utf-8")


def _opsiyonel_yol(yol: Path | None, kok: Path) -> Path | None:
    return guvenli_yol_coz(yol, kok) if yol is not None else None


def _bolme_filtreleri_hazirla(
    bolme_yolu: Path | None,
    yalnizca_val: bool,
    val_logit_yolu: Path | None,
) -> tuple[set[str] | None, set[str] | None]:
    if val_logit_yolu is not None and not yalnizca_val:
        raise ValueError("K-12 koruması: --val-logit-cikti yalnızca --yalnizca-val ile kullanılabilir")
    if yalnizca_val and bolme_yolu is None:
        raise ValueError("--yalnizca-val için --bolme-raporu zorunludur")
    if bolme_yolu is None:
        return None, None
    okunan_val, test_idler = bolme_kimlikleri_oku(bolme_yolu)
    return (okunan_val if yalnizca_val else None), test_idler


def _val_logit_yaz_gerekirse(
    val_logit_yolu: Path | None,
    logit_cpu: np.ndarray,
    logit_tidl: np.ndarray | None,
    gercek: np.ndarray,
    siniflar: list[str],
    nesne_idler: list[str],
) -> None:
    if val_logit_yolu is None:
        return
    hedef_logit = logit_tidl if logit_tidl is not None else logit_cpu
    kaynak_saglayici = "TIDLExecutionProvider" if logit_tidl is not None else "CPUExecutionProvider"
    val_logit_kaydet(val_logit_yolu, hedef_logit, gercek, siniflar, nesne_idler, saglayici=kaynak_saglayici)


def main(argv: list[str] | None = None) -> int:
    a = _arguman_ayristirici().parse_args(argv)
    kok = Path.cwd()
    dizinler = [guvenli_yol_coz(d, kok) for d in a.dizin]
    siniflar_yolu = guvenli_yol_coz(a.siniflar, kok)
    model_yolu = guvenli_yol_coz(a.model, kok)
    artifacts_dizini = guvenli_yol_coz(a.artifacts, kok)
    bolme_yolu = _opsiyonel_yol(a.bolme_raporu, kok)
    val_logit_yolu = _opsiyonel_yol(a.val_logit_cikti, kok)
    rapor_yolu = _opsiyonel_yol(a.rapor, kok)
    md_yolu = _opsiyonel_yol(a.markdown_cikti, kok)

    val_idler, test_idler = _bolme_filtreleri_hazirla(bolme_yolu, a.yalnizca_val, val_logit_yolu)
    siniflar = siniflari_oku(siniflar_yolu)
    ornekler = ornekleri_topla(dizinler, siniflar, val_idler=val_idler, test_idler=test_idler)
    gercek = np.asarray([idx for _, idx, _ in ornekler], dtype=int)
    nesne_idler = [nid for _, _, nid in ornekler]

    ortam = ortam_bilgisi_topla()
    tidl_var = "TIDLExecutionProvider" in ortam["saglayicilar"]
    if not tidl_var and not a.cpu_izin:
        raise RuntimeError(f"TIDLExecutionProvider bulunamadı (mevcut: {ortam['saglayicilar']})")

    logit_cpu, sure_cpu = oturum_cikarim(model_yolu, "CPUExecutionProvider", artifacts_dizini, ornekler, a.isinma)
    logit_tidl, sure_tidl = (
        oturum_cikarim(model_yolu, "TIDLExecutionProvider", artifacts_dizini, ornekler, a.isinma)
        if tidl_var
        else (None, None)
    )
    _val_logit_yaz_gerekirse(val_logit_yolu, logit_cpu, logit_tidl, gercek, siniflar, nesne_idler)

    ozet = metrik_ozetle(gercek, logit_cpu, sure_cpu, logit_tidl, sure_tidl, siniflar)
    ozet["ortam"] = ortam
    ozet["model"] = _goreli_yol(model_yolu, kok)
    ozet["artifacts"] = _goreli_yol(artifacts_dizini, kok)
    ozet["dizinler"] = [_goreli_yol(d, kok) for d in dizinler]
    ozet["yalnizca_val"] = bool(a.yalnizca_val)

    _dosya_yaz(rapor_yolu, json.dumps(ozet, ensure_ascii=False, indent=2) + "\n")
    tablo = markdown_tablo_olustur(ozet)
    _dosya_yaz(md_yolu, tablo)
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    print("\n" + tablo)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as hata:
        print(f"HATA: {type(hata).__name__}: {hata}", file=sys.stderr)
        sys.exit(1)
