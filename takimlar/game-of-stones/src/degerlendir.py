"""test-seti/ üzerinde sınıflandırma değerlendirmesi; $CIKTI_DIZINI/sonuc.json yazar.

Yalnızca numpy + Pillow + onnxruntime kullanır. Hata olursa sıfırdan farklı kodla çıkar.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import karar  # noqa: E402
import onisleme  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ISINMA = 5


def oturum_ac(model_yolu: Path, artifacts: Path):
    """TIDL varsa onu, yoksa CPU'yu kullanır. (oturum, gercek_saglayici) döndürür."""
    import onnxruntime as ort

    mevcut = ort.get_available_providers()
    if "TIDLExecutionProvider" in mevcut and not artifacts.is_dir():
        print(f"UYARI: TIDL var ama {artifacts} yok; CPU kullanılacak", file=sys.stderr)
    if "TIDLExecutionProvider" in mevcut and artifacts.is_dir():
        try:
            oturum = ort.InferenceSession(
                str(model_yolu),
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": str(artifacts), "debug_level": 0}, {}],
            )
            return oturum, oturum.get_providers()[0]
        except Exception as hata:  # TIDL açılamazsa CPU'ya düş, ama bunu kaydet
            print(f"UYARI: TIDL açılamadı, CPU'ya dönülüyor: {hata}", file=sys.stderr)
    oturum = ort.InferenceSession(str(model_yolu), providers=["CPUExecutionProvider"])
    return oturum, oturum.get_providers()[0]


def ornekleri_bul(test_seti: Path, siniflar: list[str]):
    ornekler = []
    for i, sinif in enumerate(siniflar):
        klasor = test_seti / "goruntuler" / sinif
        if not klasor.is_dir():
            print(f"UYARI: sınıf klasörü yok: {klasor}", file=sys.stderr)
        for yol in sorted(klasor.glob("*")):
            if yol.suffix.lower() in UZANTILAR:
                ornekler.append((yol, i))
    return ornekler


def main() -> int:
    takim = Path(os.environ.get("TAKIM_DIZINI", Path(__file__).resolve().parent.parent))
    test_seti = Path(os.environ.get("TEST_SETI", takim / "test-seti"))
    cikti = Path(os.environ.get("CIKTI_DIZINI", takim / "cikti"))
    model_yolu = Path(os.environ.get("MODEL_YOLU", takim / "model" / "model.onnx"))
    artifacts = Path(os.environ.get("ARTIFACTS_DIZINI", takim / "model" / "artifacts"))
    esik_yolu = Path(os.environ.get("ESIK_DOSYASI", takim / "model" / "esik.json"))

    siniflar = [s.strip() for s in (test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    ornekler = ornekleri_bul(test_seti, siniflar)
    if not ornekler:
        print("HATA: test-seti/goruntuler/ altında görüntü yok", file=sys.stderr)
        return 2
    if not model_yolu.is_file():
        print(f"HATA: model bulunamadı: {model_yolu}", file=sys.stderr)
        return 2

    ayar = karar.esik_yukle(esik_yolu)
    T, esik = float(ayar["T"]), ayar["esik"]

    oturum, saglayici = oturum_ac(model_yolu, artifacts)
    girdi_adi = oturum.get_inputs()[0].name
    print(f"saglayici={saglayici} ornek={len(ornekler)} T={T} esik={esik}")

    n = len(siniflar)
    isindi = False
    karisiklik = np.zeros((n, n), dtype=int)
    # sureler: yalnızca oturum.run (gecikme_ort_ms); uctan_uca: dosya okuma + önişleme + çıkarım
    sureler, uctan_uca, enerjiler, tahminler, gercekler = [], [], [], [], []
    okunamayan = 0
    for yol, gercek in ornekler:
        t_bas = time.perf_counter()
        try:
            x = onisleme.yukle(yol)
        except Exception as hata:  # bozuk görüntü tüm değerlendirmeyi düşürmesin; sayılır ve bildirilir
            print(f"UYARI: görüntü okunamadı, atlandı: {yol}: {hata}", file=sys.stderr)
            okunamayan += 1
            continue
        onisleme_ms = (time.perf_counter() - t_bas) * 1000.0
        if not isindi:  # ilk okunabilen görüntüyle ısınma; ölçüme dahil değil
            for _ in range(ISINMA):
                oturum.run(None, {girdi_adi: x})
            isindi = True
        t0 = time.perf_counter()
        cikis = oturum.run(None, {girdi_adi: x})[0]
        t1 = time.perf_counter()
        sureler.append((t1 - t0) * 1000.0)
        uctan_uca.append(onisleme_ms + sureler[-1])
        logit = np.asarray(cikis, dtype=np.float64).reshape(-1)
        if logit.size != n:
            raise ValueError(f"model çıktısı {logit.size} değer veriyor, siniflar.txt'de {n} sınıf var")
        tahmin = int(np.argmax(logit))
        karisiklik[gercek, tahmin] += 1
        enerjiler.append(float(karar.enerji(logit, T)))
        tahminler.append(tahmin)
        gercekler.append(gercek)

    if not sureler:
        print("HATA: hiçbir görüntü okunamadı", file=sys.stderr)
        return 2
    tahminler, gercekler = np.array(tahminler), np.array(gercekler)
    enerjiler = np.array(enerjiler)
    dogruluk = float(np.mean(tahminler == gercekler))

    f1ler, sinif_dogruluk = [], {}
    for i, ad in enumerate(siniflar):
        tp = karisiklik[i, i]
        fp = karisiklik[:, i].sum() - tp
        fn = karisiklik[i, :].sum() - tp
        if karisiklik[i].sum() > 0:  # örneği olmayan sınıf makro-F1'i aşağı çekmesin
            f1ler.append(2 * tp / (2 * tp + fp + fn))
        sinif_dogruluk[ad] = float(tp / karisiklik[i].sum()) if karisiklik[i].sum() else 0.0

    if esik is None:
        emin_degil = np.zeros(len(enerjiler), dtype=bool)
    else:
        emin_degil = enerjiler > float(esik)
    kabul = ~emin_degil
    kabul_dogruluk = float(np.mean(tahminler[kabul] == gercekler[kabul])) if kabul.any() else 0.0

    ort_ms = float(np.mean(sureler))
    uu_ort = float(np.mean(uctan_uca))
    ek = {
        "makro_f1": float(np.mean(f1ler)),
        "emin_degilim_orani": float(np.mean(emin_degil)),
        "kabul_edilenlerde_dogruluk": kabul_dogruluk,
        "tidl_kullanildi": 1.0 if saglayici == "TIDLExecutionProvider" else 0.0,
        "enerji_ortalama": float(np.mean(enerjiler)),
        "gecikme_uctan_uca_ort_ms": uu_ort,
        "gecikme_uctan_uca_p95_ms": float(np.percentile(uctan_uca, 95)),
        "fps_uctan_uca": 1000.0 / uu_ort if uu_ort > 0 else 0.0,
        "okunamayan_goruntu": okunamayan,
    }
    for ad, d in sinif_dogruluk.items():
        ek[f"dogruluk_{ad.replace('-', '_')}"] = d
    for i, a in enumerate(siniflar):
        for j, b in enumerate(siniflar):
            ek[f"karisiklik_{a.replace('-', '_')}_to_{b.replace('-', '_')}"] = int(karisiklik[i, j])

    sonuc = {
        "metrik_adi": "dogruluk",
        "metrik_degeri": dogruluk,
        "fps": 1000.0 / ort_ms if ort_ms > 0 else 0.0,
        "gecikme_ort_ms": ort_ms,
        "gecikme_p95_ms": float(np.percentile(sureler, 95)),
        "ornek_sayisi": len(sureler),
        "ek_metrikler": ek,
    }
    cikti.mkdir(parents=True, exist_ok=True)
    # ek_metrikler yalnızca sayı kabul eder; metin bilgileri ayrı dosyada.
    (cikti / "ayrinti.json").write_text(json.dumps({
        "saglayici": saglayici, "siniflar": siniflar, "karisiklik_matrisi": karisiklik.tolist(),
        "T": T, "esik": esik,
        "kararlar": [karar.karar_ver(siniflar[t], float(e), esik) for t, e in zip(tahminler, enerjiler)],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"dogruluk={dogruluk:.4f} makro_f1={ek['makro_f1']:.4f} gecikme_ort_ms={ort_ms:.2f} saglayici={saglayici}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as hata:
        print(f"HATA: {type(hata).__name__}: {hata}", file=sys.stderr)
        sys.exit(1)
