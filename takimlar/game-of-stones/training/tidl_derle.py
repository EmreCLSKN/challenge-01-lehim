#!/usr/bin/env python3
"""ONNX modelini TI Edge AI TIDL (rel_11_00, SOC=am67a) için int8/16-bit derler (G-14 / G-29).

Özellikler:
  - Önişleme olarak src/onisleme.py kullanır; eğitim, derleme ve değerlendirme birebir uyumludur (K-26).
  - Kalibrasyon görsellerini sınıf alt klasörlerinden dengeli ve deterministik seçer;
    isteğe bağlı --bolme-raporu ile val/test nesne kimliklerini kalibrasyondan dışlar (K-18).
  - Orijinal model/model.onnx dosyasına dokunmaz; geçici kopya üzerinde shape inference çalıştırır.
  - Derleme sonrası artifacts/tempDir klasörünü temizler ve 1 subgraph (K1/K-09) kapısını doğrular.
  - İsteğe bağlı --dogrulama-dizini ile host emülasyonunda CPU FP32 vs. TIDL INT8 farkını ölçer (K-11).

Örnek (Docker tidl_rel_11_00 ortamı içinde):
  python3 training/tidl_derle.py \\
    --model model/model.onnx \\
    --kalibrasyon-dizini veri_seti/train \\
    --bolme-raporu docs/bolme_raporu.json \\
    --artifacts model/artifacts \\
    --kalibrasyon-karesi 40 \\
    --rapor docs/tidl_derleme_raporu.json
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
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
SINIR_DOSYA_BAYT = 50 * 1024 * 1024


def guvenli_yol_coz(yol: Path | str, kok: Path | None = None) -> Path:
    """CLI yolunu çalışma kökü içinde kanonikleştirir (path traversal engeli)."""
    taban = os.path.realpath(str(kok if kok is not None else Path.cwd()))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def dosya_sha256(yol: Path) -> str:
    """Dosyanın sha256 özeti (src/model_kontrol.py dosya_ozeti ile aynı biçim)."""
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def _goreli_yol(yol: Path, kok: Path | None = None) -> str:
    """Raporlarda ev/kullanıcı yolu sızmasını önlemek için göreli yol döndürür (K-44)."""
    taban = (kok if kok is not None else Path.cwd()).resolve()
    try:
        return yol.resolve().relative_to(taban).as_posix()
    except ValueError:
        return yol.name


def haric_kimlikleri_yukle(bolme_raporu_yolu: Path) -> set[str]:
    """bolme_raporu.json içinden val ve kilitli test nesne kimliklerini okur (K-18)."""
    if not bolme_raporu_yolu.is_file():
        raise FileNotFoundError(f"Bölme raporu bulunamadı: {bolme_raporu_yolu}")
    veri = json.loads(bolme_raporu_yolu.read_text(encoding="utf-8"))
    if not isinstance(veri, dict):
        raise ValueError("Geçersiz bolme_raporu.json şeması: kök JSON nesnesi olmalı")
    val_liste = veri.get("val_nesne_kimlikleri")
    test_liste = veri.get("kilitli_test_nesne_kimlikleri")
    if not isinstance(val_liste, list) or not isinstance(test_liste, list):
        raise ValueError(
            "Geçersiz bolme_raporu.json şeması: 'val_nesne_kimlikleri' ve "
            "'kilitli_test_nesne_kimlikleri' listeleri zorunludur"
        )
    return {str(x) for x in val_liste} | {str(x) for x in test_liste}


def _gorselleri_grupla(dizin: Path, haric_kimlikler: set[str]) -> dict[str, list[Path]]:
    """Dizin altındaki görselleri alt klasöre göre gruplar ve hariç kimlikleri eler."""
    if not dizin.is_dir():
        raise FileNotFoundError(f"Görsel dizini bulunamadı: {dizin}")
    gruplar: dict[str, list[Path]] = {}
    for yol in sorted(dizin.rglob("*")):
        if not yol.is_file() or yol.suffix.lower() not in UZANTILAR:
            continue
        if haric_kimlikler and bolme.nesne_kimligi(yol) in haric_kimlikler:
            continue
        goreli = yol.relative_to(dizin)
        grup = goreli.parts[0] if len(goreli.parts) > 1 else "_kok"
        gruplar.setdefault(grup, []).append(yol)
    return gruplar


def _esit_aralikli_sec(liste: list[Path], adet: int) -> list[Path]:
    """Sıralı listeden deterministik ve eşit aralıklı en fazla `adet` öğe seçer."""
    if adet <= 0 or not liste:
        return []
    if len(liste) <= adet:
        return list(liste)
    ham = np.linspace(0, len(liste) - 1, num=adet, dtype=int).tolist()
    indeksler = list(dict.fromkeys(ham))
    if len(indeksler) < adet:
        gorulen = set(indeksler)
        eksik = [i for i in range(len(liste)) if i not in gorulen]
        indeksler.extend(eksik[: adet - len(indeksler)])
    return [liste[i] for i in indeksler]


def kalibrasyon_gorsellerini_sec(
    kalibrasyon_dizini: Path,
    kare_sayisi: int,
    haric_kimlikler: set[str] | None = None,
) -> list[Path]:
    """Kalibrasyon görsellerini alt klasörlerden dengeli ve deterministik seçer."""
    if kare_sayisi < 1:
        raise ValueError("kare_sayisi en az 1 olmalıdır")
    gruplar = _gorselleri_grupla(kalibrasyon_dizini, haric_kimlikler or set())
    if not gruplar:
        raise ValueError(f"Kalibrasyon için uygun görsel bulunamadı: {kalibrasyon_dizini}")

    grup_adlari = sorted(gruplar.keys())
    taban_kota, kalan = divmod(kare_sayisi, len(grup_adlari))
    secilen: list[Path] = []
    kullanilan: set[Path] = set()

    for i, ad in enumerate(grup_adlari):
        kota = taban_kota + (1 if i < kalan else 0)
        adaylar = _esit_aralikli_sec(gruplar[ad], kota)
        secilen.extend(adaylar)
        kullanilan.update(adaylar)

    if len(secilen) < kare_sayisi:
        yedek = [y for ad in grup_adlari for y in gruplar[ad] if y not in kullanilan]
        secilen.extend(yedek[: kare_sayisi - len(secilen)])

    return secilen


def derleme_secenekleri_olustur(
    tidl_tools_path: str,
    artifacts_dizini: Path,
    kare_sayisi: int,
    kalibrasyon_iterasyonu: int = 50,
    tensor_bits: int = 8,
    accuracy_level: int = 1,
    hassas_katmanlar: str = "",
    debug_level: int = 0,
) -> dict[str, object]:
    """TIDLCompilationProvider için sözlük seçeneklerini oluşturur."""
    if not tidl_tools_path:
        raise ValueError("TIDL_TOOLS_PATH tanımlı olmalıdır")
    if tensor_bits not in (8, 16):
        raise ValueError("tensor_bits 8 veya 16 olmalıdır")
    if accuracy_level not in (0, 1):
        raise ValueError("accuracy_level 0 veya 1 olmalıdır")

    secenekler: dict[str, object] = {
        "tidl_tools_path": tidl_tools_path,
        "artifacts_folder": str(artifacts_dizini),
        "tensor_bits": tensor_bits,
        "accuracy_level": accuracy_level,
        "advanced_options:calibration_frames": kare_sayisi,
        "advanced_options:calibration_iterations": kalibrasyon_iterasyonu,
        "debug_level": debug_level,
    }
    temiz_katmanlar = ",".join(k.strip() for k in hassas_katmanlar.split(",") if k.strip())
    if temiz_katmanlar:
        secenekler["advanced_options:output_feature_16bit_names_list"] = temiz_katmanlar
    return secenekler


def gecici_shape_inference_kopyala(model_yolu: Path, gecici_dizin: Path) -> Path:
    """Orijinal ONNX'e dokunmadan geçici kopyada shape inference çalıştırır."""
    hedef = gecici_dizin / model_yolu.name
    shutil.copy2(model_yolu, hedef)
    try:
        import onnx

        onnx.shape_inference.infer_shapes_path(str(hedef), str(hedef))
    except ImportError:
        pass
    return hedef


def temp_dir_temizle(artifacts_dizini: Path) -> bool:
    """artifacts/tempDir klasörünü siler; silindiyse True döndürür (K-09)."""
    temp_dir = artifacts_dizini / "tempDir"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
        return True
    return False


def eserleri_dogrula(artifacts_dizini: Path, temp_izin: bool = False) -> dict[str, object]:
    """Derlenen TIDL eserlerini (subgraph sayısı, tempDir, dosya boyutu) denetler."""
    if not artifacts_dizini.is_dir():
        raise FileNotFoundError(f"Artifacts klasörü bulunamadı: {artifacts_dizini}")

    temp_var = (artifacts_dizini / "tempDir").exists()
    if temp_var and not temp_izin:
        raise ValueError(f"K-09 ihlali: artifacts/tempDir temizlenmemiş: {artifacts_dizini / 'tempDir'}")

    dosyalar = [
        p
        for p in sorted(artifacts_dizini.rglob("*"))
        if p.is_file() and p.relative_to(artifacts_dizini).parts[0] != "tempDir"
    ]
    net_dosyalari = [p for p in dosyalar if p.name.endswith("_tidl_net.bin")]
    io_dosyalari = [p for p in dosyalar if p.name.endswith("_tidl_io_1.bin")]
    buyuk_dosyalar = [str(p.relative_to(artifacts_dizini)) for p in dosyalar if p.stat().st_size > SINIR_DOSYA_BAYT]

    return {
        "subgraph_sayisi": len(net_dosyalari),
        "io_dosya_sayisi": len(io_dosyalari),
        "dosya_sayisi": len(dosyalar),
        "toplam_bayt": sum(p.stat().st_size for p in dosyalar),
        "temp_dir_temiz": not temp_var,
        "elli_mb_ustunde": buyuk_dosyalar,
        "net_dosyalari": [p.name for p in net_dosyalari],
    }


def _siniflari_yukle(siniflar_yolu: Path | None) -> list[str] | None:
    if siniflar_yolu is None or not siniflar_yolu.is_file():
        return None
    siniflar = [s.strip() for s in siniflar_yolu.read_text(encoding="utf-8").splitlines() if s.strip()]
    return siniflar or None


def _sinif_ornekleri_topla(dogrulama_dizini: Path, siniflar: list[str]) -> list[tuple[Path, int | None]]:
    ornekler: list[tuple[Path, int | None]] = []
    for idx, sinif in enumerate(siniflar):
        klasor = dogrulama_dizini / sinif
        if not klasor.is_dir():
            continue
        gorseller = [y for y in sorted(klasor.glob("*")) if y.is_file() and y.suffix.lower() in UZANTILAR]
        ornekler.extend((y, idx) for y in gorseller)
    return ornekler


def _duz_ornekleri_topla(dogrulama_dizini: Path) -> list[tuple[Path, int | None]]:
    return [
        (y, None)
        for y in sorted(dogrulama_dizini.rglob("*"))
        if y.is_file() and y.suffix.lower() in UZANTILAR
    ]


def _dogrulama_ornekleri_topla(
    dogrulama_dizini: Path,
    siniflar: list[str] | None,
    en_fazla: int = 0,
) -> list[tuple[Path, int | None]]:
    ornekler = _sinif_ornekleri_topla(dogrulama_dizini, siniflar) if siniflar else []
    if not ornekler:
        ornekler = _duz_ornekleri_topla(dogrulama_dizini)
    if en_fazla > 0 and len(ornekler) > en_fazla:
        secilen_idx = np.linspace(0, len(ornekler) - 1, num=en_fazla, dtype=int).tolist()
        ornekler = [ornekler[i] for i in secilen_idx]
    return ornekler


def host_emulasyon_karsilastir(
    model_yolu: Path,
    artifacts_dizini: Path,
    dogrulama_dizini: Path,
    siniflar_yolu: Path | None = None,
    en_fazla: int = 0,
) -> dict[str, object]:
    """Host emülasyonunda CPU FP32 ve TIDL derlenmiş model çıktılarını karşılaştırır."""
    import onnxruntime as ort

    mevcut = ort.get_available_providers()
    if "TIDLExecutionProvider" not in mevcut:
        raise RuntimeError(f"TIDLExecutionProvider bulunamadı (mevcut: {mevcut})")

    siniflar = _siniflari_yukle(siniflar_yolu)
    ornekler = _dogrulama_ornekleri_topla(dogrulama_dizini, siniflar, en_fazla=en_fazla)
    if not ornekler:
        raise ValueError(f"Doğrulama için görsel bulunamadı: {dogrulama_dizini}")

    cpu_oturum = ort.InferenceSession(str(model_yolu), providers=["CPUExecutionProvider"])
    tidl_oturum = ort.InferenceSession(
        str(model_yolu),
        providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{"artifacts_folder": str(artifacts_dizini), "debug_level": 0}, {}],
    )
    tidl_saglayicilar = tidl_oturum.get_providers()
    if not tidl_saglayicilar or tidl_saglayicilar[0] != "TIDLExecutionProvider":
        raise RuntimeError(
            f"TIDLExecutionProvider etkinleşmedi; CPU'ya sessiz düşüş engellendi (etkin: {tidl_saglayicilar})"
        )
    girdi_adi = cpu_oturum.get_inputs()[0].name

    fp32_tahmin, tidl_tahmin, gercekler = [], [], []
    maks_fark, ort_fark_toplam = 0.0, 0.0
    cpu_sureler, tidl_sureler = [], []

    for yol, etiket in ornekler:
        x = onisleme.yukle(yol)
        t0 = time.perf_counter()
        y_cpu = np.asarray(cpu_oturum.run(None, {girdi_adi: x})[0], dtype=np.float64).reshape(-1)
        cpu_sureler.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        y_tidl = np.asarray(tidl_oturum.run(None, {girdi_adi: x})[0], dtype=np.float64).reshape(-1)
        tidl_sureler.append((time.perf_counter() - t1) * 1000.0)

        fark = np.abs(y_cpu - y_tidl)
        maks_fark = max(maks_fark, float(np.max(fark)))
        ort_fark_toplam += float(np.mean(fark))
        fp32_tahmin.append(int(np.argmax(y_cpu)))
        tidl_tahmin.append(int(np.argmax(y_tidl)))
        if etiket is not None:
            gercekler.append(etiket)

    fp32_d = np.array(fp32_tahmin)
    tidl_d = np.array(tidl_tahmin)
    sonuc: dict[str, object] = {
        "ornek_sayisi": len(ornekler),
        "tidl_saglayici": tidl_oturum.get_providers()[0],
        "top1_uyum_orani": float(np.mean(fp32_d == tidl_d)),
        "maks_logit_farki": maks_fark,
        "ort_logit_farki": ort_fark_toplam / len(ornekler),
        "cpu_ort_ms": float(np.mean(cpu_sureler)),
        "tidl_host_ort_ms": float(np.mean(tidl_sureler)),
    }
    if len(gercekler) == len(ornekler):
        gercek_d = np.array(gercekler)
        fp32_dog = float(np.mean(fp32_d == gercek_d))
        tidl_dog = float(np.mean(tidl_d == gercek_d))
        sonuc["fp32_dogruluk"] = fp32_dog
        sonuc["tidl_dogruluk"] = tidl_dog
        sonuc["dogruluk_farki"] = fp32_dog - tidl_dog
    return sonuc


def tidl_derle(
    model_yolu: Path,
    kalibrasyon_dizini: Path,
    artifacts_dizini: Path,
    kare_sayisi: int = 40,
    kalibrasyon_iterasyonu: int = 50,
    tensor_bits: int = 8,
    accuracy_level: int = 1,
    hassas_katmanlar: str = "",
    haric_kimlikler: set[str] | None = None,
    temp_sakla: bool = False,
) -> dict[str, object]:
    """Modeli TIDLCompilationProvider ile derler ve eser özetini döndürür."""
    import onnxruntime as ort

    mevcut = ort.get_available_providers()
    if "TIDLCompilationProvider" not in mevcut:
        raise RuntimeError(f"TIDLCompilationProvider bulunamadı (mevcut: {mevcut}). Docker/TIDL ortamında çalıştırın.")
    if not model_yolu.is_file():
        raise FileNotFoundError(f"ONNX model bulunamadı: {model_yolu}")

    if artifacts_dizini.resolve() == Path.cwd().resolve():
        raise ValueError("Güvenlik: çalışma kökü artifacts klasörü olarak temizlenemez")

    tidl_tools_path = os.environ.get("TIDL_TOOLS_PATH", "")
    secilen_gorseller = kalibrasyon_gorsellerini_sec(
        kalibrasyon_dizini, kare_sayisi, haric_kimlikler=haric_kimlikler
    )
    secenekler = derleme_secenekleri_olustur(
        tidl_tools_path=tidl_tools_path,
        artifacts_dizini=artifacts_dizini,
        kare_sayisi=len(secilen_gorseller),
        kalibrasyon_iterasyonu=kalibrasyon_iterasyonu,
        tensor_bits=tensor_bits,
        accuracy_level=accuracy_level,
        hassas_katmanlar=hassas_katmanlar,
    )

    if artifacts_dizini.exists():
        shutil.rmtree(artifacts_dizini)
    artifacts_dizini.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as gecici_dizin:
        gecici_onnx = gecici_shape_inference_kopyala(model_yolu, Path(gecici_dizin))
        oturum = ort.InferenceSession(
            str(gecici_onnx),
            providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
            provider_options=[secenekler, {}],
        )
        girdi_adi = oturum.get_inputs()[0].name
        for yol in secilen_gorseller:
            x = onisleme.yukle(yol)
            oturum.run(None, {girdi_adi: x})
        del oturum
        gc.collect()
    sure_sn = time.perf_counter() - t0

    if not temp_sakla:
        temp_dir_temizle(artifacts_dizini)

    eser_ozeti = eserleri_dogrula(artifacts_dizini, temp_izin=temp_sakla)
    return {
        "soc": os.environ.get("SOC", "bilinmiyor"),
        "model": _goreli_yol(model_yolu),
        # G-37: model_kontrol.py artifacts_uyumu bu özeti model/model.onnx ile karşılaştırır;
        # model değişip artifacts yeniden derlenmezse O1'den önce yakalanır.
        "model_sha256": dosya_sha256(model_yolu),
        "artifacts": _goreli_yol(artifacts_dizini),
        "tensor_bits": tensor_bits,
        "accuracy_level": accuracy_level,
        "kalibrasyon_karesi": len(secilen_gorseller),
        "kalibrasyon_iterasyonu": kalibrasyon_iterasyonu,
        "hassas_katmanlar": hassas_katmanlar,
        "derleme_suresi_sn": round(sure_sn, 2),
        **eser_ozeti,
    }


HOST_JSON_ONEK = "HOST_EMULASYON_JSON:"


def _alt_surecte_host_emulasyon(
    model_yolu: Path,
    artifacts_dizini: Path,
    dogrulama_dizini: Path,
    siniflar_yolu: Path | None,
    dogrulama_sinir: int,
) -> dict[str, object]:
    """TIOVX tek-başlatma kısıtı nedeniyle host emülasyonunu temiz alt süreçte çalıştırır."""
    girdi_json = json.dumps(
        {
            "model": str(model_yolu),
            "artifacts": str(artifacts_dizini),
            "dogrulama_dizini": str(dogrulama_dizini),
            "siniflar": str(siniflar_yolu) if siniflar_yolu is not None else None,
            "dogrulama_sinir": dogrulama_sinir,
        }
    )
    komut = [sys.executable, str(Path(__file__).resolve()), "--yalnizca-dogrula"]
    tamam = subprocess.run(komut, input=girdi_json, check=True, capture_output=True, text=True)
    for satir in reversed(tamam.stdout.splitlines()):
        if satir.startswith(HOST_JSON_ONEK):
            return json.loads(satir[len(HOST_JSON_ONEK) :])
    raise RuntimeError("Host emülasyon alt sürecinden JSON çıktısı alınamadı")


def _arguman_ayristirici() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="TI Edge AI TIDL ONNX derleme ve doğrulama betiği")
    ap.add_argument("--model", type=Path, default=Path("model/model.onnx"), help="Girdi ONNX modeli")
    ap.add_argument("--kalibrasyon-dizini", type=Path, default=None, help="Kalibrasyon görselleri klasörü")
    ap.add_argument("--artifacts", type=Path, default=Path("model/artifacts"), help="Çıktı TIDL artifacts klasörü")
    ap.add_argument("--bolme-raporu", type=Path, default=None, help="val/test kimliklerini hariç tutmak için bolme_raporu.json")
    ap.add_argument("--kalibrasyon-karesi", type=int, default=40, help="Kalibrasyon kare sayısı (varsayılan: 40)")
    ap.add_argument("--kalibrasyon-iterasyonu", type=int, default=50, help="PTQ kalibrasyon iterasyonu (varsayılan: 50)")
    ap.add_argument("--tensor-bits", type=int, choices=(8, 16), default=8, help="Kuantizasyon bit genişliği")
    ap.add_argument("--accuracy-level", type=int, choices=(0, 1), default=1, help="TIDL kalibrasyon doğruluk seviyesi")
    ap.add_argument("--hassas-katmanlar", default="", help="16-bit tutulacak katman adları (virgülle ayrılmış)")
    ap.add_argument("--temp-sakla", action="store_true", help="Derleme sonrası tempDir klasörünü silme")
    ap.add_argument("--coklu-subgraph-izin", action="store_true", help="1 dışında subgraph sayısına izin ver")
    ap.add_argument("--yalnizca-dogrula", action="store_true", help="Derleme yapmadan yalnızca host emülasyon karşılaştırması çalıştır")
    ap.add_argument("--dogrulama-dizini", type=Path, default=None, help="Host emülasyon CPU vs. TIDL karşılaştırma klasörü")
    ap.add_argument("--siniflar", type=Path, default=None, help="Doğrulama doğruluğu için siniflar.txt")
    ap.add_argument("--dogrulama-sinir", type=int, default=0, help="Doğrulama örnek sınırı (0=tümü)")
    ap.add_argument("--rapor", type=Path, default=None, help="Özet JSON rapor çıkış yolu")
    return ap


def _rapor_yaz(rapor_yolu: Path | None, veri: dict[str, object]) -> None:
    if rapor_yolu is None:
        return
    rapor_yolu.parent.mkdir(parents=True, exist_ok=True)
    rapor_yolu.write_text(json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _yalnizca_dogrula_calistir(a: argparse.Namespace, kok: Path, ap: argparse.ArgumentParser) -> int:
    if a.dogrulama_dizini is not None:
        ayar = {
            "model": a.model,
            "artifacts": a.artifacts,
            "dogrulama_dizini": a.dogrulama_dizini,
            "siniflar": a.siniflar,
            "dogrulama_sinir": a.dogrulama_sinir,
        }
    else:
        ham = sys.stdin.read().strip()
        if not ham:
            ap.error("--yalnizca-dogrula için --dogrulama-dizini veya stdin JSON gereklidir")
        ayar = json.loads(ham)

    model_yolu = guvenli_yol_coz(ayar["model"], kok)
    artifacts_dizini = guvenli_yol_coz(ayar["artifacts"], kok)
    dogrulama_dizini = guvenli_yol_coz(ayar["dogrulama_dizini"], kok)
    siniflar_yolu = guvenli_yol_coz(ayar["siniflar"], kok) if ayar.get("siniflar") else None
    rapor_yolu = guvenli_yol_coz(a.rapor, kok) if a.rapor else None

    sonuc = host_emulasyon_karsilastir(
        model_yolu=model_yolu,
        artifacts_dizini=artifacts_dizini,
        dogrulama_dizini=dogrulama_dizini,
        siniflar_yolu=siniflar_yolu,
        en_fazla=int(ayar.get("dogrulama_sinir", 0)),
    )
    _rapor_yaz(rapor_yolu, sonuc)
    print(f"{HOST_JSON_ONEK}{json.dumps(sonuc, ensure_ascii=False)}")
    return 0


def main() -> int:
    ap = _arguman_ayristirici()
    a = ap.parse_args()
    kok = Path.cwd()

    if a.yalnizca_dogrula:
        return _yalnizca_dogrula_calistir(a, kok, ap)
    if a.kalibrasyon_dizini is None:
        ap.error("--kalibrasyon-dizini gereklidir")

    model_yolu = guvenli_yol_coz(a.model, kok)
    kalibrasyon_dizini = guvenli_yol_coz(a.kalibrasyon_dizini, kok)
    artifacts_dizini = guvenli_yol_coz(a.artifacts, kok)
    bolme_raporu = guvenli_yol_coz(a.bolme_raporu, kok) if a.bolme_raporu else None
    dogrulama_dizini = guvenli_yol_coz(a.dogrulama_dizini, kok) if a.dogrulama_dizini else None
    siniflar_yolu = guvenli_yol_coz(a.siniflar, kok) if a.siniflar else None
    rapor_yolu = guvenli_yol_coz(a.rapor, kok) if a.rapor else None

    haric = haric_kimlikleri_yukle(bolme_raporu) if bolme_raporu else set()
    rapor = tidl_derle(
        model_yolu=model_yolu,
        kalibrasyon_dizini=kalibrasyon_dizini,
        artifacts_dizini=artifacts_dizini,
        kare_sayisi=a.kalibrasyon_karesi,
        kalibrasyon_iterasyonu=a.kalibrasyon_iterasyonu,
        tensor_bits=a.tensor_bits,
        accuracy_level=a.accuracy_level,
        hassas_katmanlar=a.hassas_katmanlar,
        haric_kimlikler=haric,
        temp_sakla=a.temp_sakla,
    )
    if dogrulama_dizini is not None:
        rapor["host_emulasyon"] = _alt_surecte_host_emulasyon(
            model_yolu=model_yolu,
            artifacts_dizini=artifacts_dizini,
            dogrulama_dizini=dogrulama_dizini,
            siniflar_yolu=siniflar_yolu,
            dogrulama_sinir=a.dogrulama_sinir,
        )

    _rapor_yaz(rapor_yolu, rapor)
    print(json.dumps(rapor, ensure_ascii=False, indent=2))
    if not a.coklu_subgraph_izin and rapor["subgraph_sayisi"] != 1:
        print(
            f"HATA: K1/K-09 kapısı başarısız — beklenen subgraph=1, bulunan={rapor['subgraph_sayisi']}",
            file=sys.stderr,
        )
        return 1
    if rapor["elli_mb_ustunde"]:
        print(f"UYARI: 50 MB üzeri eser dosyaları: {rapor['elli_mb_ustunde']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as hata:
        print(f"HATA: {type(hata).__name__}: {hata}", file=sys.stderr)
        sys.exit(1)
