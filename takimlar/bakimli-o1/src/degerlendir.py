"""Jüri değerlendirme betiği: test-seti/ üzerinde Macro-F1, FPS ve gecikme ölçüp sonuc.json yazar.

Yalnızca Python standart kütüphanesi + numpy + onnxruntime kullanır (internet bağlantısı gerektirmez).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cikarim import TitresimSiniflandirici
from on_isleme import sinyal_oku


def siniflari_oku(test_seti: Path) -> list[str]:
    sinif_dosyasi = test_seti / "siniflar.txt"
    if not sinif_dosyasi.is_file():
        raise FileNotFoundError(f"siniflar.txt bulunamadı: {sinif_dosyasi}")
    return [s.strip() for s in sinif_dosyasi.read_text(encoding="utf-8").splitlines() if s.strip()]


def macro_f1_ve_ekler(y_true: np.ndarray, y_pred: np.ndarray, siniflar: list[str]) -> tuple[float, dict[str, float]]:
    n = len(siniflar)
    f1ler: list[float] = []
    ekler: dict[str, float] = {}
    dogru = int(np.sum(y_true == y_pred))
    ekler["accuracy"] = round(dogru / max(len(y_true), 1), 6)

    for i, ad in enumerate(siniflar):
        tp = int(np.sum((y_true == i) & (y_pred == i)))
        fp = int(np.sum((y_true != i) & (y_pred == i)))
        fn = int(np.sum((y_true == i) & (y_pred != i)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1ler.append(f1)
        ekler[f"f1_{ad}"] = round(f1, 6)

    macro_f1 = float(np.mean(f1ler)) if f1ler else 0.0
    return macro_f1, ekler


def main() -> None:
    parser = argparse.ArgumentParser(description="Bakimli-O1 test-seti değerlendirmesi")
    parser.add_argument("--test-seti", type=Path, required=True)
    parser.add_argument("--model-dizini", type=Path, default=Path("model"))
    parser.add_argument("--sonuc", type=Path, required=True)
    parser.add_argument("--saglayici", choices=("oto", "tidl", "cpu"), default="oto")
    args = parser.parse_args()

    siniflar = siniflari_oku(args.test_seti)
    ornekler_koku = args.test_seti / "ornekler"
    if not ornekler_koku.is_dir():
        raise FileNotFoundError(f"ornekler/ klasörü bulunamadı: {ornekler_koku}")

    siniflandirici = TitresimSiniflandirici(args.model_dizini, saglayici=args.saglayici)

    # Diskten okuma süre ölçümüne dahil edilmez
    veriler: list[tuple[np.ndarray, int, str]] = []
    for sinif_no, sinif_adi in enumerate(siniflar):
        klasor = ornekler_koku / sinif_adi
        if not klasor.is_dir():
            continue
        for dosya in sorted(klasor.iterdir()):
            if dosya.is_file() and dosya.suffix.lower() in (".npy", ".csv"):
                veriler.append((sinyal_oku(dosya), sinif_no, dosya.name))

    if not veriler:
        raise RuntimeError(f"Hiç test örneği bulunamadı: {ornekler_koku}")

    y_true = np.empty(len(veriler), dtype=np.int64)
    y_pred = np.empty(len(veriler), dtype=np.int64)
    toplam_ms_list: list[float] = []
    model_ms_list: list[float] = []
    on_isleme_ms_list: list[float] = []

    for idx, (sinyal, gercek_no, _) in enumerate(veriler):
        cikti = siniflandirici.tahmin_et(sinyal)
        y_true[idx] = gercek_no
        tahmin_adi = cikti["sinif_adi"]
        y_pred[idx] = siniflar.index(tahmin_adi) if tahmin_adi in siniflar else -1
        toplam_ms_list.append(cikti["toplam_ms"])
        model_ms_list.append(cikti["model_ms"])
        on_isleme_ms_list.append(cikti["on_isleme_ms"])

    macro_f1, ekler = macro_f1_ve_ekler(y_true, y_pred, siniflar)
    toplam_arr = np.asarray(toplam_ms_list, dtype=np.float64)
    ort_ms = float(np.mean(toplam_arr))
    p95_ms = float(np.percentile(toplam_arr, 95))
    fps = 1000.0 / ort_ms if ort_ms > 0 else 0.0

    ekler["model_ort_ms"] = round(float(np.mean(model_ms_list)), 4)
    ekler["on_isleme_ort_ms"] = round(float(np.mean(on_isleme_ms_list)), 4)
    ekler["tidl_aktif"] = 1.0 if siniflandirici.aktif_saglayici == "tidl" else 0.0

    sonuc = {
        "metrik_adi": "Macro-F1",
        "metrik_degeri": round(macro_f1, 6),
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(ort_ms, 4),
        "gecikme_p95_ms": round(p95_ms, 4),
        "ornek_sayisi": len(veriler),
        "ek_metrikler": ekler,
    }

    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"Sağlayıcı={siniflandirici.aktif_saglayici} | Örnek={len(veriler)} | "
        f"Macro-F1={macro_f1:.4f} | Accuracy={ekler['accuracy']:.4f} | "
        f"Ort={ort_ms:.3f} ms (model={ekler['model_ort_ms']:.3f} ms) | p95={p95_ms:.3f} ms | FPS={fps:.1f}"
    )


if __name__ == "__main__":
    main()
