"""Tekrar ölçümlerinde aynı model, veri, etiket sırası ve kalite değerini doğrula."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from core import GRID, STATES, THRESHOLD
from evaluate import dataset_digest, stats


def check(folder, expected=None, *, root=ROOT):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))
    summary, details = read("sonuc.json"), read("ayrinti.json")
    data = root / "test-seti"
    model = root / "model" / "yerli-yerinde.onnx"
    conditions = [
        (details["model_sha256"] == sha256(model.read_bytes()).hexdigest(), "Model özeti farklı."),
        (details["test_sha256"] == dataset_digest(data), "Test seti özeti farklı."),
        (details["esik"] == THRESHOLD, "Karar eşiği farklı."),
        (details["siniflar"] == list(STATES), "Sınıf sırası farklı."),
        (expected is None or details["motor"] == expected, "Beklenen motor kullanılmamış."),
        (summary["metrik_adi"] == "Hata makro F1", "Metrik adı farklı."),
    ]
    for ok, message in conditions:
        if not ok:
            raise ValueError(message)
    truth = {p.stem: list(map(int, p.read_text(encoding="utf-8").split()))
             for p in sorted((data / "etiketler").glob("*.txt"))}
    pred = details["tahminler"]
    if not truth or truth.keys() != pred.keys() or summary["ornek_sayisi"] != len(truth):
        raise ValueError("Örnek kimlikleri veya sayısı farklı.")
    for table in (truth, pred):
        for key, values in table.items():
            if len(values) != len(GRID) or any(type(x) is not int or x not in range(4) for x in values):
                raise ValueError(f"Geçersiz sınıf dizisi ({key}).")
    values, cm = stats(list(truth.values()), [pred[key] for key in truth])
    if cm != details["matris"]:
        raise ValueError("Karışıklık matrisi tahminlerle uyuşmuyor.")
    for key, value in values.items():
        got = summary["metrik_degeri"] if key == "hata_makro_f1" else summary["ek_metrikler"][key]
        if not isclose(got, value, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Raporlanan değer tahminlerden hesaplanamıyor ({key}).")
    return pred, {
        "motor": details["motor"], "sistem": details["sistem"], "mimari": details["mimari"],
        "cift": len(truth), "hata_makro_f1": values["hata_makro_f1"],
        "kacan_kit": values["kacan_kit"], "yanlis_alarm": values["yanlis_alarm"],
        "p95_ms": summary["gecikme_p95_ms"],
        "hata_gozleri": {key: [slot for slot, t, p in zip(GRID, truth[key], pred[key]) if t != p]
                         for key in truth if truth[key] != pred[key]},
    }


def compare_reports(reference, candidate, expected=None, *, root=ROOT):
    base, _ = check(reference, root=root)
    other, report = check(candidate, expected, root=root)
    differs = {key: [name for name, a, b in zip(GRID, row, other[key]) if a != b]
               for key, row in base.items() if row != other[key]}
    report["degisen_goz"] = sum(map(len, differs.values()))
    report["degisen_ciftler"] = differs
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aday", type=Path, help="sonuc.json ve ayrinti.json içeren dizin")
    parser.add_argument("--referans", type=Path, default=ROOT / "docs" / "olcum-pc")
    parser.add_argument("--motor", choices=["opencv", "tidl"])
    parser.add_argument("--birebir", action="store_true", help="Tek bir tahmin farkında bile hata ver")
    args = parser.parse_args()
    try:
        motor = {"opencv": "OpenCV CPU", "tidl": "TIDL EP"}.get(args.motor)
        report = compare_reports(args.referans, args.aday, motor)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 1 if args.birebir and report["degisen_goz"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
