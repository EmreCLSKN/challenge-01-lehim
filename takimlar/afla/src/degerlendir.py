#!/usr/bin/env python3
"""test-seti/ üzerinde AFLA modelini çalıştırır ve sonuc.json yazar.

Test seti T3 "Sınıflandırma" biçimindedir:
    test-seti/siniflar.txt              temiz, supheli (bu sırayla, 0'dan)
    test-seti/goruntuler/temiz/*.jpg
    test-seti/goruntuler/supheli/*.jpg

Ana metrik "supheli" sınıfı için F2 skorudur (gerekçesi README'de). Görüntü adı "gercek_" ya da
"sentetik_" ile başlıyorsa metrikler bu iki alt küme için ayrıca hesaplanır.

Kullanım (kart üzerinde, root):
    python3 src/degerlendir.py --test-seti test-seti --cikti cikti --cpu-karsilastir
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from afla_t3 import metrikler  # noqa: E402
from afla_t3.siniflandirici import TIDL, Siniflandirici  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png"}


def ornekleri_oku(test_seti: Path) -> tuple[list[str], list[tuple[Path, int]]]:
    siniflar = [s.strip() for s in (test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines()
                if s.strip()]
    ornekler = []
    for no, sinif in enumerate(siniflar):
        for yol in sorted((test_seti / "goruntuler" / sinif).glob("*")):
            if yol.suffix.lower() in UZANTILAR:
                ornekler.append((yol, no))
    if not ornekler:
        raise SystemExit(f"{test_seti}/goruntuler altında görüntü yok")
    return siniflar, ornekler


def calistir(model: Siniflandirici, goruntuler: list[np.ndarray]):
    model.isin()
    tahminler, sureler, cikarim = [], [], []
    for bgr in goruntuler:
        t = model.tahmin(bgr)
        tahminler.append(t)
        sureler.append(t.toplam_ms)
        cikarim.append(t.cikarim_ms)
    return tahminler, np.array(sureler), np.array(cikarim)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-seti", type=Path, default=Path("test-seti"))
    ap.add_argument("--cikti", type=Path, default=Path("cikti"))
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcıyı kullanma, yalnız CPU")
    ap.add_argument("--artifacts", default="artifacts",
                    help="model/ altındaki TIDL klasörü: varsayılan artifacts (8 bit)")
    ap.add_argument("--cpu-karsilastir", action="store_true",
                    help="TIDL ölçümünden sonra aynı seti yalnız CPU ile de çalıştır")
    args = ap.parse_args()
    args.cikti.mkdir(parents=True, exist_ok=True)

    siniflar, ornekler = ornekleri_oku(args.test_seti)
    supheli_no = siniflar.index("supheli")
    goruntuler = []
    for yol, _ in ornekler:
        bgr = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"okunamadı: {yol}")
        goruntuler.append(bgr)
    print(f"{len(ornekler)} örnek okundu ({', '.join(siniflar)})")

    model = Siniflandirici(hizlandirici=not args.cpu, artifacts=args.artifacts)
    print(f"Çalışma yolu: {model.saglayici}")
    tahminler, sureler, cikarim = calistir(model, goruntuler)

    gercek = [int(no == supheli_no) for _, no in ornekler]
    tahmin = [int(t.sinif == "supheli") for t in tahminler]
    skor = [t.p_supheli for t in tahminler]
    m = metrikler.hesapla(gercek, tahmin, skor)

    ek = {k: round(v, 4) for k, v in m.items() if k != "f2" and v == v}  # NaN'leri at
    ek["tidl_kullanildi"] = float(model.saglayici == TIDL)
    ek["tidl_bit"] = float(json.loads((Path(__file__).resolve().parents[1] / "model" / (
        "tidl_derleme" + args.artifacts.removeprefix("artifacts") + ".json")).read_text(
        encoding="utf-8")).get("bit", 0)) if model.saglayici == TIDL else 0.0
    ek["cikarim_ort_ms"] = round(float(cikarim.mean()), 3)
    ek["on_isleme_ort_ms"] = round(float((sureler - cikarim).mean()), 3)
    ek["supheli_esigi"] = model.esik

    # gerçek / sentetik alt kümeler
    for onek in ("gercek", "sentetik"):
        secili = [i for i, (yol, _) in enumerate(ornekler) if yol.name.startswith(onek + "_")]
        if secili and len(secili) < len(ornekler):
            alt = metrikler.hesapla([gercek[i] for i in secili], [tahmin[i] for i in secili],
                                    [skor[i] for i in secili])
            ek[f"{onek}_f2"] = round(alt["f2"], 4)
            ek[f"{onek}_duyarlilik"] = round(alt["duyarlilik"], 4)
            ek[f"{onek}_yanlis_ret_orani"] = round(alt["yanlis_ret_orani"], 4)
            ek[f"{onek}_ornek_sayisi"] = float(len(secili))

    # TIDL ile yalnız CPU karşılaştırması: hız kazanımı ve tahmin uyumu
    if args.cpu_karsilastir and model.saglayici == TIDL:
        cpu = Siniflandirici(hizlandirici=False)
        cpu_tahminler, cpu_sureler, cpu_cikarim = calistir(cpu, goruntuler)
        cpu_tahmin = [int(t.sinif == "supheli") for t in cpu_tahminler]
        cm = metrikler.hesapla(gercek, cpu_tahmin, [t.p_supheli for t in cpu_tahminler])
        ek["cpu_f2"] = round(cm["f2"], 4)
        ek["cpu_fps"] = round(1000 / float(cpu_sureler.mean()), 2)
        ek["cpu_cikarim_ort_ms"] = round(float(cpu_cikarim.mean()), 3)
        ek["tidl_hizlanma_cikarim"] = round(float(cpu_cikarim.mean() / cikarim.mean()), 2)
        ek["tidl_cpu_tahmin_uyumu"] = round(float(np.mean(np.array(cpu_tahmin) == np.array(tahmin))), 4)
        ek["tidl_cpu_olasilik_farki_ort"] = round(float(np.mean(np.abs(
            np.array([t.p_supheli for t in cpu_tahminler]) - np.array(skor)))), 4)

    with open(args.cikti / "tahminler.csv", "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["dosya", "gercek", "tahmin", "p_supheli", "cikarim_ms", "toplam_ms"])
        for (yol, no), t in zip(ornekler, tahminler):
            yaz.writerow([f"{siniflar[no]}/{yol.name}", siniflar[no], t.sinif, f"{t.p_supheli:.4f}",
                          f"{t.cikarim_ms:.3f}", f"{t.toplam_ms:.3f}"])

    sonuc = {
        "metrik_adi": "F2 (supheli sinifi)",
        "metrik_degeri": round(m["f2"], 4),
        "fps": round(1000 / float(sureler.mean()), 2),
        "gecikme_ort_ms": round(float(sureler.mean()), 3),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 3),
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": ek,
    }
    (args.cikti / "sonuc.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
