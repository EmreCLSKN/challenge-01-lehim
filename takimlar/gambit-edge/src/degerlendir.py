#!/usr/bin/env python3
"""test-seti/ üzerinde kare sınıflandırıcıyı ölçer ve sonuc.json yazar.

Biçim: test-seti/siniflar.txt (satır başına bir sınıf) + test-seti/goruntuler/<sinif>/*.jpg.
Her görüntü bir karenin kesitidir (128x128, karenin çevresinde yarım kare bağlam).
Dosya adı `<tahta>_<kare>.jpg` ise (ör. t07_e4.jpg) 64 karesi tam olan tahtalar için
`tahta_tam_dogruluk` da hesaplanır.

Ana metrik kare_dogrulugu (13 sınıf doğruluğu): hamle tespiti kare okumalarına dayandığı için
uygulamanın başarısını en doğrudan bu belirler. Sınıflar dengesiz (boş kareler çok) olduğundan
makro F1 de raporlanır. Hızlandırıcı varsa aynı model CPU'da da çalıştırılıp karşılaştırılır.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import KareSiniflandirici  # noqa: E402
from tahta import SINIFLAR  # noqa: E402


def oku(test_seti: Path):
    siniflar = [s.strip() for s in (test_seti / "siniflar.txt").read_text().splitlines() if s.strip()]
    bilinmeyen = set(siniflar) - set(SINIFLAR)
    if bilinmeyen:
        raise SystemExit(f"siniflar.txt'de modelin bilmediği sınıflar: {bilinmeyen}")
    ornekler = []
    for s in siniflar:
        for f in sorted((test_seti / "goruntuler" / s).glob("*.jpg")):
            ornekler.append((f, SINIFLAR.index(s)))
    return ornekler


def olc(model: KareSiniflandirici, ornekler, isinma: int = 5):
    goruntuler = [cv2.imread(str(f)) for f, _ in ornekler]
    model.olasiliklar(goruntuler[:isinma])  # ilk çalıştırma yavaş olabilir
    t = time.perf_counter()
    p = model.olasiliklar(goruntuler)
    toplam = time.perf_counter() - t
    return p.argmax(axis=1), np.array(model.son_sureler), toplam


def metrikler(tahmin, gercek, ornekler):
    dogru = tahmin == gercek
    f1ler = []
    sinif_dogruluk = {}
    for i, s in enumerate(SINIFLAR):
        tp = int(((tahmin == i) & (gercek == i)).sum())
        fp = int(((tahmin == i) & (gercek != i)).sum())
        fn = int(((tahmin != i) & (gercek == i)).sum())
        if tp + fn == 0:
            continue
        f1ler.append(2 * tp / max(2 * tp + fp + fn, 1))
        sinif_dogruluk[s] = round(tp / (tp + fn), 4)
    tahtalar = defaultdict(list)
    for (f, _), d in zip(ornekler, dogru):
        if "_" in f.stem:
            tahtalar[f.stem.rsplit("_", 1)[0]].append(d)
    tam = [all(v) for v in tahtalar.values() if len(v) == 64]
    return {
        "kare_dogrulugu": float(dogru.mean()),
        "makro_f1": float(np.mean(f1ler)),
        "sinif_dogrulugu": sinif_dogruluk,
        "tahta_tam_dogruluk": float(np.mean(tam)) if tam else None,
        "tam_tahta_sayisi": len(tam),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--sonuc", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--cpu-karsilastir", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    ornekler = oku(a.test_seti)
    gercek = np.array([k for _, k in ornekler])
    kw = {"dizin": a.model} if a.model else {}
    model = KareSiniflandirici(**kw)
    tahmin, sureler, toplam = olc(model, ornekler)
    m = metrikler(tahmin, gercek, ornekler)
    # ek_metrikler yalnızca "ad -> sayı" olabilir (olcum/calistir.py): iç içe sözlük ve metin yok.
    ek = {k: v for k, v in m.items()
          if k not in ("kare_dogrulugu", "sinif_dogrulugu") and v is not None}
    for s, d in m["sinif_dogrulugu"].items():
        ek[f"sinif_dogrulugu_{s}"] = d
    ek["tidl_kullanildi"] = 1 if model.saglayici == "TIDL" else 0
    # gecikme tek kare (1 kesit) içindir; bir tahta 64 kesittir
    ek["tahta_basina_gecikme_ms"] = round(float(sureler.mean()) * 64, 2)

    if model.saglayici == "TIDL" and a.cpu_karsilastir:
        cpu = KareSiniflandirici(**kw, cpu=True)
        t_cpu, s_cpu, _ = olc(cpu, ornekler)
        ek["cpu_kare_dogrulugu"] = float((t_cpu == gercek).mean())
        ek["cpu_gecikme_ort_ms"] = round(float(s_cpu.mean()), 3)
        ek["cpu_fps"] = round(1000 / float(s_cpu.mean()), 2)
        ek["hizlanma_tidl_cpu"] = round(float(s_cpu.mean() / sureler.mean()), 2)

    sonuc = {
        "metrik_adi": "kare_dogrulugu",
        "metrik_degeri": round(m["kare_dogrulugu"], 4),
        "fps": round(len(ornekler) / toplam, 2),
        "gecikme_ort_ms": round(float(sureler.mean()), 3),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 3),
        "ornek_sayisi": len(ornekler),
        "ek_metrikler": ek,
    }
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2))
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
