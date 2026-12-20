"""Şerit ve yol segmentasyonu modelini test-seti/ üzerinde çalıştırıp sonuc.json yazar.

Model: MiniUNet (v8, g=24), girdi 640x360 BGR (0-255, normalizasyon modelin içinde),
çıktı 160x90 sınıf haritası (ArgMax modelin içinde). Kartta TIDL hızlandırıcısında çalışır.

Metrik: mIoU, tam çözünürlükte (640x360). Model çıktısı en yakın komşu ile 640x360'a büyütülür;
maskede 255 olan pikseller hesaba katılmaz. Bir sınıf, test setinin tamamında ne etikette ne
tahminde hiç yoksa ortalamaya girmez.

Kullanım:
  python3 src/degerlendir.py --test-seti test-seti --model model/v8_g24.onnx --sonuc cikti/sonuc.json
  Yalnız CPU (hızlandırıcısız karşılaştırma ya da bilgisayarda deneme): --cpu
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ISINMA = 10


def oturum_ac(model: Path, cpu: bool):
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 1, 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if cpu:
        return ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"]), "CPU"
    tidl = model.with_name(model.stem + "_tidl")
    if "TIDLExecutionProvider" not in ort.get_available_providers():
        raise SystemExit("TIDLExecutionProvider yok; kartta referans ortamda çalıştırın ya da --cpu verin")
    oturum = ort.InferenceSession(
        str(model), so, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
        provider_options=[{"tidl_tools_path": "null", "artifacts_folder": str(tidl), "core_number": 1}, {}])
    return oturum, "TIDL"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test-seti", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--sonuc", type=Path, required=True)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()

    siniflar = [s.strip() for s in (a.test_seti / "siniflar.txt").read_text().splitlines() if s.strip()]
    goruntuler = sorted((a.test_seti / "goruntuler").glob("*.png"))
    if not goruntuler:
        raise SystemExit("test-seti/goruntuler/ boş")

    oturum, hizlandirici = oturum_ac(a.model, a.cpu)
    giris = oturum.get_inputs()[0].name

    def calistir(x):
        return oturum.run(None, {giris: x})[0]

    ilk = cv2.imread(str(goruntuler[0]))
    for _ in range(ISINMA):
        calistir(ilk.transpose(2, 0, 1)[None].astype(np.float32))

    k = len(siniflar)
    karisiklik = np.zeros((k, k), np.int64)  # satır: etiket, sütun: tahmin
    sureler = []
    for yol in goruntuler:
        goruntu = cv2.imread(str(yol))
        maske = cv2.imread(str(a.test_seti / "maskeler" / yol.name), cv2.IMREAD_GRAYSCALE)
        if goruntu is None or maske is None or maske.shape != goruntu.shape[:2]:
            raise SystemExit(f"okunamadı ya da boyut uyuşmuyor: {yol.name}")
        x = goruntu.transpose(2, 0, 1)[None].astype(np.float32)
        t = time.perf_counter()
        y = calistir(x)
        sureler.append((time.perf_counter() - t) * 1000)
        tahmin = (y[0, 0] if y.shape[1] == 1 else y[0].argmax(0)).astype(np.uint8)
        tahmin = cv2.resize(tahmin, (maske.shape[1], maske.shape[0]), interpolation=cv2.INTER_NEAREST)
        gecerli = maske != 255
        karisiklik += np.bincount(maske[gecerli].astype(np.int64) * k + tahmin[gecerli],
                                  minlength=k * k).reshape(k, k)

    kesisim = np.diag(karisiklik)
    birlesim = karisiklik.sum(0) + karisiklik.sum(1) - kesisim
    iou = {siniflar[i]: float(kesisim[i] / birlesim[i]) for i in range(k) if birlesim[i] > 0}
    miou = float(np.mean(list(iou.values())))
    sureler = np.array(sureler)

    sonuc = {
        "metrik_adi": "mIoU",
        "metrik_degeri": round(miou, 4),
        "fps": round(float(1000 / sureler.mean()), 1),
        "gecikme_ort_ms": round(float(sureler.mean()), 2),
        "gecikme_p95_ms": round(float(np.percentile(sureler, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": {
            **{f"iou_{ad}": round(v, 4) for ad, v in iou.items()},
            "piksel_dogrulugu": round(float(kesisim.sum() / karisiklik.sum()), 4),
            "tidl_hizlandirici": 1 if hizlandirici == "TIDL" else 0,
        },
    }
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2))
    print(f"{hizlandirici}: {json.dumps(sonuc, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
