"""Canlı kamera demosu (iskelet). degerlendir.sh tarafından KULLANILMAZ.

Akış: kare -> hareket kapısı (kare farkı) -> model -> olasılıklarda EMA -> 3 ardışık
uyumlu karede karar (histerezis) -> ekrana karar metni. Sahne değişince durum sıfırlanır.

Kullanım: python3 src/canli.py [--kamera 0] [--model model/model.onnx]
TODO işaretli yerler kartta doldurulacak.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import karar  # noqa: E402
import onisleme  # noqa: E402
from degerlendir import oturum_ac  # noqa: E402

HAREKET_ESIGI = 8.0      # TODO: ortalama mutlak kare farkı eşiği, ışık kutusunda ayarla
SAHNE_DEGISIM = 25.0     # TODO: bu farkın üstü = sahne değişti, durumu sıfırla
EMA_ALFA = 0.4
HISTEREZIS = 3           # kararın değişmesi için gereken ardışık uyumlu kare sayısı


def main() -> int:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--kamera", type=int, default=0)  # TODO: MIPI CSI için GStreamer boru hattı gerekebilir
    kok = Path(__file__).resolve().parent.parent
    ap.add_argument("--model", type=Path, default=kok / "model" / "model.onnx")
    ap.add_argument("--siniflar", type=Path, default=kok / "test-seti" / "siniflar.txt")
    ap.add_argument("--esik", type=Path, default=kok / "model" / "esik.json")
    a = ap.parse_args()

    siniflar = [s.strip() for s in a.siniflar.read_text(encoding="utf-8").splitlines() if s.strip()]
    ayar = karar.esik_yukle(a.esik)
    oturum, saglayici = oturum_ac(a.model, kok / "model" / "artifacts")
    girdi = oturum.get_inputs()[0].name
    kap = cv2.VideoCapture(a.kamera)
    if not kap.isOpened():
        print("HATA: kamera açılamadı", file=sys.stderr)
        return 1

    onceki = None
    ema = None
    aday, sayac, kesin = None, 0, "bekleniyor"
    while True:
        ok, kare = kap.read()
        if not ok:
            break
        gri = cv2.cvtColor(cv2.resize(kare, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        fark = float(np.mean(np.abs(gri - onceki))) if onceki is not None else 0.0
        onceki = gri
        if fark > SAHNE_DEGISIM:
            ema, aday, sayac, kesin = None, None, 0, "bekleniyor"  # sahne değişti: sıfırla
        if fark > HAREKET_ESIGI or ema is None:  # TODO: hareket kapısı mantığını sahada doğrula
            rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            logit = oturum.run(None, {girdi: onisleme.dizi_hazirla(rgb)})[0].reshape(-1)[: len(siniflar)]
            p = karar.olasilik(logit, ayar["T"])
            ema = p if ema is None else EMA_ALFA * p + (1 - EMA_ALFA) * ema
            e = float(karar.enerji(logit, ayar["T"]))
            tahmin = siniflar[int(np.argmax(ema))]
            metin = karar.karar_ver(tahmin, e, ayar["esik"])
            if metin == aday:
                sayac += 1
            else:
                aday, sayac = metin, 1
            if sayac >= HISTEREZIS:
                kesin = metin
        cv2.putText(kare, f"{kesin} [{saglayici}]", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("canli", kare)  # TODO: ekransız kartta imshow yerine HDMI/çıktı yolu
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    kap.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
