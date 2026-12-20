"""Bir videodaki gerçek model tespitlerini kaydeder; takipçiler sonra bu kayıtla kıyaslanır.

Model bir kez çalışır, bütün takipçiler aynı tespitleri görür (kartta root gerektiren tek adım bu).
Tespitler DÜŞÜK eşikle (varsayılan 0,10) kaydedilir ki düşük skorları kullanan takipçiler
(ByteTrack) de denenebilsin; düşük skorları kullanmayan takipçi kendi eşiğiyle eler.

Doğru cevap olarak yaklasma_videosu.py'nin yazdığı <video>.gercek.txt kullanılır.

Kartta:
  sudo -E bash -c 'source /opt/t3-edgeai-env; python3 tespit_kaydet.py \\
      ../model/meta8_n \\
      yaklasma.mp4 yaklasma_tespit.npz'
Sonra (root gerekmez):
  python3 kiyas_takip.py --kayit yaklasma_tespit.npz
"""
import argparse
import os

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description="Video tespitlerini .npz'ye kaydet")
    p.add_argument("model", help="derlenmiş model klasörü (TIDL) ya da .pt dosyası")
    p.add_argument("video")
    p.add_argument("cikis", help="yazılacak .npz")
    p.add_argument("--esik", type=float, default=0.10, help="kayıt eşiği (düşük tutun)")
    p.add_argument("--imgsz", type=int, default=640, help="yalnızca .pt için")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()

    if os.path.isdir(a.model):
        from tespit_tidl import TidlTespitci
        tespitci = TidlTespitci(a.model, esik=a.esik, cpu=a.cpu)
    else:
        from tespit import UltralyticsTespitci
        tespitci = UltralyticsTespitci(a.model, imgsz=a.imgsz, esik=a.esik)

    gercek_yol = a.video + ".gercek.txt"
    if not os.path.exists(gercek_yol):
        raise SystemExit(f"doğru cevap dosyası yok: {gercek_yol}")
    gercek = np.loadtxt(gercek_yol, ndmin=2)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    kutu, skor, sinif, kare_basi, zaman = [], [], [], [0], []
    gen = yuk = 0
    k = 0
    while k < len(gercek):
        ok, kare = cap.read()
        if not ok:
            break
        yuk, gen = kare.shape[:2]
        for t in tespitci(kare):
            kutu.append(t.kutu)
            skor.append(t.skor)
            sinif.append(t.sinif)
        kare_basi.append(len(skor))
        zaman.append(k / fps)
        k += 1
    cap.release()

    np.savez_compressed(
        a.cikis, ad=os.path.basename(a.video), gen=gen, yuk=yuk,
        zaman=np.array(zaman), kare_basi=np.array(kare_basi),
        kutu=np.array(kutu, dtype=np.float32).reshape(-1, 4),
        skor=np.array(skor, dtype=np.float32), sinif=np.array(sinif, dtype=np.int32),
        gercek=gercek[:k])
    print(f"{k} kare, {len(skor)} tespit (eşik {a.esik}) -> {a.cikis}")


if __name__ == "__main__":
    main()
