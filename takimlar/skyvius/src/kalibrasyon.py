"""Kamera kalibrasyonuyla kutu boyutunu açısal boyuta çevirir (yaklaşma hesabı için).

Neden gerekli?
  Yaklaşma süresi kutu boyutunun zamana göre değişiminden hesaplanır. Ama aynı drone,
  kamera dönüp drone görüntünün kenarına kaydığında da büyük görünür: perspektif ve lens
  bozulması yüzünden. See3CAM_24CUG + kullandığımız lens (73,6° çapraz görüş açısı) için,
  merkezde 60 px görünen bir nesne sağ kenarın ortasında ~86 x 71 px, köşede ~87 x 77 px
  görünür. Kamera dönerken bu büyüme sahte "yaklaşıyor" kararı üretir.

  Nesnenin açısal boyutu ise kameranın dönmesiyle değişmez; yalnızca mesafeyle değişir.
  Bu modül kutunun kenar orta noktalarını kalibrasyonla bozulmasız ışın yönlerine çevirir,
  aradaki açıyı ölçer ve sonucu "merkezde kaç piksel olurdu" (2·f·tan(θ/2)) olarak verir.
  Görüntü merkezinde sonuç piksel boyutuna eşittir; piksel cinsinden eşikler aynen kullanılır.

Kalibrasyon dosyası (np.savez): K (3x3), bozulma (1x5), cozunurluk (gen, yuk).
Yalnızca aynı kamera, lens, odak ve çözünürlük kipinde geçerlidir.
"""
from pathlib import Path

import cv2
import numpy as np

VARSAYILAN = Path(__file__).with_name("kalibrasyon_see3cam_1280x720.npz")


class AcisalBoyut:
    def __init__(self, yol=VARSAYILAN):
        d = np.load(str(yol), allow_pickle=False)
        self.K = np.asarray(d["K"], dtype=np.float64)
        self.bozulma = np.asarray(d["bozulma"], dtype=np.float64)
        self.cozunurluk = tuple(int(v) for v in d["cozunurluk"])
        self.fx, self.fy = float(self.K[0, 0]), float(self.K[1, 1])
        self.yol = str(yol)

    def uygun_mu(self, genislik, yukseklik):
        """Kalibrasyon bu kare boyutu için yapılmış mı? (Başka kipte kamera kırpabilir.)"""
        return (int(genislik), int(yukseklik)) == self.cozunurluk

    def __call__(self, kutu):
        """[x1, y1, x2, y2] piksel -> (genişlik, yükseklik), merkez-eşdeğer piksel."""
        x1, y1, x2, y2 = (float(v) for v in kutu)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        p = np.array([[x1, cy], [x2, cy], [cx, y1], [cx, y2]], dtype=np.float64).reshape(-1, 1, 2)
        n = cv2.undistortPoints(p, self.K, self.bozulma).reshape(-1, 2)
        v = np.hstack([n, np.ones((4, 1))])
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        aci_gen = float(np.arccos(np.clip(v[0] @ v[1], -1.0, 1.0)))
        aci_yuk = float(np.arccos(np.clip(v[2] @ v[3], -1.0, 1.0)))
        return 2 * self.fx * np.tan(aci_gen / 2), 2 * self.fy * np.tan(aci_yuk / 2)
