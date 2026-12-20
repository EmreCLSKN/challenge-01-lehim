"""Takip katmanı: karelerden gelen tespitleri izlere (kimlikli nesnelere) bağlar.

Yalnızca numpy kullanır; kartta da olduğu gibi çalışır.

Her karede yapılanlar:
  1. Her izin bu karede nerede olacağı tahmin edilir (son konum + hız x geçen süre).
  2. Tespitler tahminlerle eşleştirilir: önce kutuların örtüşmesine (IoU) bakılır,
     örtüşme yoksa merkezler arası mesafeye bakılır. Yalnızca aynı sınıf eşleşir.
  3. Eşleşen iz güncellenir, eşleşmeyen tespit yeni (aday) iz olur,
     eşleşmeyen izin kayıp sayacı artar.
  4. Yanlış alarm filtresi: bir iz son `pencere` karenin en az `gereken` tanesinde
     görülürse onaylanır ve ancak o zaman kullanıcıya gösterilen kimliği alır.
  5. Uzun süre görülmeyen izler silinir.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np


def iou(a, b):
    """İki kutunun örtüşme oranı: kesişim alanı / birleşim alanı (0..1)."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    kesisim = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    alan_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    alan_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    birlesim = alan_a + alan_b - kesisim
    return kesisim / birlesim if birlesim > 0 else 0.0


def merkez(kutu):
    return np.array([(kutu[0] + kutu[2]) / 2, (kutu[1] + kutu[3]) / 2], dtype=np.float32)


def gen_yuk(kutu):
    """Kutunun genişliği ve yüksekliği (piksel)."""
    return float(max(0.0, kutu[2] - kutu[0])), float(max(0.0, kutu[3] - kutu[1]))


def boyut(kutu):
    """Kutunun ölçeği: alanın karekökü (piksel). Drone dönünce genişlikten daha kararlı."""
    return float(np.sqrt(max(0.0, kutu[2] - kutu[0]) * max(0.0, kutu[3] - kutu[1])))


@dataclass
class Iz:
    ic_kimlik: int  # her ize verilen iç numara (adaylar dahil)
    sinif: int
    kutu: np.ndarray  # son ölçülen kutu
    skor: float
    son_zaman: float  # son görüldüğü an (saniye)
    hiz: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))  # merkez hızı, piksel/sn
    gecmis: deque = field(default_factory=deque)  # (zaman, genişlik, yükseklik): yaklaşma analizi için
    gorulme: deque = field(default_factory=deque)  # son karelerde görüldü mü (True/False)
    kayip: int = 0  # art arda kaç karedir görülmedi
    kimlik: int | None = None  # kullanıcıya gösterilen numara; yalnızca onaylanınca verilir

    @property
    def onayli(self):
        return self.kimlik is not None

    def tahmini_kutu(self, zaman):
        kayma = self.hiz * (zaman - self.son_zaman)
        return self.kutu + np.array([kayma[0], kayma[1], kayma[0], kayma[1]], dtype=np.float32)


class Takipci:
    def __init__(self, pencere=10, gereken=6, max_kayip=15, aday_max_kayip=3,
                 iou_esik=0.1, mesafe_katsayi=1.5, gecmis_sn=3.0, skor_esik=0.0, boyut_olcer=None):
        # boyut_olcer: kutu -> (genişlik, yükseklik); yaklaşma geçmişine yazılan boyut.
        # Varsayılan piksel boyutu; kalibrasyon.AcisalBoyut verilirse açısal (dönmeden bağımsız).
        self.boyut_olcer = boyut_olcer or gen_yuk
        self.skor_esik = skor_esik  # bunun altındaki tespitler yok sayılır (0 = hepsi kullanılır)
        self.pencere = pencere  # filtre penceresi (kare)
        self.gereken = gereken  # onay için pencerede gereken görülme sayısı
        self.max_kayip = max_kayip  # onaylı iz kaç kare görülmezse silinir
        self.aday_max_kayip = aday_max_kayip  # aday iz kaç kare görülmezse silinir
        self.iou_esik = iou_esik
        self.mesafe_katsayi = mesafe_katsayi  # örtüşme yoksa: merkez mesafesi < katsayı x boyut
        self.gecmis_sn = gecmis_sn  # yaklaşma analizi için tutulan geçmiş (saniye)
        self.izler: list[Iz] = []
        self._sonraki_ic = 1
        self._sonraki_kimlik = 1

    def _puan(self, iz, tespit, zaman):
        """Eşleşme puanı: IoU varsa IoU; yoksa yakınlığa göre iou_esik'ten küçük bir puan; uymuyorsa 0."""
        if iz.sinif != tespit.sinif:
            return 0.0
        tahmin = iz.tahmini_kutu(zaman)
        o = iou(tahmin, tespit.kutu)
        if o >= self.iou_esik:
            return o
        sinir = self.mesafe_katsayi * max(boyut(tahmin), boyut(tespit.kutu), 1.0)
        mesafe = float(np.linalg.norm(merkez(tahmin) - merkez(tespit.kutu)))
        if mesafe < sinir:
            return self.iou_esik * (1.0 - mesafe / sinir)
        return 0.0

    def guncelle(self, tespitler, zaman):
        if self.skor_esik > 0:
            tespitler = [t for t in tespitler if t.skor >= self.skor_esik]
        # 1-2) Bütün (iz, tespit) çiftlerinin puanları; en yüksek puandan başlayarak açgözlü eşleştirme
        ciftler = []
        for i, iz in enumerate(self.izler):
            for j, t in enumerate(tespitler):
                p = self._puan(iz, t, zaman)
                if p > 0:
                    ciftler.append((p, i, j))
        ciftler.sort(reverse=True)
        eslesen_iz, eslesen_tespit = {}, set()
        for p, i, j in ciftler:
            if i in eslesen_iz or j in eslesen_tespit:
                continue
            eslesen_iz[i] = j
            eslesen_tespit.add(j)

        # 3) Güncelleme
        for i, iz in enumerate(self.izler):
            if i in eslesen_iz:
                t = tespitler[eslesen_iz[i]]
                dt = zaman - iz.son_zaman
                if dt > 0:
                    yeni_hiz = (merkez(t.kutu) - merkez(iz.kutu)) / dt
                    iz.hiz = 0.5 * iz.hiz + 0.5 * yeni_hiz  # titremeyi azaltmak için yumuşatma
                iz.kutu, iz.skor, iz.son_zaman, iz.kayip = t.kutu, t.skor, zaman, 0
                iz.gecmis.append((zaman, *self.boyut_olcer(t.kutu)))
                iz.gorulme.append(True)
            else:
                iz.kayip += 1
                iz.gorulme.append(False)
            while len(iz.gorulme) > self.pencere:
                iz.gorulme.popleft()
            while iz.gecmis and iz.gecmis[0][0] < zaman - self.gecmis_sn:
                iz.gecmis.popleft()

        for j, t in enumerate(tespitler):
            if j not in eslesen_tespit:
                yeni = Iz(self._sonraki_ic, t.sinif, t.kutu, t.skor, zaman)
                yeni.gecmis.append((zaman, *self.boyut_olcer(t.kutu)))
                yeni.gorulme.append(True)
                self.izler.append(yeni)
                self._sonraki_ic += 1

        # 4) Onay: son `pencere` karenin en az `gereken` tanesinde görüldüyse
        for iz in self.izler:
            if not iz.onayli and sum(iz.gorulme) >= self.gereken:
                iz.kimlik = self._sonraki_kimlik
                self._sonraki_kimlik += 1

        # 5) Silme
        self.izler = [
            iz for iz in self.izler
            if iz.kayip <= (self.max_kayip if iz.onayli else self.aday_max_kayip)
        ]
        return self.izler
