"""Takılabilir takipçi arayüzü: farklı takip algoritmaları aynı yerden seçilir.

ana.py, analiz.py ve ölçüm düzeneği (kiyas_takip.py) takipçiyi yalnızca bu sözleşmeden görür:

    takipci = takipci_olustur("basit", skor_esik=0.30, pencere=10, gereken=6)
    izler = takipci.guncelle(tespitler, zaman)   # her karede bir kez, zaman saniye cinsinden

Bir takipçinin uyması gerekenler
--------------------------------
`guncelle(tespitler: list[Tespit], zaman: float) -> list[Iz]`
    Dönen her iz `takip.Iz` (ya da alt sınıfı) olmalı. Analiz katmanı şu alanları okur:
      ic_kimlik  : her ize verilen iç numara (adaylar dahil), iz yaşadıkça değişmez
      kimlik     : kullanıcıya gösterilen numara; onaylanınca verilir, sonra değişmez (None = aday)
      onayli     : kimlik is not None
      sinif, skor: son eşleşen tespitin sınıfı ve skoru
      kutu       : bu karede çizilecek kutu [x1, y1, x2, y2] (ölçülen ya da filtrelenmiş)
      kayip      : art arda kaç karedir eşleşmedi (0 = bu karede görüldü). ana.py ve alarm
                   yalnızca kayip == 0 olan izleri kullanır.
      gecmis     : deque[(zaman, genişlik, yükseklik)] — yaklaşma / TTC hesabının girdisi
      son_zaman  : son eşleştiği an

`dusuk_esik` (sınıf özniteliği, isteğe bağlı)
    Takipçi `skor_esik`in altındaki tespitleri de kullanıyorsa (ör. ByteTrack'in ikinci
    eşleştirme turu) tespitçinin en az bu eşikle çalışması gerekir. ana.py tespitçi eşiğini
    min(--esik, dusuk_esik) yapar; yüksek/düşük ayrımını takipçi kendisi yapar.
    Tanımlı değilse tespitçi --esik ile çalışır (bugünkü davranış).

`skor_esik` (kurucu parametresi)
    "Güvenilir tespit" eşiği. Ölçüm düzeneği bütün takipçilere aynı (düşük eşikli) tespit
    listesini verir; düşük skorları kullanmayan takipçi bunları bu eşikle kendisi eler.

Yeni bir algoritma eklemek: sınıfı yazıp aşağıdaki TAKIPCILER sözlüğüne bir satır ekleyin.
"""
from takip import Takipci


def _basit(**ayar):
    return Takipci(**ayar)


def _kf(sinif, **sabit):
    def kur(**ayar):
        from takip_kf import ByteTrack, KalmanKapili, OcSort  # noqa: F401  (yalnızca seçilince yüklenir)
        return {"ByteTrack": ByteTrack, "OcSort": OcSort, "KalmanKapili": KalmanKapili}[sinif](**{**ayar, **sabit})
    return kur


# ad -> (kurucu, kısa açıklama)
TAKIPCILER = {
    "basit": (_basit, "mevcut: açgözlü IoU + mesafe yedeği, EMA hız, M-of-N onay"),
    "bytetrack": (_kf("ByteTrack"), "Kalman + iki tur (yüksek, sonra düşük skor) + mesafe yedeği"),
    "bytetrack_f": (_kf("ByteTrack", gecmis_kaynak="filtre"), "bytetrack, TTC'ye filtrelenmiş boyut verir"),
    "bytetrack_fo": (_kf("ByteTrack", gecmis_kaynak="filtre", dusuk_aday=False),
                     "bytetrack_f + düşük skor yalnızca onaylı izi sürdürür (aday izi değil)"),
    "bytetrack_saf": (_kf("ByteTrack", mesafe_yedegi=False), "ByteTrack, yalnızca IoU (özgün hâli)"),
    "ocsort": (_kf("OcSort"), "Kalman + yön tutarlılığı + son gözlemle kurtarma + ORU"),
    "kalman": (_kf("KalmanKapili"), "Kalman + Mahalanobis kapısı (outlier reddi) + düşük skor + kilit önlemi"),
    "kalman_f": (_kf("KalmanKapili", gecmis_kaynak="filtre"), "kalman, TTC'ye filtrelenmiş boyut verir"),
}


def takipci_adlari():
    return list(TAKIPCILER)


def takipci_olustur(ad, **ayar):
    """Adı verilen takipçiyi kurar. Tanımadığı ayarları sessizce yutmaz: TypeError verir."""
    if ad not in TAKIPCILER:
        raise ValueError(f"bilinmeyen takipçi '{ad}'. Seçenekler: {', '.join(TAKIPCILER)}")
    kurucu, _ = TAKIPCILER[ad]
    return kurucu(**ayar)
