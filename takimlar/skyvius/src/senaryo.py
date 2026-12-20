"""Takipçi kıyası için senaryolar: doğru cevabı bilinen nesne hareketleri + benzetimli tespitçi.

Kamera ve model gerekmez. Her senaryo:
  - gerçek nesneler (drone, balon): her karede doğru kutu, görünürlük, varsa gerçek TTC
  - o nesnelerden üretilen tespit listeleri: tespitçinin kusurlarıyla birlikte

Benzetimli tespitçi gerçek YOLO çıktısının bozuk yanlarını taklit eder:
  - Kutu titremesi: merkez ve boyutta, hedef boyutuna oranlı gürültü
  - Skor: küçük hedefte düşük, yavaş değişen bir "zorluk" süreci yüzünden ardışık karelerde
    birlikte iner/çıkar. Böylece kayıplar tek tük değil ARDIŞIK gelir (gerçekte olduğu gibi)
    ve eşiğin altına düşen kareler düşük skorlu tespit olarak yine listede bulunur
    (ByteTrack gibi düşük skorları kullanan takipçiler için).
  - Yanlış tespitler: rastgele kısa ömürlü kırıntılar, aynı yerde tekrar eden sabit yanlış
    tespitler (bina/ağaç), balonun ara sıra drone sanılması
  - Kapanma: nesne görünmezken tespit yok
  - Kare atlama ve zaman damgası oynaması: boru hattının kamerada bayat kare atmasını taklit eder

Gerçek model çıktısıyla kıyas için `kayittan_senaryo()`: tespit_kaydet.py'nin kaydettiği
.npz dosyasını (gerçek tespitler + doğru cevap) aynı biçimde senaryoya çevirir.
"""
from dataclasses import dataclass, field

import numpy as np

from tespit import Tespit

DRONE, BALON = 0, 1


@dataclass
class Nesne:
    """Doğru cevabı bilinen bir nesne. Diziler kare sayısı uzunluğunda."""
    no: int
    sinif: int
    kutular: np.ndarray  # (N, 4) x1, y1, x2, y2
    gorunur: np.ndarray  # (N,) bool: görüntüde ve kapanmamış
    ttc: np.ndarray | None = None  # (N,) gerçek çarpışma süresi (sn); yaklaşmıyorsa None


@dataclass
class Senaryo:
    ad: str
    aciklama: str
    zamanlar: np.ndarray  # (N,) saniye
    gen: int
    yuk: int
    nesneler: list[Nesne]
    tespitler: list[list[Tespit]]  # her kare için tespit listesi
    ttc_beklenen: float | None = None  # yaklaşan drone'un çarpışma anı (alarm gecikmesi için)
    notlar: dict = field(default_factory=dict)


@dataclass
class TespitciModeli:
    """Benzetimli tespitçinin kusurları. Varsayılanlar meta8_n'nin 720p'deki davranışına yakın
    seçildi (kaba; gerçek değerler tespit_kaydet.py ile ölçülüp buraya yazılabilir)."""
    konum_gurultu: float = 0.04  # merkez gürültüsü, hedef boyutunun oranı (σ)
    konum_taban: float = 0.5  # merkez gürültüsünün alt sınırı (piksel, σ)
    boyut_ortak: float = 0.035  # iki kenarı birlikte büyüten/küçülten gürültü (log σ)
    boyut_kenar: float = 0.025  # her kenara ayrı gürültü (log σ)
    skor_kucuk: float = 6.0  # bu boyutta (px) ortalama skor tabana iner
    skor_buyuk: float = 40.0  # bu boyutta ve üstünde ortalama skor tavana çıkar
    skor_taban: float = 0.18
    skor_tavan: float = 0.88
    skor_anlik: float = 0.08  # karelere bağımsız skor gürültüsü (σ)
    zorluk_bellek: float = 0.85  # yavaş "zorluk" sürecinin bir kareden ötekine kalan kısmı
    zorluk_gurultu: float = 0.07  # zorluk sürecinin her kare eklenen gürültüsü (σ)
    min_skor: float = 0.10  # tespitçinin çıktı verdiği en düşük skor (ByteTrack için düşük eşik)
    kirinti_orani: float = 0.3  # kare başına ortalama rastgele yanlış tespit sayısı
    kirinti_skor: tuple = (0.10, 0.42)
    balon_drone_sanilma: float = 0.08  # balon karesinin drone olarak çıkma olasılığı


def _kutu(cx, cy, w, h):
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1).astype(np.float32)


def _ortalama_skor(boyut, m: TespitciModeli):
    q = np.clip((boyut - m.skor_kucuk) / (m.skor_buyuk - m.skor_kucuk), 0.0, 1.0)
    return m.skor_taban + (m.skor_tavan - m.skor_taban) * q


def _zamanlar(sure, fps, rng, kare_atlama, zaman_oynama):
    """Nominal kare zamanları; bir kısmı atılır (boru hattı bayat kareyi atar), damgalar oynar."""
    t = np.arange(int(sure * fps)) / fps
    tut = rng.random(len(t)) >= kare_atlama
    tut[0] = True
    t = t[tut] + rng.normal(0, zaman_oynama, tut.sum())
    return np.maximum.accumulate(t)  # zaman geriye gitmesin


def tespitleri_uret(nesneler, zamanlar, gen, yuk, rng, m: TespitciModeli,
                    sabit_yanlislar=(), kamera_kayma=None):
    """Gerçek nesnelerden kare kare tespit listesi üretir.

    sabit_yanlislar: [(cx, cy, boyut, görülme_olasılığı, ortalama_skor), ...] — aynı yerde
        tekrar eden yanlış drone tespitleri (bina köşesi, ağaç dalı).
    kamera_kayma: (N, 2) kamera hareketi yüzünden bütün sahnenin kayması (piksel). Gerçek
        nesnelerin kutularına zaten eklenmiş olmalı; burada yalnızca sabit yanlışlara uygulanır.
    """
    n = len(zamanlar)
    zorluk = {o.no: 0.0 for o in nesneler}
    cikti = []
    for k in range(n):
        liste = []
        for o in nesneler:
            z = zorluk[o.no] = m.zorluk_bellek * zorluk[o.no] + rng.normal(0, m.zorluk_gurultu)
            if not o.gorunur[k]:
                continue
            x1, y1, x2, y2 = o.kutular[k]
            w, h = x2 - x1, y2 - y1
            s = np.sqrt(w * h)
            skor = _ortalama_skor(s, m) + z + rng.normal(0, m.skor_anlik)
            if skor < m.min_skor:
                continue
            ortak = rng.normal(0, m.boyut_ortak)
            w2 = w * np.exp(ortak + rng.normal(0, m.boyut_kenar))
            h2 = h * np.exp(ortak + rng.normal(0, m.boyut_kenar))
            sk = m.konum_gurultu * s + m.konum_taban
            cx = (x1 + x2) / 2 + rng.normal(0, sk)
            cy = (y1 + y2) / 2 + rng.normal(0, sk)
            sinif = o.sinif
            if sinif == BALON and rng.random() < m.balon_drone_sanilma:
                sinif = DRONE
            liste.append(Tespit(_kutu(cx, cy, w2, h2), float(min(skor, 0.99)), sinif))
        for (cx, cy, s, p, ort) in sabit_yanlislar:
            if rng.random() < p:
                dx, dy = kamera_kayma[k] if kamera_kayma is not None else (0.0, 0.0)
                skor = float(np.clip(ort + rng.normal(0, 0.08), m.min_skor, 0.95))
                cx2 = cx + dx + rng.normal(0, 0.05 * s)
                cy2 = cy + dy + rng.normal(0, 0.05 * s)
                liste.append(Tespit(_kutu(cx2, cy2, s * 1.2, s * 0.8), skor, DRONE))
        for _ in range(rng.poisson(m.kirinti_orani)):
            s = rng.uniform(8, 30)
            liste.append(Tespit(_kutu(rng.uniform(0, gen), rng.uniform(0, yuk), s * 1.2, s * 0.8),
                                float(rng.uniform(*m.kirinti_skor)), DRONE))
        rng.shuffle(liste)
        cikti.append(liste)
    return cikti


def _nesne(no, sinif, cx, cy, s, gen, yuk, en_boy=1.5, kapanma=(), zamanlar=None, ttc=None):
    """Merkez / ölçek dizilerinden Nesne. s = √(gen×yük). Kapanma: [(t1, t2), ...] saniye."""
    w, h = s * np.sqrt(en_boy), s / np.sqrt(en_boy)
    kutular = _kutu(cx, cy, w, h)
    gorunur = (cx > 0) & (cx < gen) & (cy > 0) & (cy < yuk)
    for t1, t2 in kapanma:
        gorunur &= ~((zamanlar >= t1) & (zamanlar < t2))
    return Nesne(no, sinif, kutular, gorunur, ttc)


# --------------------------------------------------------------------------- senaryolar
# Her senaryo fonksiyonu (rng, model, fps, kare_atlama, zaman_oynama) alır, Senaryo döndürür.
GEN, YUK = 1280, 720


def yaklasma(rng, m, fps, atla, oyna):
    """yaklasma_videosu.py'nin hareketi: 42 px'ten başlayıp T=6 sn'de çarpışacak drone, yana kayıyor."""
    T = 6.0
    t = _zamanlar(T * 0.88, fps, rng, atla, oyna)
    s = 42.0 * T / (T - t)
    cx = GEN * 0.34 + GEN * 0.16 * t / (T * 0.88)
    cy = YUK * 0.33 + YUK * 0.05 * np.sin(2 * np.pi * t / 3.1)
    o = _nesne(1, DRONE, cx, cy, s, GEN, YUK, zamanlar=t, ttc=T - t)
    return Senaryo("yaklasma", "tek drone, T=6 sn'de çarpışma, 42→350 px", t, GEN, YUK, [o],
                   tespitleri_uret([o], t, GEN, YUK, rng, m), ttc_beklenen=T)


def uzak_titrek(rng, m, fps, atla, oyna):
    """Uzakta (10-16 px) yavaş geçen drone: skor sık sık eşiğin altına iner, kimlik kopmaya yatkın."""
    t = _zamanlar(10.0, fps, rng, atla, oyna)
    s = 10.0 + 6.0 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 7.0))
    cx = 200 + 60 * t
    cy = 260 + 25 * np.sin(2 * np.pi * t / 4.0)
    o = _nesne(1, DRONE, cx, cy, s, GEN, YUK)
    return Senaryo("uzak_titrek", "uzak küçük drone (10-16 px), skor eşik çevresinde", t, GEN, YUK, [o],
                   tespitleri_uret([o], t, GEN, YUK, rng, m))


def kapanma(rng, m, fps, atla, oyna):
    """Yana uçan drone iki kez kapanıyor: 0,6 sn ve 1,0 sn. Kimlik korunmalı."""
    t = _zamanlar(10.0, fps, rng, atla, oyna)
    cx = 150 + 100 * t
    cy = 360 + 40 * np.sin(2 * np.pi * t / 5.0)
    s = np.full_like(t, 36.0)
    o = _nesne(1, DRONE, cx, cy, s, GEN, YUK, kapanma=[(3.0, 3.6), (6.0, 7.0)], zamanlar=t)
    return Senaryo("kapanma", "drone 0,6 sn + 1,0 sn görünmüyor", t, GEN, YUK, [o],
                   tespitleri_uret([o], t, GEN, YUK, rng, m))


def kesisme(rng, m, fps, atla, oyna):
    """Aynı boyutta iki drone ters yönden gelip ortada kesişiyor: kimlik takası riski."""
    t = _zamanlar(8.0, fps, rng, atla, oyna)
    s = np.full_like(t, 32.0)
    a = _nesne(1, DRONE, 200 + 110 * t, 330 + 4 * t, s, GEN, YUK)
    b = _nesne(2, DRONE, 1080 - 110 * t, 380 - 4 * t, s, GEN, YUK)
    return Senaryo("kesisme", "iki drone ters yönde kesişiyor", t, GEN, YUK, [a, b],
                   tespitleri_uret([a, b], t, GEN, YUK, rng, m))


def hizli_manevra(rng, m, fps, atla, oyna):
    """Küçük (20 px) drone 500 px/sn hızla zikzak çiziyor: kareler arası örtüşme (IoU) ~0."""
    t = _zamanlar(8.0, fps, rng, atla, oyna)
    hiz, donus, pay = 500.0, 0.7, 60.0
    cx, cy = np.zeros_like(t), np.zeros_like(t)
    x, y, aci, son_donus = 640.0, 360.0, rng.uniform(0, 2 * np.pi), 0.0
    for k in range(len(t)):
        if k:
            if t[k] - son_donus >= donus:  # her 0,7 sn'de 60-150° sert dönüş
                aci += rng.choice([-1, 1]) * rng.uniform(np.pi / 3, 5 * np.pi / 6)
                son_donus = t[k]
            dt = t[k] - t[k - 1]
            x, y = x + hiz * np.cos(aci) * dt, y + hiz * np.sin(aci) * dt
            if not pay < x < GEN - pay:  # kenardan sek
                aci = np.pi - aci
                x = np.clip(x, pay, GEN - pay)
            if not pay < y < YUK - pay:
                aci = -aci
                y = np.clip(y, pay, YUK - pay)
        cx[k], cy[k] = x, y
    s = np.full_like(t, 20.0)
    o = _nesne(1, DRONE, cx, cy, s, GEN, YUK)
    return Senaryo("hizli_manevra", "20 px drone, 500 px/sn, 0,7 sn'de bir yön değiştiriyor", t, GEN, YUK,
                   [o], tespitleri_uret([o], t, GEN, YUK, rng, m))


def kalabalik(rng, m, fps, atla, oyna):
    """Yavaş yaklaşan drone + iki balon + sabit yanlış tespitler + bol kırıntı: yanlış iz/alarm."""
    t = _zamanlar(12.0, fps, rng, atla, oyna)
    T = 16.0
    d = _nesne(1, DRONE, 500 + 15 * t, 300 + 10 * np.sin(t), 30.0 * T / (T - t), GEN, YUK,
               zamanlar=t, ttc=T - t)
    b1 = _nesne(2, BALON, 900 - 20 * t, 200 + 5 * t, np.full_like(t, 34.0), GEN, YUK, en_boy=0.8)
    # Yaklaşan balon: drone sanıldığı karelerde sahte YAKLASMA alarmı üretmeye çalışır
    b2 = _nesne(3, BALON, 300 + 5 * t, 500 - 3 * t, 25.0 * 10.0 / (10.0 - 0.6 * t), GEN, YUK, en_boy=0.8)
    m2 = TespitciModeli(**{**m.__dict__, "kirinti_orani": 0.8})
    sabit = [(1100, 600, 22, 0.55, 0.33), (150, 120, 16, 0.45, 0.30)]
    return Senaryo("kalabalik", "drone + 2 balon + 2 sabit yanlış + bol kırıntı", t, GEN, YUK, [d, b1, b2],
                   tespitleri_uret([d, b1, b2], t, GEN, YUK, rng, m2, sabit_yanlislar=sabit))


def kamera_hareketi(rng, m, fps, atla, oyna):
    """Kamera hareketli platformda: bütün sahne sarsıntı + ani dönüşlerle kayıyor.
    Hedef ve yanlışlar görüntüde birlikte kayar; sabit hızlı tahmin yanılır."""
    T = 8.0
    t = _zamanlar(T * 0.85, fps, rng, atla, oyna)
    n = len(t)
    adim = np.diff(t, prepend=t[0])
    # Platform dönüşü: 1,5 sn'de bir yön değiştiren 250 px/sn kaydırma + kare başına sarsıntı
    vx = 250 * np.sign(np.sin(2 * np.pi * t / 3.0) + 1e-9)
    vy = 120 * np.sin(2 * np.pi * t / 2.3)
    kayma = np.stack([np.cumsum(vx * adim), np.cumsum(vy * adim)], axis=1)
    kayma += rng.normal(0, 6.0, (n, 2))
    kayma -= kayma.mean(axis=0)
    s = 30.0 * T / (T - t)
    cx = 640 + 40 * t + kayma[:, 0]
    cy = 360 + kayma[:, 1]
    cx = 640 + 560 * np.tanh((cx - 640) / 560)
    cy = 360 + 320 * np.tanh((cy - 360) / 320)
    o = _nesne(1, DRONE, cx, cy, s, GEN, YUK, zamanlar=t, ttc=T - t)
    sabit = [(900, 500, 20, 0.5, 0.32)]
    return Senaryo("kamera_hareketi", "hareketli platform: sahne 250 px/sn kayıyor + 6 px sarsıntı", t,
                   GEN, YUK, [o], tespitleri_uret([o], t, GEN, YUK, rng, m, sabit, kayma), ttc_beklenen=T)


SENARYOLAR = {f.__name__: f for f in
              (yaklasma, uzak_titrek, kapanma, kesisme, hizli_manevra, kalabalik, kamera_hareketi)}


def senaryo_uret(ad, tohum=0, fps=25.0, kare_atlama=0.03, zaman_oynama=0.002, model=None):
    """fps=25: kartta ana.py'nin ölçülen uçtan uca hızı. kare_atlama: kamerada bayat kare atılması."""
    rng = np.random.default_rng(tohum)
    return SENARYOLAR[ad](rng, model or TespitciModeli(), fps, kare_atlama, zaman_oynama)


# --------------------------------------------------------------------------- gerçek kayıt
def kayittan_senaryo(yol):
    """tespit_kaydet.py'nin .npz dosyasından senaryo: gerçek model tespitleri + doğru cevap."""
    d = np.load(yol, allow_pickle=False)
    zamanlar = d["zaman"]
    n = len(zamanlar)
    bas = d["kare_basi"]  # her karenin tespit dizisindeki başlangıcı (n+1 uzunlukta)
    tespitler = [[Tespit(d["kutu"][i].astype(np.float32), float(d["skor"][i]), int(d["sinif"][i]))
                  for i in range(bas[k], bas[k + 1])] for k in range(n)]
    g = d["gercek"]  # (n, 6): t px py gen yuk ttc  (yaklasma_videosu.py biçimi)
    kutular = np.stack([g[:, 1], g[:, 2], g[:, 1] + g[:, 3], g[:, 2] + g[:, 4]], axis=1).astype(np.float32)
    o = Nesne(1, DRONE, kutular, np.ones(n, bool), g[:, 5])
    T = float(g[0, 5] + g[0, 0])
    return Senaryo(f"kayit:{str(d['ad'])}", "gerçek model tespitleri (yaklasma videosu)",
                   zamanlar, int(d["gen"]), int(d["yuk"]), [o], tespitler, ttc_beklenen=T)
