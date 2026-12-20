"""Kalman filtreli takipçiler: ByteTrack, OC-SORT ve Mahalanobis kapılı Kalman.

Yalnızca numpy kullanır (kartta scipy/lap yok); atama için küçük bir Macar algoritması içerir.
Üçü de takip.Iz döndürür ve takipciler.py'deki sözleşmeye uyar. Ortak noktaları:

  Kalman filtresi   Durum [cx, cy, gen, yük, vx, vy, vgen, vyük], sabit hız modeli.
                    Kareler arası süre değişken (boru hattı kare atar), bu yüzden geçiş ve
                    süreç gürültüsü her adımda gerçek dt ile kurulur. Gürültüler hedef boyutuyla
                    ölçeklenir: 15 px'lik drone ile 300 px'lik drone aynı ayarla izlenir.
  Onay              Mevcut takipçiyle aynı yanlış alarm filtresi: son `pencere` karenin en az
                    `gereken` tanesinde eşleşen iz kimlik alır. Böylece kıyasta fark yalnızca
                    eşleştirme ve hareket modelinden gelir.
  Mesafe yedeği     Küçük ve hızlı drone'da ardışık kutular hiç örtüşmeyebilir (IoU = 0).
                    IoU tabanlı eşleştirmelere, örtüşme yokken merkez yakınlığına bakan yedek
                    eklendi (mevcut takipçideki gibi). `mesafe_yedegi=False` saf hâlidir.
  Boyut kapısı (üçünde de) Eşleşen tespitin boyutu öngörüden aykırıysa (Mahalanobis, 2 sd,
              %99) filtre yalnızca konumla güncellenir ve ölçüm TTC geçmişine yazılmaz. Tek
              karelik kırıntı/yanlış kutu TTC'yi bükerek sahte YAKLASMA alarmı üretiyordu.
  Çıktı             `kutu` filtrelenmiş kutudur (ekranda daha az titrer). `gecmis`e varsayılan
                    olarak HAM ölçüm yazılır: analiz.py'nin TTC doğrusu bağımsız ölçüm hatası
                    varsayar, filtrelenmiş değerler bu varsayımı bozar. `gecmis_kaynak="filtre"`
                    filtrelenmiş boyutu yazar (kıyasta `kalman_f`).

Algoritmalar
  ByteTrack   1) bütün izler × yüksek skorlu tespitler (IoU), 2) eşleşmeyen ve son karede
              görülmüş izler × DÜŞÜK skorlu tespitler (daha sıkı IoU). Yeni iz yalnızca
              skor_esik + 0,1 üstündeki tespitten açılır.
  OC-SORT     1) IoU + yön tutarlılığı (izin gözlemlerden hesaplanan hareket yönü ile tespite
              giden yön ne kadar uyumlu), 2) eşleşmeyen izlerin SON GÖZLEMİ × kalan tespitler
              (kapanmadan dönen hedefi tahmin kaymış olsa da yakalar). Kayıptan dönen izde
              filtre, aradaki karelere doğrusal sanal gözlemlerle yeniden güncellenir (ORU).
  Kalman      1) merkezin Mahalanobis uzaklığı (ölçümün tahminden sapması, filtrenin
              belirsizliğine göre); ki-kare eşiğini aşan tespit o ize hiç bağlanamaz (outlier reddi),
              2) son karede görülen izler × düşük skorlu tespitler (daha sıkı kapı),
              3) kilitlenme önlemi: art arda 2 kare hiçbir şey kapıdan geçmezse ortak
              kurtarma adımı devreye girer (aşağıda).
  Kurtarma    (üçünde de) Bu karede eşleşmeyen onaylı iz, son görüldüğü yerin yakınındaki
              tespiti alabilir; iz kaybolduktan sonra o tespitten doğmuş aday silinir. Sert
              dönüşte sabit hızlı tahmin yanılınca kimliğin yeni bir adaya geçmesini önler.
"""
import copy
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from takip import Iz

# Ki-kare eşikleri, 4 serbestlik derecesi (cx, cy, gen, yük)
KIKARE_4 = {0.95: 9.4877, 0.99: 13.2767, 0.999: 18.4668}
# 2 serbestlik derecesi (gen, yük): boyut tutarlılık kapısı
KIKARE_2 = {0.95: 5.9915, 0.99: 9.2103, 0.999: 13.8155}


# --------------------------------------------------------------------------- yardımcılar
def xywh(kutu):
    x1, y1, x2, y2 = (float(v) for v in kutu)
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, 1.0), max(y2 - y1, 1.0)])


def xywh_dizi(kutular):
    """(m, 4) xyxy -> (m, 4) xywh."""
    k = np.asarray(kutular, dtype=np.float64).reshape(-1, 4)
    return np.stack([(k[:, 0] + k[:, 2]) / 2, (k[:, 1] + k[:, 3]) / 2,
                     np.maximum(k[:, 2] - k[:, 0], 1.0), np.maximum(k[:, 3] - k[:, 1], 1.0)], 1)


def xyxy(z):
    cx, cy, w, h = z[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dtype=np.float32)


def iou_matris(a, b):
    """a: (n, 4), b: (m, 4) xyxy -> (n, m) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    bir = alan_a[:, None] + alan_b[None, :] - kes
    return np.where(bir > 0, kes / np.maximum(bir, 1e-9), 0.0)


def puan_matris(a, b, iou_min, mesafe_katsayi, max_boyut_orani=2.0):
    """Eşleşme puanı (büyük iyi, 0 = eşleşemez). IoU >= iou_min ise IoU; değilse ve
    mesafe_katsayi > 0 ise merkez yakınlığına göre iou_min'den küçük bir puan (mesafe yedeği).
    Mesafe yedeği boyutları max_boyut_orani katından fazla farklı kutuları eşleştirmez:
    36 px'lik izin yanındaki 13 px'lik kırıntı geçmişe girerse TTC doğrusu "hızla büyüyor"
    sanıp yanlış alarm üretiyordu."""
    u = iou_matris(a, b)
    if mesafe_katsayi <= 0 or u.size == 0:
        return np.where(u >= iou_min, u, 0.0)
    ma = np.stack([(a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2], 1)
    mb = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    d = np.linalg.norm(ma[:, None, :] - mb[None, :, :], axis=2)
    sa = np.sqrt(np.clip((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1, None))
    sb = np.sqrt(np.clip((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1, None))
    sinir = mesafe_katsayi * np.maximum(sa[:, None], sb[None, :])
    oran = np.maximum(sa[:, None], sb[None, :]) / np.minimum(sa[:, None], sb[None, :])
    yedek = np.where((d < sinir) & (oran <= max_boyut_orani), iou_min * (1 - d / sinir), 0.0)
    return np.where(u >= iou_min, u, yedek)


def macar(maliyet):
    """Macar algoritması: toplam maliyeti en küçük atama. inf = yasak.
    Dönüş: [(satır, sütun), ...] — yasak hücreye düşen atamalar dönmez."""
    C = np.asarray(maliyet, dtype=float)
    if C.size == 0:
        return []
    ters = C.shape[0] > C.shape[1]
    if ters:
        C = C.T
    gecerli = np.isfinite(C)
    if not gecerli.any():
        return []
    buyuk = (np.abs(C[gecerli]).max() + 1.0) * C.size + 1.0
    A = np.where(gecerli, C, buyuk).tolist()
    n, m = len(A), len(A[0])
    INF = float("inf")
    u, v, p, yol = [0.0] * (n + 1), [0.0] * (m + 1), [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        p[0], j0 = i, 0
        minv, kul = [INF] * (m + 1), [False] * (m + 1)
        while True:
            kul[j0] = True
            i0, delta, j1 = p[j0], INF, 0
            satir = A[i0 - 1]
            for j in range(1, m + 1):
                if not kul[j]:
                    c = satir[j - 1] - u[i0] - v[j]
                    if c < minv[j]:
                        minv[j], yol[j] = c, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if kul[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = yol[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    cift = []
    for j in range(1, m + 1):
        if p[j]:
            r, c = p[j] - 1, j - 1
            if gecerli[r, c]:
                cift.append((c, r) if ters else (r, c))
    return cift


# --------------------------------------------------------------------------- Kalman filtresi
@dataclass
class KfAyar:
    ivme: float = 6.0  # merkezin ivme gürültüsü: boyut x bu (px/sn², σ). Manevra toleransı
    boy_ivme: float = 1.5  # kenarların ivme gürültüsü: kenar x bu (px/sn², σ)
    olcum_konum: float = 0.05  # ölçüm gürültüsü, merkez: boyut x bu + taban (px, σ)
    olcum_taban: float = 0.7
    olcum_boyut: float = 0.05  # ölçüm gürültüsü, kenar: kenar x bu (px, σ)
    ilk_hiz: float = 12.0  # yeni izde hızın belirsizliği: boyut x bu (px/sn, σ). 4'te hızlı
    #                        hedefin ikinci tespiti kapı dışında kalıp iz hiç onaylanamıyordu
    ilk_boy_hiz: float = 0.5  # yeni izde kenar hızının belirsizliği: kenar x bu (px/sn, σ)


class KalmanKutu:
    """Tek kutu için sabit hızlı Kalman filtresi. Ölçüm: [cx, cy, gen, yük].

    Dört eksen (cx, cy, gen, yük) birbirinden bağımsızdır: geçiş, süreç gürültüsü ve ölçüm
    gürültüsü eksen eksen ayrışır, aradaki tek bağ gürültülerin hedef boyutuyla ölçeklenmesi.
    Bu yüzden 8x8'lik filtre dört ayrı 2x2 filtreye eşittir; her eksenin kovaryansı
    p11 (konum), p12 (konum-hız), p22 (hız) dizilerinde tutulur. Kartta matris çarpımlarından
    ~10 kat hızlı, sonuç aynı.
    """
    __slots__ = ("a", "x", "p11", "p12", "p22", "t")

    def __init__(self, kutu, zaman, ayar: KfAyar):
        self.a = ayar
        z = xywh(kutu)
        s = np.sqrt(z[2] * z[3])
        self.x = np.concatenate([z, np.zeros(4)])  # [cx, cy, gen, yük, vx, vy, vgen, vyük]
        self.p11 = (2 * self.r_std(z)) ** 2
        self.p12 = np.zeros(4)
        self.p22 = np.array([ayar.ilk_hiz * s, ayar.ilk_hiz * s,
                             ayar.ilk_boy_hiz * z[2], ayar.ilk_boy_hiz * z[3]]) ** 2
        self.t = zaman

    def r_std(self, z):
        """Ölçüm gürültüsü (σ, px). z: (..., 4) — tek ölçüm ya da ölçüm dizisi."""
        z = np.asarray(z, dtype=np.float64)
        s = np.sqrt(np.maximum(z[..., 2] * z[..., 3], 1.0))
        k = self.a.olcum_konum * s + self.a.olcum_taban
        return np.stack([k, k, self.a.olcum_boyut * z[..., 2] + 0.5, self.a.olcum_boyut * z[..., 3] + 0.5], -1)

    def durum(self):
        return (self.x.copy(), self.p11.copy(), self.p12.copy(), self.p22.copy(), self.t)

    def geri_yukle(self, d):
        x, p11, p12, p22, t = d
        self.x, self.p11, self.p12, self.p22, self.t = x.copy(), p11.copy(), p12.copy(), p22.copy(), t

    def tahmin(self, zaman, boy_hizi_dondur=False):
        dt = zaman - self.t
        if dt <= 0:
            return
        x = self.x
        if boy_hizi_dondur:  # kayıptayken boyut hızı sürdürülmez (kutu sonsuza büyümesin)
            x[6:8] = 0.0
        w, h = x[2], x[3]
        s = np.sqrt(w * h)
        q = np.array([self.a.ivme * s, self.a.ivme * s, self.a.boy_ivme * w, self.a.boy_ivme * h]) ** 2
        # ayrık beyaz ivme modeli (G = [dt²/2, dt]) ile eksen başına 2x2 kovaryans yayılımı
        self.p11 = self.p11 + 2 * dt * self.p12 + dt * dt * self.p22 + q * dt ** 4 / 4
        self.p12 = self.p12 + dt * self.p22 + q * dt ** 3 / 2
        self.p22 = self.p22 + q * dt * dt
        x[:4] += dt * x[4:]
        x[2] = max(x[2], 1.0)
        x[3] = max(x[3], 1.0)
        self.t = zaman

    def mahalanobis2_coklu(self, z, eksen=4):
        """Bu iz ile ölçümler arasındaki Mahalanobis uzaklığının karesi. z: (m, 4) xywh -> (m,).
        eksen=2: yalnızca merkez (cx, cy); eksen=4: merkez + boyut."""
        S = (self.p11 + self.r_std(z) ** 2)[:, :eksen]
        y = (z - self.x[:4])[:, :eksen]
        return (y * y / S).sum(-1)

    def mahalanobis2(self, kutu):
        return float(self.mahalanobis2_coklu(xywh(kutu)[None, :])[0])

    def boyut_mahalanobis2(self, kutu):
        """Ölçülen (gen, yük)'ün öngörülen boyuttan sapması (Mahalanobis², 2 serbestlik)."""
        z = xywh(kutu)
        S = self.p11[2:4] + self.r_std(z)[2:4] ** 2
        y = z[2:4] - self.x[2:4]
        return float((y * y / S).sum())

    def guncelle(self, kutu, yalniz_konum=False):
        """yalniz_konum: boyutu aykırı ölçümde yalnızca cx, cy güncellenir; boyut tahminle sürer."""
        z = xywh(kutu)
        S = self.p11 + self.r_std(z) ** 2
        k1, k2 = self.p11 / S, self.p12 / S  # Kalman kazancı (konum, hız)
        if yalniz_konum:
            k1, k2 = k1.copy(), k2.copy()
            k1[2:4] = k2[2:4] = 0.0
        y = z - self.x[:4]
        self.x[:4] += k1 * y
        self.x[4:] += k2 * y
        p11, p12, p22 = self.p11, self.p12, self.p22
        self.p11 = (1 - k1) * p11
        self.p12 = (1 - k1) * p12
        self.p22 = p22 - k2 * p12
        self.x[2] = max(self.x[2], 1.0)
        self.x[3] = max(self.x[3], 1.0)

    def kutu(self):
        return xyxy(self.x)


# --------------------------------------------------------------------------- iz ve temel takipçi
@dataclass(eq=False)
class KfIz(Iz):
    kf: KalmanKutu | None = None
    son_gozlem: np.ndarray | None = None  # son eşleşen ham kutu
    gozlemler: deque = field(default_factory=deque)  # (zaman, ham kutu): OC-SORT yön hesabı
    kayip_zamanlari: list = field(default_factory=list)  # kayıptayken geçen kare zamanları (ORU)
    anlik: tuple | None = None  # son gözlemdeki filtre durumu, KalmanKutu.durum() (ORU)
    onceki_kayip: int = 0  # bu karenin eşleştirmesinden önceki kayıp sayısı
    dogum: float = 0.0  # izin açıldığı an
    boyut_red: int = 0  # art arda kaç ölçümün boyutu aykırı bulundu


class KfTakipci:
    """Kalman filtreli takipçilerin ortak yaşam döngüsü. Alt sınıf yalnızca `_eslestir` yazar."""
    dusuk_esik = None  # düşük skorları kullanan alt sınıf tanımlar

    def _gecmis_boyutu(self, kutu, gen, yuk):
        if self.boyut_olcer is None:
            return float(gen), float(yuk)
        return self.boyut_olcer(kutu)

    def __init__(self, pencere=10, gereken=6, max_kayip=25, aday_max_kayip=3, skor_esik=0.3,
                 yeni_iz_esik=None, gecmis_sn=3.0, gecmis_kaynak="olcum", mesafe_yedegi=True,
                 mesafe_katsayi=1.5, kf_ayar=None, kurtarma=True, kurtarma_bekle=0,
                 kurtarma_hiz=30.0, kurtarma_sinir=3.0, kurtarma_boyut=1.3, kurtarma_buyume=0.3,
                 boyut_kapi=0.99, boyut_red_sinir=5, boyut_olcer=None):
        # boyut_olcer: kutu -> (genişlik, yükseklik); yaklaşma geçmişine yazılan boyut (bkz.
        # kalibrasyon.AcisalBoyut). None: piksel boyutu. Takipçinin kendi kapıları pikselle çalışır.
        self.boyut_olcer = boyut_olcer
        self.pencere, self.gereken = pencere, gereken
        self.max_kayip, self.aday_max_kayip = max_kayip, aday_max_kayip  # 25 kare ≈ 25 fps'te 1 sn
        self.skor_esik = skor_esik
        self.yeni_iz_esik = skor_esik if yeni_iz_esik is None else yeni_iz_esik
        self.gecmis_sn, self.gecmis_kaynak = gecmis_sn, gecmis_kaynak
        self.mesafe_katsayi = mesafe_katsayi if mesafe_yedegi else 0.0
        self.kf_ayar = kf_ayar or KfAyar()
        # Son gözlemden kurtarma (bkz. _kurtar): arama yarıçapı = mesafe_katsayi x boyut +
        # min(kurtarma_hiz x boyut x geçen süre, kurtarma_sinir x boyut)
        self.kurtarma, self.kurtarma_bekle = kurtarma, kurtarma_bekle
        self.kurtarma_hiz, self.kurtarma_sinir = kurtarma_hiz, kurtarma_sinir
        # Boyut tutarlılığı: beklenen boyut = son boyut, izin kaybolmadan önceki KENDİ büyüme
        # hızıyla ileri taşınır (durağan iz ~1 kat, yaklaşan iz hızla büyür).
        # |log(tespit / beklenen)| <= log(kurtarma_boyut) + kurtarma_buyume x geçen süre
        self.kurtarma_boyut, self.kurtarma_buyume = kurtarma_boyut, kurtarma_buyume
        # Boyut tutarlılık kapısı (TTC'yi korur): eşleşen tespitin boyutu öngörüden aykırıysa
        # filtre yalnızca konumla güncellenir ve ölçüm TTC geçmişine yazılmaz. Art arda
        # boyut_red_sinir red olursa boyut gerçekten değişmiştir: ölçüm kabul edilir.
        self.boyut_kapi = KIKARE_2[boyut_kapi] if boyut_kapi else None
        self.boyut_red_sinir = boyut_red_sinir
        self.izler: list[KfIz] = []
        self._sil = set()  # alt sınıfın bu karede silinmesini istediği izler (id)
        self._sonraki_ic, self._sonraki_kimlik = 1, 1

    # Alt sınıf: [(iz, tespit, yeniden_baslat), ...] döndürür
    def _eslestir(self, yuksek, dusuk, zaman):
        raise NotImplementedError

    # -- ortak yardımcılar
    @staticmethod
    def _kutular(nesneler, alan):
        return np.array([getattr(n, alan) if alan != "tahmin" else n.kf.kutu() for n in nesneler],
                        dtype=np.float64).reshape(-1, 4)

    @staticmethod
    def _sinif_maskesi(izler, tespitler):
        return np.array([[iz.sinif == t.sinif for t in tespitler] for iz in izler], dtype=bool).reshape(
            len(izler), len(tespitler))

    def _puan_ile_eslestir(self, izler, tespitler, iz_kutulari, iou_min, mesafe_katsayi=None, ek=None):
        """Puan matrisi (+ isteğe bağlı ek terim) üzerinde Macar ataması; puanı 0 olan eşleşmez."""
        if not izler or not tespitler:
            return []
        mk = self.mesafe_katsayi if mesafe_katsayi is None else mesafe_katsayi
        p = puan_matris(iz_kutulari, self._kutular(tespitler, "kutu"), iou_min, mk)
        p = np.where(self._sinif_maskesi(izler, tespitler), p, 0.0)
        toplam = p + (ek if ek is not None else 0.0)
        maliyet = np.where(p > 0, -toplam, np.inf)
        return [(izler[i], tespitler[j]) for i, j in macar(maliyet)]

    def _kurtar(self, eslesmeler, yuksek, zaman):
        """Son gözlemden kurtarma: bu karede eşleşmeyen onaylı iz, SON GÖRÜLDÜĞÜ yerin
        yakınındaki yüksek skorlu tespiti alabilir.

        Neden: Kalman sabit hız varsayar. Drone sert dönünce tahmin eski yönde ilerler, dönüş
        karesindeki tespit hedefin tam üstünde olsa da tahminle eşleşmez. O tespitten hemen yeni
        bir aday iz doğar, sonraki tespitleri o kapar ve birkaç kare sonra YENİ KİMLİKLE onaylanır;
        eski iz kayıpta ölür. Bu yüzden iz kaybolduktan sonra doğmuş adayın tespiti de
        devralınır ve aday silinir (aynı hedefin ikinci izi).
        Boyutu son gözlemden çok farklı tespit alınmaz (kırıntı TTC'yi bozar, bkz. puan_matris).
        Arama yarıçapı geçen süreyle büyür (hedef o sürede en çok kurtarma_hiz x boyut px/sn
        gidebilir) ama kurtarma_sinir x boyut'u geçmez: uzun kayıptan sonra uzaktaki ilgisiz
        bir tespite atlamasın. İz yeniden başlatılır; hızı son gözlemden yeni tespite olan
        yer değiştirmeden alınır.
        """
        es_iz = {id(r[0]) for r in eslesmeler}
        es_t = {id(r[1]) for r in eslesmeler}
        kayip = [iz for iz in self.izler if id(iz) not in es_iz and iz.onayli
                 and iz.onceki_kayip >= self.kurtarma_bekle]
        if not kayip or not yuksek:
            return eslesmeler
        aday_sahibi = {id(t): iz for iz, t, _ in eslesmeler
                       if not iz.onayli and t.skor >= self.skor_esik}
        adaylar = [t for t in yuksek if id(t) not in es_t or id(t) in aday_sahibi]
        if not adaylar:
            return eslesmeler
        son = self._kutular(kayip, "son_gozlem")
        tk = self._kutular(adaylar, "kutu")
        mi = np.stack([(son[:, 0] + son[:, 2]) / 2, (son[:, 1] + son[:, 3]) / 2], 1)
        mt = np.stack([(tk[:, 0] + tk[:, 2]) / 2, (tk[:, 1] + tk[:, 3]) / 2], 1)
        d = np.linalg.norm(mi[:, None, :] - mt[None, :, :], axis=2)
        s = np.sqrt(np.clip((son[:, 2] - son[:, 0]) * (son[:, 3] - son[:, 1]), 1, None))
        gecen = np.array([zaman - iz.son_zaman for iz in kayip])
        yaricap = s * (self.mesafe_katsayi + np.minimum(self.kurtarma_hiz * gecen, self.kurtarma_sinir))
        st = np.sqrt(np.clip((tk[:, 2] - tk[:, 0]) * (tk[:, 3] - tk[:, 1]), 1, None))
        buyume = np.array([self._buyume_hizi(iz) for iz in kayip])  # 1/sn
        # Hızla uzaklaşan izde doğrusal öngörü sıfırın altına inebilir; log'a pozitif değer girsin.
        # (Önceden NaN çıkıyor ve kapı sessizce kapanıyordu; 1 px'e kırpınca normal boyutlu adaylar yine geçemez.)
        beklenen = np.clip(s * (1.0 + buyume * gecen), 1.0, None)
        log_oran = np.abs(np.log(st[None, :] / beklenen[:, None]))
        boyut_ok = log_oran <= (np.log(self.kurtarma_boyut) + self.kurtarma_buyume * gecen)[:, None]
        uygun = (d < yaricap[:, None]) & boyut_ok & self._sinif_maskesi(kayip, adaylar)
        for i, iz in enumerate(kayip):  # aday ancak bu iz kaybolduktan SONRA doğduysa devralınır
            for j, t in enumerate(adaylar):
                sahip = aday_sahibi.get(id(t))
                if sahip is not None and sahip.dogum <= iz.son_zaman:
                    uygun[i, j] = False
        maliyet = np.where(uygun, d / yaricap[:, None], np.inf)
        for i, j in macar(maliyet):
            iz, t = kayip[i], adaylar[j]
            sahip = aday_sahibi.get(id(t))
            if sahip is not None:
                eslesmeler = [r for r in eslesmeler if r[0] is not sahip]
                self._sil.add(id(sahip))
            eslesmeler.append((iz, t, True))
        return eslesmeler

    @staticmethod
    def _buyume_hizi(iz):
        """İzin son gözlemdeki boyut büyüme hızı (1/sn): vgen/gen ve vyük/yük ortalaması."""
        if iz.anlik is None:
            return 0.0
        x = iz.anlik[0]
        return float(np.clip(0.5 * (x[6] / max(x[2], 1.0) + x[7] / max(x[3], 1.0)), -0.8, 3.0))

    def _yeniden_baslat(self, iz, t, zaman):
        kf = KalmanKutu(t.kutu, zaman, self.kf_ayar)
        if iz.son_gozlem is not None and zaman > iz.son_zaman:
            yeni, eski = xywh(t.kutu), xywh(iz.son_gozlem)
            kf.x[4:6] = (yeni[:2] - eski[:2]) / (zaman - iz.son_zaman)
        iz.kf = kf

    def _olcum_isle(self, iz, t, zaman, yalniz_konum=False):
        """Eşleşen tespiti ize işler (filtre güncellemesi alt sınıfta özelleştirilebilir)."""
        iz.kf.guncelle(t.kutu, yalniz_konum)

    def guncelle(self, tespitler, zaman):
        yuksek = [t for t in tespitler if t.skor >= self.skor_esik]
        dusuk = ([t for t in tespitler if self.dusuk_esik <= t.skor < self.skor_esik]
                 if self.dusuk_esik is not None else [])
        for iz in self.izler:
            iz.onceki_kayip = iz.kayip
            iz.kf.tahmin(zaman, boy_hizi_dondur=iz.kayip > 0)

        eslesmeler = self._eslestir(yuksek, dusuk, zaman)
        if self.kurtarma:
            eslesmeler = self._kurtar(eslesmeler, yuksek, zaman)
        eslesen_iz, eslesen_t = set(), set()
        for iz, t, yeniden in eslesmeler:
            eslesen_iz.add(id(iz))
            eslesen_t.add(id(t))
            boyut_ok = True
            if yeniden:
                self._yeniden_baslat(iz, t, zaman)
                iz.boyut_red = 0
            else:
                if self.boyut_kapi is not None and iz.kf.boyut_mahalanobis2(t.kutu) > self.boyut_kapi:
                    iz.boyut_red += 1
                    boyut_ok = iz.boyut_red >= self.boyut_red_sinir
                if boyut_ok:
                    iz.boyut_red = 0
                self._olcum_isle(iz, t, zaman, yalniz_konum=not boyut_ok)
            iz.kutu = iz.kf.kutu()
            iz.hiz = iz.kf.x[4:6].astype(np.float32)
            iz.skor, iz.son_zaman, iz.kayip = t.skor, zaman, 0
            iz.son_gozlem = np.asarray(t.kutu, dtype=np.float64)
            iz.gozlemler.append((zaman, iz.son_gozlem))
            while len(iz.gozlemler) > 8:
                iz.gozlemler.popleft()
            iz.kayip_zamanlari = []
            iz.anlik = iz.kf.durum()
            if not boyut_ok:
                pass  # aykırı boyut TTC geçmişine girmez
            elif self.gecmis_kaynak == "filtre":
                iz.gecmis.append((zaman, *self._gecmis_boyutu(iz.kutu, iz.kf.x[2], iz.kf.x[3])))
            else:
                x1, y1, x2, y2 = t.kutu
                iz.gecmis.append((zaman, *self._gecmis_boyutu(t.kutu, x2 - x1, y2 - y1)))
            iz.gorulme.append(True)

        for iz in self.izler:
            if id(iz) not in eslesen_iz:
                iz.kayip += 1
                iz.kayip_zamanlari.append(zaman)
                iz.gorulme.append(False)
            while len(iz.gorulme) > self.pencere:
                iz.gorulme.popleft()
            while iz.gecmis and iz.gecmis[0][0] < zaman - self.gecmis_sn:
                iz.gecmis.popleft()

        for t in yuksek:
            if id(t) in eslesen_t or t.skor < self.yeni_iz_esik:
                continue
            kf = KalmanKutu(t.kutu, zaman, self.kf_ayar)
            yeni = KfIz(self._sonraki_ic, t.sinif, kf.kutu(), t.skor, zaman, kf=kf,
                        son_gozlem=np.asarray(t.kutu, dtype=np.float64), dogum=zaman)
            yeni.gozlemler.append((zaman, yeni.son_gozlem))
            yeni.anlik = kf.durum()
            x1, y1, x2, y2 = t.kutu
            yeni.gecmis.append((zaman, *self._gecmis_boyutu(t.kutu, x2 - x1, y2 - y1)))
            yeni.gorulme.append(True)
            self.izler.append(yeni)
            self._sonraki_ic += 1

        for iz in self.izler:
            if not iz.onayli and sum(iz.gorulme) >= self.gereken:
                iz.kimlik = self._sonraki_kimlik
                self._sonraki_kimlik += 1
        self.izler = [iz for iz in self.izler if id(iz) not in self._sil
                      and iz.kayip <= (self.max_kayip if iz.onayli else self.aday_max_kayip)]
        self._sil = set()
        return self.izler


# --------------------------------------------------------------------------- ByteTrack
class ByteTrack(KfTakipci):
    dusuk_esik = 0.10

    def __init__(self, iou_min=0.2, iou_min_dusuk=0.5, dusuk_mesafe_katsayi=0.5, dusuk_aday=True, **ayar):
        skor = ayar.get("skor_esik", 0.3)
        ayar.setdefault("yeni_iz_esik", skor + 0.1)  # ByteTrack: yeni iz için daha yüksek eşik
        super().__init__(**ayar)
        self.iou_min, self.iou_min_dusuk = iou_min, iou_min_dusuk
        self.dusuk_mesafe_katsayi = dusuk_mesafe_katsayi if self.mesafe_katsayi > 0 else 0.0
        # dusuk_aday=False: düşük skorlu tespit yalnızca ONAYLI izi sürdürür; aday izi ayakta
        # tutamaz, onaya sayılmaz. Sabit sahte kaynaklar (lens kiri, bulut) düşük skorla aday
        # kalıp onaylanamaz (FPV deneme 05 bulgusu, 19 Aralık 2026).
        self.dusuk_aday = dusuk_aday

    def _eslestir(self, yuksek, dusuk, zaman):
        izler = self.izler
        sonuc = self._puan_ile_eslestir(izler, yuksek, self._kutular(izler, "tahmin"), self.iou_min)
        es = {id(iz) for iz, _ in sonuc}
        # 2. tur: eşleşmeyen ve bir önceki karede görülmüş izler × düşük skorlu tespitler
        kalan = [iz for iz in izler if id(iz) not in es and iz.onceki_kayip == 0
                 and (self.dusuk_aday or iz.onayli)]
        sonuc += self._puan_ile_eslestir(kalan, dusuk, self._kutular(kalan, "tahmin"),
                                         self.iou_min_dusuk, self.dusuk_mesafe_katsayi)
        return [(iz, t, False) for iz, t in sonuc]


# --------------------------------------------------------------------------- OC-SORT
class OcSort(KfTakipci):
    def __init__(self, iou_min=0.3, yon_agirlik=0.2, delta_kare=3, **ayar):
        super().__init__(**ayar)
        self.iou_min, self.yon_agirlik, self.delta_kare = iou_min, yon_agirlik, delta_kare

    @staticmethod
    def _merkez(k):
        return np.array([(k[0] + k[2]) / 2, (k[1] + k[3]) / 2])

    def _yon(self, iz):
        """Gözlemlerden hareket yönü: delta_kare önceki gözlemden son gözleme birim vektör."""
        if len(iz.gozlemler) < 2:
            return None
        eski = iz.gozlemler[max(0, len(iz.gozlemler) - 1 - self.delta_kare)][1]
        v = self._merkez(iz.son_gozlem) - self._merkez(eski)
        n = np.linalg.norm(v)
        return v / n if n > 1e-6 else None

    def _yon_terimi(self, izler, tespitler):
        """OCM: izin yönü ile son gözlemden tespite giden yön uyumu, [-0,5, 0,5] x skor x ağırlık."""
        ek = np.zeros((len(izler), len(tespitler)))
        mt = np.array([self._merkez(t.kutu) for t in tespitler])  # (m, 2)
        skor = np.array([t.skor for t in tespitler])
        for i, iz in enumerate(izler):
            y = self._yon(iz)
            if y is None:
                continue
            d = mt - self._merkez(iz.son_gozlem)
            n = np.linalg.norm(d, axis=1)
            cos = np.clip((d @ y) / np.maximum(n, 1e-6), -1, 1)
            ek[i] = np.where(n > 1e-6, (np.pi / 2 - np.arccos(cos)) / np.pi * skor * self.yon_agirlik, 0.0)
        return ek

    def _eslestir(self, yuksek, dusuk, zaman):
        izler = self.izler
        sonuc = self._puan_ile_eslestir(izler, yuksek, self._kutular(izler, "tahmin"), self.iou_min,
                                        ek=self._yon_terimi(izler, yuksek) if izler and yuksek else None)
        es_iz = {id(iz) for iz, _ in sonuc}
        es_t = {id(t) for _, t in sonuc}
        # OCR: eşleşmeyen izlerin SON GÖZLEMİ × kalan tespitler
        kalan_iz = [iz for iz in izler if id(iz) not in es_iz]
        kalan_t = [t for t in yuksek if id(t) not in es_t]
        sonuc += self._puan_ile_eslestir(kalan_iz, kalan_t, self._kutular(kalan_iz, "son_gozlem"),
                                         self.iou_min)
        return [(iz, t, False) for iz, t in sonuc]

    def _olcum_isle(self, iz, t, zaman, yalniz_konum=False):
        """ORU: kayıptan dönen izde filtreyi son gözlemdeki hâline geri al, aradaki karelere
        son gözlemle yeni tespit arasında doğrusal sanal gözlemlerle yeniden güncelle."""
        if iz.onceki_kayip > 0 and iz.anlik is not None and iz.kayip_zamanlari:
            kf = iz.kf
            kf.geri_yukle(iz.anlik)
            t0 = kf.t
            a, b = iz.son_gozlem, np.asarray(t.kutu, dtype=np.float64)
            for tm in iz.kayip_zamanlari:
                oran = (tm - t0) / max(zaman - t0, 1e-6)
                kf.tahmin(tm)
                kf.guncelle(a + oran * (b - a))
            kf.tahmin(zaman)
        iz.kf.guncelle(t.kutu, yalniz_konum)


# --------------------------------------------------------------------------- Mahalanobis kapılı Kalman
class KalmanKapili(KfTakipci):
    dusuk_esik = 0.10

    def __init__(self, kapi=0.99, kapi_dusuk=0.95, **ayar):
        # Kapı yalnızca MERKEZE uygulanır (2 serbestlik): kimlik konumla sürer. Boyutun
        # tutarlılığını ayrı boyut kapısı denetler (TTC'yi korur). 4 boyutlu kapıda kalıcı bir
        # boyut sıçraması (ör. kısmi kapanma bitti) yerinde duran izi de koparıyordu.
        # Kilitlenme önlemi = ortak son gözlemden kurtarma, ama gecikmeli: kapının reddettiği
        # tek karelik sıçrama hemen kabul edilmesin; 2 kare üst üste hiçbir şey kapıdan
        # geçmezse kurtarma devreye girer.
        ayar.setdefault("kurtarma_bekle", 2)
        super().__init__(**ayar)
        self.kapi, self.kapi_dusuk = KIKARE_2[kapi], KIKARE_2[kapi_dusuk]

    def _mahalanobis_eslestir(self, izler, tespitler, kapi):
        if not izler or not tespitler:
            return []
        z = xywh_dizi([t.kutu for t in tespitler])
        d2 = np.stack([iz.kf.mahalanobis2_coklu(z, eksen=2) for iz in izler])
        d2 = np.where(self._sinif_maskesi(izler, tespitler), d2, np.inf)
        maliyet = np.where(d2 <= kapi, d2, np.inf)  # kapı dışı = outlier, bu ize bağlanamaz
        return [(izler[i], tespitler[j]) for i, j in macar(maliyet)]

    def _eslestir(self, yuksek, dusuk, zaman):
        izler = self.izler
        sonuc = [(iz, t, False) for iz, t in self._mahalanobis_eslestir(izler, yuksek, self.kapi)]
        es_iz = {id(r[0]) for r in sonuc}
        kalan = [iz for iz in izler if id(iz) not in es_iz and iz.onceki_kayip == 0]
        for iz, t in self._mahalanobis_eslestir(kalan, dusuk, self.kapi_dusuk):
            sonuc.append((iz, t, False))
        return sonuc
