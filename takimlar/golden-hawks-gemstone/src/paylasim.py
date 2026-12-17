"""Tespit edilen insanlara Wi-Fi üzerinden internet paylaşımı (SOS ağı) ve görselleştirmesi.

- Takipci: insan kutularını kareden kareye eşleştirir; aynı kişi aynı numarayı korur.
- WifiAP:  wlan0 varsa nmcli ile gerçek erişim noktası açar; yoksa simülasyon yapar.
- Paylasim: insan görülünce erişim noktasını süre boyunca (varsayılan 5 dk) kesintisiz açık tutar;
  model kişiyi sonraki karelerde kaçırsa da süre işler. Süre dolunca insan görülürse yeni süre başlar.
- ciz_paylasim: görünen kişileri yeşil çerçeve ve Wi-Fi simgesiyle çizer.
"""
import shutil
import subprocess
import threading
from pathlib import Path

import cv2

YESIL = (40, 200, 40)


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    ortak = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    birlesim = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ortak
    return ortak / birlesim if birlesim > 0 else 0.0


def _merkez_yakin(a, b):
    """Kutu merkezleri, kutu boyunun yarısından yakınsa aynı kişi say (hızlı harekette IoU düşer)."""
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    boy = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 < 0.5 * boy


class Takipci:
    def __init__(self, iou_esik=0.2, unutma_sn=4.0, gosterme_sn=0.7):
        """unutma_sn: bu kadar görülmeyen kişi silinir. gosterme_sn: kısa kayıplarda son kutu çizilmeye devam eder
        (model bir iki karede kişiyi kaçırınca çerçeve yanıp sönmesin)."""
        self.iou_esik, self.unutma_sn, self.gosterme_sn = iou_esik, unutma_sn, gosterme_sn
        self.izler = {}  # numara -> {"kutu": [x1,y1,x2,y2], "skor": s, "son": zaman}
        self.sonraki = 1

    def guncelle(self, kutular, simdi):
        """kutular: [(x1, y1, x2, y2, skor), ...]. Döner: [(numara, (x1, y1, x2, y2), skor), ...] (görünür kişiler)."""
        adaylar = sorted(((_iou(iz["kutu"], k), n, j) for n, iz in self.izler.items() for j, k in enumerate(kutular)),
                         reverse=True)
        eslesen_iz, eslesen_kutu = set(), set()
        for deger, n, j in adaylar:
            if n in eslesen_iz or j in eslesen_kutu:
                continue
            if deger < self.iou_esik and not _merkez_yakin(self.izler[n]["kutu"], kutular[j]):
                continue
            self._yaz(n, kutular[j], simdi)
            eslesen_iz.add(n)
            eslesen_kutu.add(j)
        for j, k in enumerate(kutular):
            if j not in eslesen_kutu:
                n, self.sonraki = self.sonraki, self.sonraki + 1
                self.izler[n] = {"kutu": list(k[:4]), "skor": k[4], "son": simdi}
        for n in [n for n, iz in self.izler.items() if simdi - iz["son"] > self.unutma_sn]:
            del self.izler[n]
        return [(n, tuple(iz["kutu"]), iz["skor"]) for n, iz in self.izler.items()
                if simdi - iz["son"] <= self.gosterme_sn]

    def _yaz(self, n, k, simdi):
        iz = self.izler[n]
        iz["kutu"] = [0.5 * e + 0.5 * y for e, y in zip(iz["kutu"], k[:4])]  # titremeyi azalt
        iz["skor"], iz["son"] = k[4], simdi


class WifiAP:
    """wlan0 ve nmcli varsa gerçek erişim noktası açar; yoksa simülasyon. Ağ açma işi arka planda yapılır."""

    def __init__(self, ssid="ACIL_SOS", sifre=None, arayuz="wlan0"):
        """sifre: erişim noktasının WPA şifresi (en az 8 karakter). Verilmezse NetworkManager rastgele
        bir şifre üretir; şifre açılışta yazdırılır ve ekrandaki etikette gösterilir. Repoda şifre tutulmaz."""
        self.ssid, self.sifre, self.arayuz = ssid, sifre, arayuz
        self.gercek = Path(f"/sys/class/net/{arayuz}").exists() and shutil.which("nmcli") is not None
        self.durum = "kapali"  # kapali | aciliyor | acik | hata

    def ac(self):
        if self.durum in ("aciliyor", "acik"):
            return
        if not self.gercek:
            self.durum = "acik"
            return
        self.durum = "aciliyor"

        def _ac():
            komut = ["nmcli", "device", "wifi", "hotspot", "ifname", self.arayuz, "con-name", self.ssid,
                     "ssid", self.ssid]
            if self.sifre:
                komut += ["password", self.sifre]
            sonuc = subprocess.run(komut, capture_output=True, text=True, timeout=30)
            self.durum = "acik" if sonuc.returncode == 0 else "hata"
            if self.durum == "acik" and not self.sifre:
                # NetworkManager'ın ürettiği şifreyi oku (ekranda gösterilir).
                psk = subprocess.run(["nmcli", "-s", "-g", "802-11-wireless-security.psk", "connection", "show",
                                      self.ssid], capture_output=True, text=True, timeout=10).stdout.strip()
                self.sifre = psk or None
            print(f"Wi-Fi erişim noktası: {self.durum} {sonuc.stderr.strip()}"
                  + (f" şifre: {self.sifre}" if self.durum == "acik" and self.sifre else ""), flush=True)

        threading.Thread(target=_ac, daemon=True).start()

    def kapat(self):
        if self.gercek and self.durum == "acik":
            subprocess.run(["nmcli", "connection", "down", self.ssid], capture_output=True, timeout=15)
        self.durum = "kapali"

    def etiket(self):
        tur = "gercek" if self.gercek else "simulasyon"
        sifre = f" sifre: {self.sifre}" if self.gercek and self.durum == "acik" and self.sifre else ""
        return f"Wi-Fi AP {self.ssid}: {self.durum.upper()} ({tur}){sifre}"


class Paylasim:
    """Tek bir paylaşım oturumu: insan görülünce başlar, sure_sn boyunca kesintisiz açık kalır.
    Süre dolunca kamerada insan varsa yeni oturum hemen başlar; yoksa erişim noktası kapanır ve
    bir sonraki insanda yeniden açılır."""

    def __init__(self, wifi, sure_sn=300):
        self.wifi, self.sure_sn = wifi, sure_sn
        self.bitis = None   # açık oturumun biteceği zaman
        self.oturum = 0     # başlatılan oturum sayısı

    def guncelle(self, insan_var, simdi):
        if self.bitis is not None and simdi >= self.bitis:
            self.bitis = None
            if not insan_var:
                self.wifi.kapat()
        if self.bitis is None and insan_var:
            self.bitis = simdi + self.sure_sn
            self.oturum += 1
            self.wifi.ac()

    def aktif(self, simdi):
        return self.bitis is not None and simdi < self.bitis


def _wifi_simgesi(kare, x, y, renk):
    """(x, y) noktasının üstüne küçük bir Wi-Fi simgesi (nokta + üç yay) çizer."""
    cv2.circle(kare, (x, y), 4, renk, -1, cv2.LINE_AA)
    for r in (10, 18, 26):
        cv2.ellipse(kare, (x, y), (r, r), 0, 225, 315, renk, 3, cv2.LINE_AA)


def ciz_paylasim(kare, kisiler):
    """kisiler: Takipci.guncelle çıktısı. Her kişi yeşil çerçeve ve üstünde Wi-Fi simgesiyle çizilir."""
    for _, (x1, y1, x2, y2), _ in kisiler:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(kare, p1, p2, YESIL, 3)
        _wifi_simgesi(kare, (p1[0] + p2[0]) // 2, max(p1[1] - 10, 30), YESIL)
    return kare
