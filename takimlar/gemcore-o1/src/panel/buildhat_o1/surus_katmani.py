#!/usr/bin/env python3
"""O1 + Build HAT surus katmani (2026-12-05). Plan: vault
`300-Projects/Gemstone-O1-EdgeAI/BuildHAT-Surus-Plani.md`.

  Motor akisi : 4 motorun Device.callback()'i, 100 Hz paket (T1'de olculdu)
  Teker PI    : hedef rpm -> ileri besleme (olcum_pwm.csv egrisi) + PI, 50 Hz
  IMU         : ICM-20948 SPI /dev/spidev0.3, jiro Z, +-500 derece/s, 200 Hz
  Kinematik   : mecanum X, r=3,25 cm, on-arka 13 cm, sag-sol 11 cm (takim)
  Odometri    : enkoderden x/y, yaw jirodan
  Guvenlik    : komut bekcisi 0,3 s, takilma, Vin, cikista 4x pwm(0)

Isaretler: robot ileri = sol motorlar -, sag motorlar + (T4 yer testi, 2026-12-05).
Kullanim:
    s = Surus(); s.baslat()
    s.hiz(ileri_m_s, sola_m_s, donme_rad_s)   # en az 0,3 s'de bir cagir
    s.durum(); s.kapat()
"""
import csv
import math
import os
import struct
import threading
import time
from collections import deque

import bh_o1  # noqa: F401  (gpiozero yamasi, /dev/ttyS3)
from buildhat import Hat, Motor

BURASI = os.path.dirname(os.path.abspath(__file__))

# --- geometri (takim olcumu 2026-12-05) ---
R = 0.0315            # teker yaricapi, m: 6,3 cm (takim karari 2026-12-05; T4 verisi ~7,0-7,15 cm diyordu)
LX = 0.13 / 2         # on-arka yari mesafe, m
LY = 0.11 / 2         # sag-sol yari mesafe, m
# teker -> port, ileri icin motor isareti
TEKER = {"sol_on": ("D", -1), "sol_arka": ("C", -1), "sag_on": ("B", +1), "sag_arka": ("A", +1)}
# 2026-12-05 T4: sol +/sag - ile robot GERI gitti (takim) -> isaretler cevrildi

RPM_SINIR = 150.0     # plimit 0,7 tavani ~172 rpm; PI'a pay birak
PWM_SINIR = 0.7
KP, KI = 0.0025, 0.012         # pwm / rpm, pwm / (rpm*s); T2a 0.004 asim/salinim verdi
RAMPA_RPM_S = 800.0            # hedef degisim hizi siniri (ters fren + yerde kayma onlemi)
HIZ_PENCERE = 5                # paket (50 ms) -- konum turevi icin
DONGU_HZ = 50
BEKCI_S = 0.3
TAKILMA_PWM, TAKILMA_RPM, TAKILMA_S = 0.4, 5.0, 0.5
VIN_ALT = 7.0
K_YON = 0.05                   # rad/s / derece -- yon tutma, T4'te ayarlanacak


def _ileri_besleme_tablosu(yol=os.path.join(BURASI, "olcum_pwm.csv")):
    """port -> ((rpm listesi artan), (pwm listesi)) her iki yon icin isaretli."""
    ham = {}
    with open(yol) as f:
        for r in csv.DictReader(f):
            pwm = float(r["pwm"])
            if abs(pwm) > PWM_SINIR + 1e-9:
                continue                      # 0,7 ustu duz (plimit), tersinmez
            ham.setdefault(r["port"], []).append((float(r["derece_s"]) / 6.0, pwm))
    tablo = {}
    for p, v in ham.items():
        v.append((0.0, 0.0))
        v.sort()
        tablo[p] = ([a for a, _ in v], [b for _, b in v])
    return tablo


def _ara(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


class MotorAkisi:
    """Bir motorun 100 Hz paketlerinden konum ve hiz (rpm, motor isaretiyle)."""

    def __init__(self, motor):
        self.m = motor
        self.kilit = threading.Lock()
        self.gecmis = deque(maxlen=HIZ_PENCERE + 1)   # (t, konum)
        self.son_t = 0.0
        self.konum = 0
        self.kisa = 0                                  # atlanan kisa paket sayisi (teshis)
        motor.callback(self.paket)

    def paket(self, veri):
        # 2026-12-15: seri hattan yarim satir ("P0C0: 12") buildhat ayristiricisindan 1 elemanli gecti -> veri[1]
        # IndexError -> buildhat'in TEK callback is parcacigi oldu, 4 motorun akisi 15:02'den beri durdu.
        if len(veri) < 2:
            self.kisa += 1
            return
        t = time.monotonic()
        with self.kilit:
            self.konum = veri[1]
            self.son_t = t
            self.gecmis.append((t, veri[1]))

    def oku(self):
        with self.kilit:
            g = list(self.gecmis)
            if len(g) < 2:
                return self.konum, 0.0, self.son_t
            (t0, p0), (t1, p1) = g[0], g[-1]
            rpm = (p1 - p0) / (t1 - t0) / 6.0 if t1 > t0 else 0.0
            return self.konum, rpm, self.son_t


class TekerPI:
    def __init__(self, port, ff):
        self.port = port
        self.ff = ff
        self.integral = 0.0

    def sifirla(self):
        self.integral = 0.0

    def adim(self, hedef, olculen, dt):
        if hedef == 0.0:
            self.integral = 0.0
            return 0.0
        e = hedef - olculen
        ileri = _ara(hedef, *self.ff)
        cikis = ileri + KP * e + KI * (self.integral + e * dt)
        if abs(cikis) < PWM_SINIR or (cikis > 0) != (e > 0):   # anti-windup
            self.integral += e * dt
        return max(-PWM_SINIR, min(PWM_SINIR, ileri + KP * e + KI * self.integral))


class Jiro:
    """ICM-20948, yalniz jiro Z. Kart ters monte (ivme z = -1 g) -> yaw = -gz."""

    def __init__(self, yon=-1.0):
        import spidev
        self.s = spidev.SpiDev()
        self.s.open(0, 3)
        self.s.max_speed_hz = 1_000_000
        self.s.mode = 3
        self.yon = yon
        self._yaz(0x7F, 0x00); self._yaz(0x06, 0x01); time.sleep(0.05)   # bank0, uyan
        self._yaz(0x07, 0x00); time.sleep(0.05)                           # ivme+jiro acik
        if self._oku(0x00) != 0xEA:
            raise RuntimeError("ICM-20948 bulunamadi")
        self._yaz(0x7F, 0x20)          # bank2
        self._yaz(0x00, 0x04)          # GYRO_SMPLRT_DIV: 1125/(1+4) = 225 Hz
        self._yaz(0x01, 0x1B)          # GYRO_CONFIG_1: DLPF 3 (~51 Hz), +-500 dps, FCHOICE=1
        self._yaz(0x14, 0x19)          # 2026-12-07 ACCEL_CONFIG: DLPF 3 (~50 Hz), +-2 g, FCHOICE=1
        self._yaz(0x7F, 0x00)          # bank0
        time.sleep(0.05)
        self.olcek = 65.5              # LSB / (derece/s) at +-500
        self.sapma = 0.0

    def _oku(self, reg, n=1):
        r = self.s.xfer2([0x80 | reg] + [0] * n)[1:]
        return r[0] if n == 1 else r

    def _yaz(self, reg, v):
        self.s.xfer2([reg & 0x7F, v])

    def hiz_dps(self):
        gz = struct.unpack(">h", bytes(self._oku(0x37, 2)))[0]
        return self.yon * gz / self.olcek - self.sapma

    def ivme_g(self):
        """2026-12-07: ham ivme (x, y, z) g cinsinden, +-2 g (16384 LSB/g). Kart ters: duran robotta z ~ -1."""
        return tuple(v / 16384.0 for v in struct.unpack(">hhh", bytes(self._oku(0x2D, 6))))

    def kalibre(self, sure=2.0):
        self.sapma = 0.0
        v = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < sure:
            v.append(self.hiz_dps())
            time.sleep(0.005)
        self.sapma = sum(v) / len(v)
        return self.sapma, (sum((x - self.sapma) ** 2 for x in v) / len(v)) ** 0.5


class Surus:
    def __init__(self, jiro_kullan=True):
        self.hat = Hat(device="/dev/ttyS3")
        time.sleep(1.5)
        ff = _ileri_besleme_tablosu()
        self.motor = {}
        self.akis = {}
        self.pi = {}
        for ad, (p, _) in TEKER.items():
            self.motor[ad] = Motor(p)
            self.akis[ad] = MotorAkisi(self.motor[ad])
            self.pi[ad] = TekerPI(p, ff[p])
        self.jiro = Jiro() if jiro_kullan else None
        self.kilit = threading.Lock()
        self.hedef_rpm = {ad: 0.0 for ad in TEKER}       # robot ileri yonunde
        self.komut = None                                # (vx, vy, w) ya da None (teker_rpm)
        self.yon_tut = True
        self.yaw_hedef = None
        self.vin = None
        self.serbest = False                             # KILL: motorlar coast, PI yazmaz
        self.teshis = {}                                 # dongu hizi, en uzun aralik, pwm, paket yasi
        self.son_komut = 0.0
        self.yaw = 0.0                                   # derece, CCW +
        self.x = self.y = 0.0                            # m, baslangic cercevesi
        self.olay = "hazir"
        self.kayit = []                                  # T2 icin (t, ad, hedef, olculen, pwm)
        self.kayit_ac = False
        self._calis = False

    # ---------- kinematik ----------
    @staticmethod
    def kinematik(vx, vy, w):
        """m/s, m/s (sol +), rad/s (CCW +) -> teker rpm (robot ileri yonunde)."""
        k = LX + LY
        teker = {
            "sol_on": vx - vy - k * w,
            "sag_on": vx + vy + k * w,
            "sol_arka": vx + vy - k * w,
            "sag_arka": vx - vy + k * w,
        }
        rpm = {ad: v / R * 60 / (2 * math.pi) for ad, v in teker.items()}
        en_buyuk = max(abs(v) for v in rpm.values())
        if en_buyuk > RPM_SINIR:                         # oranlari koruyarak olcekle
            rpm = {ad: v * RPM_SINIR / en_buyuk for ad, v in rpm.items()}
        return rpm

    # ---------- dis arayuz ----------
    def hiz(self, vx, vy=0.0, w=0.0):
        with self.kilit:
            if vx or vy or w:
                self.serbest = False
            if w != 0.0 or self.komut is None or self.komut[2] != 0.0:
                self.yaw_hedef = None                    # donus bitti/basladi -> hedefi yeniden al
            self.komut = (vx, vy, w)
            self.son_komut = time.monotonic()

    def kill(self):
        """Motorlari serbest birak (coast); yeni sifir-olmayan komuta kadar PI yazmaz."""
        with self.kilit:
            self.komut = None
            self.hedef_rpm = {ad: 0.0 for ad in TEKER}
            self.serbest = True
        for m in self.motor.values():
            m.coast()

    def teker_rpm(self, rpm_sozluk):
        """Teker hedeflerini dogrudan ver (robot ileri yonunde rpm)."""
        with self.kilit:
            if any(rpm_sozluk.values()):
                self.serbest = False
            self.komut = None
            self.hedef_rpm = {ad: float(rpm_sozluk.get(ad, 0.0)) for ad in TEKER}
            self.son_komut = time.monotonic()

    def durum(self):
        out = {"yaw": round(self.yaw, 2), "x": round(self.x, 3), "y": round(self.y, 3),
               "vin": self.vin, "olay": self.olay, "teshis": dict(self.teshis)}
        for ad, (_, isaret) in TEKER.items():
            out[ad] = round(self.akis[ad].oku()[1] * isaret, 1)
        return out

    def baslat(self, jiro_kalibre=True):
        if self.jiro and jiro_kalibre:
            sapma, gurultu = self.jiro.kalibre()
            print(f"jiro sapma {sapma:+.3f} derece/s, gurultu {gurultu:.3f}")
        t0 = time.monotonic()                            # 4 motordan ilk paketi bekle
        while any(a.son_t == 0.0 for a in self.akis.values()):
            if time.monotonic() - t0 > 1.0:
                raise RuntimeError("enkoder akisi baslamadi")
            time.sleep(0.01)
        self._calis = True
        self._t = threading.Thread(target=self._dongu, daemon=True)
        self._t.start()
        if self.jiro:
            self._tj = threading.Thread(target=self._jiro_dongu, daemon=True)
            self._tj.start()

    def kapat(self):
        self._calis = False
        time.sleep(0.1)
        for m in self.motor.values():
            m.pwm(0)
        for m in self.motor.values():
            m.callback(None)

    # ---------- donguler ----------
    def _jiro_dongu(self):
        t_onceki = time.monotonic()
        while self._calis:
            w = self.jiro.hiz_dps()
            t = time.monotonic()
            self.yaw += w * (t - t_onceki)
            t_onceki = t
            time.sleep(0.004)

    def _dongu(self):
        dt_hedef = 1.0 / DONGU_HZ
        t_onceki = time.monotonic()
        takilma_t = {ad: None for ad in TEKER}
        yumusak = {ad: 0.0 for ad in TEKER}
        pencere_t0, pencere_n, en_uzun, son_pwm = time.monotonic(), 0, 0.0, {}
        onceki_konum = {ad: self.akis[ad].oku()[0] for ad in TEKER}
        while self._calis:
            t = time.monotonic()
            dt = t - t_onceki
            t_onceki = t
            with self.kilit:
                if self.komut is not None:
                    vx, vy, w = self.komut
                    if self.jiro and self.yon_tut and w == 0.0 and (vx or vy):
                        if self.yaw_hedef is None:
                            self.yaw_hedef = self.yaw
                        w = K_YON * (self.yaw_hedef - self.yaw)   # derece hata -> rad/s
                    self.hedef_rpm = self.kinematik(vx, vy, w)
                hedef = dict(self.hedef_rpm)
                bayat = t - self.son_komut > BEKCI_S
            if bayat and any(hedef.values()):
                hedef = {ad: 0.0 for ad in TEKER}
                self.olay = "bekci: komut yok, dur"
            adim_max = RAMPA_RPM_S * dt
            for ad in TEKER:
                fark = max(-adim_max, min(adim_max, hedef[ad] - yumusak[ad]))
                yumusak[ad] = hedef[ad] if abs(hedef[ad] - yumusak[ad]) <= adim_max else yumusak[ad] + fark
            hedef = dict(yumusak)
            pencere_n += 1
            en_uzun = max(en_uzun, dt)
            if t - pencere_t0 >= 1.0:
                self.teshis = {"dongu_hz": round(pencere_n / (t - pencere_t0), 1),
                               "en_uzun_ms": round(en_uzun * 1000), "pwm": dict(son_pwm),
                               "paket_yasi_ms": {ad: round((t - self.akis[ad].son_t) * 1000) for ad in TEKER},
                               "hedef": {ad: round(hedef[ad]) for ad in TEKER}, "serbest": self.serbest}
                pencere_t0, pencere_n, en_uzun = t, 0, 0.0
            dongu_no = getattr(self, '_n', 0) + 1
            self._n = dongu_no
            if dongu_no % DONGU_HZ == 0:              # saniyede bir Vin
                self.vin = self.hat.get_vin()
                if self.vin < VIN_ALT:
                    self.olay = f"Vin dusuk {self.vin:.2f} V"
            ileri_m = {}
            for ad, (_, isaret) in TEKER.items():
                konum, rpm_motor, son_t = self.akis[ad].oku()
                rpm = rpm_motor * isaret                  # robot ileri yonunde
                if t - son_t > 0.1:                       # paket gelmiyor
                    self.olay = f"{ad}: enkoder paketi yok"
                    hedef = {a: 0.0 for a in TEKER}
                if self.serbest:
                    self.pi[ad].sifirla()
                    yumusak[ad] = 0.0
                    ileri_m[ad] = (konum - onceki_konum[ad]) * isaret / 360 * 2 * math.pi * R
                    onceki_konum[ad] = konum
                    continue
                pwm = self.pi[ad].adim(hedef[ad], rpm, dt)
                if abs(pwm) > TAKILMA_PWM and abs(rpm) < TAKILMA_RPM:
                    takilma_t[ad] = takilma_t[ad] or t
                    if t - takilma_t[ad] > TAKILMA_S:
                        self.olay = f"{ad}: takildi, dur"
                        with self.kilit:
                            self.hedef_rpm = {a: 0.0 for a in TEKER}
                else:
                    takilma_t[ad] = None
                self.motor[ad].pwm(pwm * isaret)
                son_pwm[ad] = round(pwm, 3)
                ileri_m[ad] = (konum - onceki_konum[ad]) * isaret / 360 * 2 * math.pi * R
                onceki_konum[ad] = konum
                if self.kayit_ac:
                    self.kayit.append((t, ad, hedef[ad], rpm, pwm))
            # odometri (ileri kinematik), robot cercevesinden dunya cercevesine
            dx = sum(ileri_m.values()) / 4
            dy = (-ileri_m["sol_on"] + ileri_m["sag_on"] + ileri_m["sol_arka"] - ileri_m["sag_arka"]) / 4
            a = math.radians(self.yaw)
            self.x += dx * math.cos(a) - dy * math.sin(a)
            self.y += dx * math.sin(a) + dy * math.cos(a)
            kalan = dt_hedef - (time.monotonic() - t)
            if kalan > 0:
                time.sleep(kalan)
