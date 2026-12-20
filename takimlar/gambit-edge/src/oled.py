#!/usr/bin/env python3
"""0.96" SSD1306 OLED (128x64, 4 telli SPI) sürücüsü: ek paket gerektirmez.

SPI /dev/spidev0.0 üzerinden doğrudan yazılır; DC ve RES pinleri Linux GPIO karakter aygıtı
(v2 uAPI, ioctl) ile sürülür. Yazılar OpenCV ile 128x64 resme çizilip ekrana basılır.

Bağlantı (O1 40 pinli başlık, Raspberry Pi düzeni):
    VCC→1 (3.3 V)  GND→6  DIN→19 (MOSI)  CLK→23 (SCLK)  CS→24 (CS0)  DC→22 (GPIO25)  RES→13 (GPIO27)

    python3 src/oled.py "gambit-edge" "OLED test"
"""
from __future__ import annotations

import ctypes
import fcntl
import os
import sys
import time

import cv2
import numpy as np

SPI_AYGIT = "/dev/spidev0.0"
GPIO_CIP = "/dev/gpiochip2"
DC_HAT, RES_HAT = 42, 33   # GPIO25 (pin 22), GPIO27 (pin 13); gpioinfo'daki adlarla doğrulandı
GENISLIK, YUKSEKLIK = 128, 64


def _iowr(tip, no, boy):
    return (3 << 30) | (boy << 16) | (tip << 8) | no


def _iow(tip, no, boy):
    return (1 << 30) | (boy << 16) | (tip << 8) | no


class _Ozellik(ctypes.Structure):
    _fields_ = [("id", ctypes.c_uint32), ("pad", ctypes.c_uint32), ("deger", ctypes.c_uint64)]


class _YapOzellik(ctypes.Structure):
    _fields_ = [("ozellik", _Ozellik), ("maske", ctypes.c_uint64)]


class _HatAyar(ctypes.Structure):
    _fields_ = [("flags", ctypes.c_uint64), ("num_attrs", ctypes.c_uint32), ("pad", ctypes.c_uint32 * 5),
                ("attrs", _YapOzellik * 10)]


class _HatIstek(ctypes.Structure):
    _fields_ = [("offsets", ctypes.c_uint32 * 64), ("consumer", ctypes.c_char * 32), ("config", _HatAyar),
                ("num_lines", ctypes.c_uint32), ("event_buffer_size", ctypes.c_uint32),
                ("pad", ctypes.c_uint32 * 5), ("fd", ctypes.c_int32)]


class _HatDeger(ctypes.Structure):
    _fields_ = [("bits", ctypes.c_uint64), ("mask", ctypes.c_uint64)]


GPIO_V2_GET_LINE = _iowr(0xB4, 0x07, ctypes.sizeof(_HatIstek))
GPIO_V2_SET_VALUES = _iowr(0xB4, 0x0F, ctypes.sizeof(_HatDeger))
GPIO_V2_FLAG_OUTPUT = 1 << 3
SPI_IOC_WR_MAX_SPEED_HZ = _iow(ord("k"), 4, 4)


class Oled:
    def __init__(self, hiz_hz: int = 8_000_000):
        self.spi = os.open(SPI_AYGIT, os.O_RDWR)
        fcntl.ioctl(self.spi, SPI_IOC_WR_MAX_SPEED_HZ, ctypes.c_uint32(hiz_hz))
        cip = os.open(GPIO_CIP, os.O_RDWR)
        istek = _HatIstek()
        istek.offsets[0], istek.offsets[1] = DC_HAT, RES_HAT
        istek.consumer = b"gambit-oled"
        istek.num_lines = 2
        istek.config.flags = GPIO_V2_FLAG_OUTPUT
        fcntl.ioctl(cip, GPIO_V2_GET_LINE, istek)
        os.close(cip)
        self.hat = istek.fd
        self._baslat()

    def _gpio(self, dc: int | None = None, res: int | None = None):
        d = _HatDeger()
        if dc is not None:
            d.mask |= 1
            d.bits |= dc
        if res is not None:
            d.mask |= 2
            d.bits |= res << 1
        fcntl.ioctl(self.hat, GPIO_V2_SET_VALUES, d)

    def komut(self, *b: int):
        self._gpio(dc=0)
        os.write(self.spi, bytes(b))

    def veri(self, b: bytes):
        self._gpio(dc=1)
        for i in range(0, len(b), 4096):
            os.write(self.spi, b[i:i + 4096])

    def _baslat(self):
        self._gpio(res=1)
        time.sleep(0.01)
        self._gpio(res=0)
        time.sleep(0.01)
        self._gpio(res=1)
        time.sleep(0.01)
        self.komut(0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14, 0x20, 0x00,
                   0xA1, 0xC8, 0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40, 0xA4, 0xA6, 0xAF)

    def goster(self, img: np.ndarray):
        """128x64 tek kanallı resim (0 sönük, >0 yanık)."""
        b = (np.asarray(img) > 127).astype(np.uint8).reshape(8, 8, GENISLIK)  # sayfa, satır, sütun
        sayfalar = np.zeros((8, GENISLIK), np.uint8)
        for bit in range(8):
            sayfalar |= b[:, bit, :] << bit
        self.komut(0x21, 0, GENISLIK - 1, 0x22, 0, 7)
        self.veri(sayfalar.tobytes())

    def yazi(self, satirlar: list[str], buyuk: str | None = None):
        """Üstte isteğe bağlı büyük yazı, altında küçük satırlar."""
        img = np.zeros((YUKSEKLIK, GENISLIK), np.uint8)
        y = 0
        if buyuk:
            olcek = 1.0
            while cv2.getTextSize(buyuk, cv2.FONT_HERSHEY_SIMPLEX, olcek, 2)[0][0] > GENISLIK - 4 and olcek > 0.4:
                olcek -= 0.05
            (g, h), _ = cv2.getTextSize(buyuk, cv2.FONT_HERSHEY_SIMPLEX, olcek, 2)
            cv2.putText(img, buyuk, ((GENISLIK - g) // 2, h + 2), cv2.FONT_HERSHEY_SIMPLEX, olcek, 255, 2)
            y = h + 10
        for s in satirlar:
            y += 12
            if y > YUKSEKLIK:
                break
            cv2.putText(img, s, (1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 255, 1)
        self.goster(img)

    def birak(self):
        """Ekranı söndürmeden SPI/GPIO tanıtıcılarını bırakır (başka süreç/nesne devralabilsin)."""
        os.close(self.spi)
        os.close(self.hat)

    def kapat(self):
        self.komut(0xAE)
        os.close(self.spi)
        os.close(self.hat)


# ---------------------------------------------------------------- oyun ekranları (minimal)
_FT = {}


def _yazi_tipi(kalin=True):
    k = "b" if kalin else "n"
    if k not in _FT:
        try:
            f = cv2.freetype.createFreeType2()
            f.loadFontData("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if kalin else ""), 0)
            _FT[k] = f
        except Exception:
            _FT[k] = None
    return _FT[k]


def yaz(img, metin, merkez_x, taban_y, boy, kalin=True):
    """Ortalanmış yazı (Türkçe karakterler için FreeType; yoksa Hershey)."""
    f = _yazi_tipi(kalin)
    if f is not None:
        (g, _), _ = f.getTextSize(metin, boy, -1)
        f.putText(img, metin, (int(merkez_x - g / 2), taban_y), boy, (255, 255, 255), -1, cv2.LINE_8, True)
    else:
        o = boy / 30
        (g, _), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, o, 2)
        cv2.putText(img, metin, (int(merkez_x - g / 2), taban_y), cv2.FONT_HERSHEY_SIMPLEX, o, (255, 255, 255), 2)


def sigdir(metin, en, boy, kalin=True):
    f = _yazi_tipi(kalin)
    while boy > 8:
        g = f.getTextSize(metin, boy, -1)[0][0] if f is not None else len(metin) * boy * 0.6
        if g <= en:
            break
        boy -= 2
    return boy


def cember(img, m, r, aci):
    cv2.circle(img, m, r, (60, 60, 60), 2)
    cv2.ellipse(img, m, (r, r), 0, aci, aci + 100, (255, 255, 255), 4)


def tik(img, m, r):
    cv2.circle(img, m, r, (255, 255, 255), -1)
    x, y = m
    k = r / 12
    pts = np.int32([[x - 6 * k, y], [x - 2 * k, y + 5 * k], [x + 7 * k, y - 5 * k]])
    cv2.polylines(img, [pts], False, (0, 0, 0), max(2, int(3 * k)))


def ekran(durum: str, buyuk: str = "", kucuk: str = "", zaman: float | None = None) -> np.ndarray:
    """durum: bekle (taşları diz), dusun (çember), hamle (bilgisayar hamlesi + çember), tik, sira, bitti."""
    img = np.zeros((YUKSEKLIK, GENISLIK, 3), np.uint8)  # FreeType 3 kanal ister
    aci = int(((zaman if zaman is not None else time.time()) * 360) % 360)
    if durum == "hamle":           # büyük hamle solda, dönen çember sağda, altında kaynak → hedef
        b = sigdir(buyuk, 88, 36)
        yaz(img, buyuk, 46, 38, b)
        yaz(img, kucuk, 46, 60, 14, kalin=False)
        cember(img, (110, 30), 14, aci)
    elif durum == "dusun":
        cember(img, (64, 24), 16, aci)
        yaz(img, kucuk or "düşünüyor", 64, 60, 14, kalin=False)
    elif durum in ("tik", "sira"):
        tik(img, (64, 24) if durum == "tik" else (20, 32), 18 if durum == "tik" else 14)
        if durum == "tik":
            yaz(img, kucuk, 64, 60, 14, kalin=False)
        else:
            yaz(img, "SIRA", 80, 28, 20)
            yaz(img, "SENDE", 80, 52, 20)
    elif durum == "bitti":
        yaz(img, buyuk or "BİTTİ", 64, 32, sigdir(buyuk or "BİTTİ", 124, 26))
        yaz(img, kucuk, 64, 56, 14, kalin=False)
    else:                          # bekle
        yaz(img, buyuk or "TAŞLARI DİZ", 64, 30, sigdir(buyuk or "TAŞLARI DİZ", 124, 20))
        yaz(img, kucuk, 64, 54, 13, kalin=False)
    return img[:, :, 0]


if __name__ == "__main__":
    o = Oled()
    if sys.argv[1:2] == ["demo"]:   # ekranları sırayla göster
        for d, b, k in [("bekle", "", "uymayan kare: 12"), ("sira", "", ""), ("dusun", "", "düşünüyor"),
                        ("hamle", "Nf6", "g8 → f6"), ("tik", "", "hamle yapıldı"), ("bitti", "MAT", "1-0")]:
            t0 = time.time()
            while time.time() - t0 < 2.5:
                o.goster(ekran(d, b, k))
                time.sleep(0.08)
    else:
        o.yazi(sys.argv[2:] or ["OLED test", "SPI0 + GPIO25/27"], buyuk=sys.argv[1] if len(sys.argv) > 1 else "gambit")
