"""T3 Gemstone O1 yerleşik ICM-20948 IMU (/dev/spidev0.3) ve kullanıcı LED sürücüsü.

Yalnızca Python standart kütüphanesi + NumPy kullanır (harici C derleme veya ek pip paketi gerekmez).
"""

from __future__ import annotations

import array
import ctypes
import struct
import time
from pathlib import Path

import numpy as np

# ICM-20948 kayıt adresleri
_REG_BANK_SEL = 0x7F
_WHO_AM_I = 0x00
_WHO_AM_I_BEKLENEN = 0xEA
_USER_CTRL = 0x03
_PWR_MGMT_1 = 0x06
_ACCEL_XOUT_H = 0x2D
_ACCEL_SMPLRT_DIV_1 = 0x10
_ACCEL_SMPLRT_DIV_2 = 0x11
_ACCEL_CONFIG = 0x14

# ±8g aralığı -> 4096 LSB/g (T3 Gemstone O1 resmi IMU dokümantasyonuyla uyumlu)
_ACCEL_OLCEK_8G = 4096.0

# Linux spidev ioctl sabitleri (x86_64 ve ARM64 için uyumlu)
_SPI_IOC_WR_MODE = 0x40016B01
_SPI_IOC_WR_BITS_PER_WORD = 0x40016B03
_SPI_IOC_WR_MAX_SPEED_HZ = 0x40046B04
_SPI_IOC_MESSAGE_1 = 0x40206B00


class _SpiIocTransfer(ctypes.Structure):
    _fields_ = [
        ("tx_buf", ctypes.c_uint64),
        ("rx_buf", ctypes.c_uint64),
        ("len", ctypes.c_uint32),
        ("speed_hz", ctypes.c_uint32),
        ("delay_usecs", ctypes.c_uint16),
        ("bits_per_word", ctypes.c_uint8),
        ("cs_change", ctypes.c_uint8),
        ("tx_nbits", ctypes.c_uint8),
        ("rx_nbits", ctypes.c_uint8),
        ("word_delay_usecs", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


class KartLedKontrol:
    """T3 Gemstone O1 üzerindeki GREEN ve RED kullanıcı LED'lerini yönetir."""

    def __init__(self, kok: Path = Path("/sys/class/leds")):
        self.yesil = kok / "GREEN" / "brightness"
        self.kirmizi = kok / "RED" / "brightness"
        self.kullanilabilir = self.yesil.is_file() and self.kirmizi.is_file()

    def durum_goster(self, ariza_var: bool) -> bool:
        if not self.kullanilabilir:
            return False
        try:
            self.yesil.write_text("0\n" if ariza_var else "1\n", encoding="utf-8")
            self.kirmizi.write_text("1\n" if ariza_var else "0\n", encoding="utf-8")
            return True
        except OSError:
            return False

    def sondur(self) -> None:
        if not self.kullanilabilir:
            return
        try:
            self.yesil.write_text("0\n", encoding="utf-8")
            self.kirmizi.write_text("0\n", encoding="utf-8")
        except OSError:
            pass


class ICM20948SpiOkuyucu:
    """T3 Gemstone O1 üzerindeki ICM-20948 IMU'dan (/dev/spidev0.3) ivmeölçer okur."""

    def __init__(self, aygit: str = "/dev/spidev0.3", hiz_hz: int = 2_000_000):
        import fcntl

        self._fcntl = fcntl
        self.aygit = aygit
        self.hiz_hz = hiz_hz
        self.fd = open(aygit, "r+b", buffering=0)
        try:
            self._fcntl.ioctl(self.fd, _SPI_IOC_WR_MODE, struct.pack("B", 0))
            self._fcntl.ioctl(self.fd, _SPI_IOC_WR_BITS_PER_WORD, struct.pack("B", 8))
            self._fcntl.ioctl(self.fd, _SPI_IOC_WR_MAX_SPEED_HZ, struct.pack("I", hiz_hz))
            self._baslat()
        except Exception:
            self.fd.close()
            raise

    def close(self) -> None:
        if not self.fd.closed:
            self.fd.close()

    def __enter__(self) -> "ICM20948SpiOkuyucu":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def _transfer(self, gonder: bytes) -> bytes:
        tx = array.array("B", gonder)
        rx = array.array("B", [0] * len(gonder))
        tr = _SpiIocTransfer(
            tx_buf=tx.buffer_info()[0],
            rx_buf=rx.buffer_info()[0],
            len=len(gonder),
            speed_hz=self.hiz_hz,
            delay_usecs=0,
            bits_per_word=8,
            cs_change=0,
        )
        self._fcntl.ioctl(self.fd, _SPI_IOC_MESSAGE_1, tr)
        return rx.tobytes()

    def _banka_sec(self, banka: int) -> None:
        self._transfer(bytes([_REG_BANK_SEL & 0x7F, (banka & 0x03) << 4]))

    def _yaz(self, adres: int, deger: int) -> None:
        self._transfer(bytes([adres & 0x7F, deger & 0xFF]))

    def _oku(self, adres: int, adet: int = 1) -> bytes:
        yanit = self._transfer(bytes([adres | 0x80] + [0x00] * adet))
        return yanit[1:]

    def _baslat(self) -> None:
        self._banka_sec(0)
        kimlik = self._oku(_WHO_AM_I, 1)[0]
        if kimlik != _WHO_AM_I_BEKLENEN:
            raise RuntimeError(
                f"ICM-20948 kimlik uyuşmadı: 0x{kimlik:02X} (beklenen 0x{_WHO_AM_I_BEKLENEN:02X})"
            )
        # Uyandır + I2C devre dışı (saf SPI modu)
        self._yaz(_PWR_MGMT_1, 0x01)
        time.sleep(0.02)
        self._yaz(_USER_CTRL, 0x10)
        time.sleep(0.01)

        # Banka 2: ±8g aralığı, yüksek örnekleme hızı (~1125 Hz)
        self._banka_sec(2)
        self._yaz(_ACCEL_SMPLRT_DIV_1, 0x00)
        self._yaz(_ACCEL_SMPLRT_DIV_2, 0x00)
        # ACCEL_FS_SEL=2 (±8g -> bit[2:1]=10 -> 0x04), FCHOICE=1 (DLPF açık -> 0x01)
        self._yaz(_ACCEL_CONFIG, 0x05)
        self._banka_sec(0)
        time.sleep(0.01)

    def ivme_oku_g(self) -> tuple[float, float, float]:
        ham = self._oku(_ACCEL_XOUT_H, 6)
        ax, ay, az = struct.unpack(">hhh", ham)
        return ax / _ACCEL_OLCEK_8G, ay / _ACCEL_OLCEK_8G, az / _ACCEL_OLCEK_8G

    def pencere_topla(self, ornek_sayisi: int = 2048, ornekleme_hz: float = 1000.0) -> np.ndarray:
        """Verilen uzunlukta ivmeölçer titreşim büyüklüğü penceresi toplar."""
        tampon = np.empty(ornek_sayisi, dtype=np.float32)
        aralik = 1.0 / max(ornekleme_hz, 50.0)
        sonraki = time.perf_counter()
        for i in range(ornek_sayisi):
            ax, ay, az = self.ivme_oku_g()
            # 3 eksen bileşke ivmeden yerçekimini düşmek için ortalaması çıkarılacak ham büyüklük
            tampon[i] = float(np.sqrt(ax * ax + ay * ay + az * az))
            sonraki += aralik
            kalan = sonraki - time.perf_counter()
            if kalan > 0.0002:
                time.sleep(kalan)
        return tampon - float(np.mean(tampon))
