#!/usr/bin/env python3
"""Build HAT'i Gemstone O1'de calistirir (2026-12-05).

Resmi `buildhat` kutuphanesi (0.9.0) Pi'ye iki yerden bagli:
  1. Seri port /dev/serial0  -> O1'de baslik pin 8/10 = UART-MAIN1 = /dev/ttyS3
  2. gpiozero ile GPIO4 (RESET, pin 7) ve GPIO22 (BOOT0, pin 15)
Bu dosya gpiozero yerine gpiod kullanan kucuk bir yerine-gecen koyar, sonra
kutuphaneyi oldugu gibi kullanir.

Kullanim:
  python3 bh_o1.py              # HAT'i bul, portlari listele, Vin yaz
  python3 bh_o1.py test A       # A portundaki motoru %20 hizla 1 tur dondur
  python3 bh_o1.py test ABCD    # dort motoru sirayla dene

GPIO hatti adla bulunur (gpioinfo ciktisindaki ad). Bulunamazsa ortam
degiskeniyle verilir: BH_RESET=gpiochip1:12 BH_BOOT0=gpiochip1:7
Hicbiri yoksa reset atlanir; HAT yeni guc almissa bootloader'dadir ve
firmware yine yuklenir (reset yalniz eski firmware degistirilirken sart).
"""
import os
import sys
import time
import types

SERI = os.environ.get("BH_SERI", "/dev/ttyS3")
# O1 belgesindeki ad "GPIO-4" / "GPIO-22"; cekirdekte farkli yazilabilir.
AD_ADAYLARI = {
    4: ["GPIO-4", "GPIO4", "GPIO_4", "GPIO04"],
    22: ["GPIO-22", "GPIO22", "GPIO_22"],
}
ORTAM = {4: "BH_RESET", 22: "BH_BOOT0"}


def _hat_bul(no):
    """(chip yolu, satir no) ya da None."""
    deger = os.environ.get(ORTAM[no])
    if deger:
        chip, satir = deger.split(":")
        if not chip.startswith("/dev/"):
            chip = "/dev/" + chip
        return chip, int(satir)
    try:
        import gpiod
    except ImportError:
        return None
    adlar = AD_ADAYLARI[no]
    for ad in sorted(os.listdir("/dev")):
        if not ad.startswith("gpiochip"):
            continue
        yol = "/dev/" + ad
        try:
            if hasattr(gpiod, "request_lines"):  # libgpiod 2.x
                with gpiod.Chip(yol) as c:
                    for i in range(c.get_info().num_lines):
                        if c.get_line_info(i).name in adlar:
                            return yol, i
            else:  # libgpiod 1.x
                c = gpiod.Chip(yol)
                for i in range(c.num_lines()):
                    if c.get_line(i).name() in adlar:
                        return yol, i
        except OSError:
            continue
    return None


class _CikisPini:
    """gpiozero.DigitalOutputDevice'in buildhat'in kullandigi kadari."""

    def __init__(self, no):
        self.no = no
        self.hat = _hat_bul(no)
        self._istek = None
        if self.hat is None:
            print(f"[uyari] GPIO{no} bulunamadi, reset atlaniyor "
                  f"({ORTAM[no]}=gpiochipX:N ile verilebilir)", file=sys.stderr)
            return
        import gpiod
        yol, satir = self.hat
        if hasattr(gpiod, "request_lines"):
            from gpiod.line import Direction, Value
            self._v = Value
            self._istek = gpiod.request_lines(
                yol, consumer="bh_o1",
                config={satir: gpiod.LineSettings(direction=Direction.OUTPUT,
                                                  output_value=Value.ACTIVE)})
            self._satir = satir
        else:
            self._v = None
            self._istek = gpiod.Chip(yol).get_line(satir)
            self._istek.request(consumer="bh_o1", type=gpiod.LINE_REQ_DIR_OUT, default_val=1)

    def _yaz(self, d):
        if self._istek is None:
            return
        if self._v is not None:
            self._istek.set_value(self._satir, self._v.ACTIVE if d else self._v.INACTIVE)
        else:
            self._istek.set_value(1 if d else 0)

    def on(self):
        self._yaz(1)

    def off(self):
        self._yaz(0)

    def close(self):
        if self._istek is not None:
            self._istek.release()
            self._istek = None


_sahte = types.ModuleType("gpiozero")
_sahte.DigitalOutputDevice = _CikisPini
sys.modules["gpiozero"] = _sahte

from buildhat import Hat, Motor  # noqa: E402  (sahte gpiozero'dan sonra)


def main():
    print(f"seri port {SERI}; RESET={_hat_bul(4)} BOOT0={_hat_bul(22)}")
    t0 = time.monotonic()
    hat = Hat(device=SERI)
    print(f"HAT hazir ({time.monotonic() - t0:.1f} s; ilk seferde firmware yuklemesi ~10 s)")
    print(f"Vin = {hat.get_vin():.2f} V")
    for port, bilgi in hat.get().items():
        print(f"  {port}: {bilgi['name']} ({bilgi['description']}) "
              f"{'bagli' if bilgi['connected'] else '-'}")

    if len(sys.argv) >= 3 and sys.argv[1] == "test":
        for port in sys.argv[2].upper():
            m = Motor(port)
            once = m.get_position()
            print(f"{port}: %20 hizla 1 tur... (baslangic {once} derece)")
            m.run_for_rotations(1, speed=20)
            print(f"{port}: bitti, konum {m.get_position()} derece "
                  f"(fark {m.get_position() - once})")
            m.stop()
            time.sleep(0.3)


if __name__ == "__main__":
    main()
