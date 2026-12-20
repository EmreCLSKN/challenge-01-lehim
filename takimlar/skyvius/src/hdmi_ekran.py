"""HDMI monitöre doğrudan görüntü (masaüstü olmayan Minimal imajda).

Kart masaüstü/pencere sistemi olmadan açıldığında cv2.imshow çalışmaz. Bu modül işlenmiş kareyi
çekirdeğin ekran belleğine (/dev/fb0) yazar; HDMI'ya takılı monitörde tam ekran görünür.
Kullanım: ana.py ... --hdmi   (root gerekir; ana.py zaten hızlandırıcı için root ile çalışır)
"""
import os
import threading

import cv2
import numpy as np


class Hdmi:
    """Kareyi /dev/fb0'a (HDMI) en-boy oranini koruyarak tam ekran yazar. Gosterim ayri is parcaciginda
    yapilir ve yalnizca en son kare gosterilir; boylece ekrana yazmak tespiti yavaslatmaz."""

    def __init__(self, aygit, sysfs=None):
        ad = os.path.basename(aygit)
        sysfs = sysfs or f"/sys/class/graphics/{ad}"
        oku = lambda f: open(os.path.join(sysfs, f)).read().strip()
        try:
            self.W, self.H = (int(v) for v in oku("virtual_size").split(","))
            self.bpp = int(oku("bits_per_pixel"))
            stride = int(oku("stride")) if os.path.exists(os.path.join(sysfs, "stride")) else self.W * self.bpp // 8
        except OSError as e:
            raise SystemExit(f"HDMI ekran bellegi bulunamadi ({aygit}): {e}\n"
                             "Monitor takili mi? Kontrol: ls /dev/fb* /sys/class/graphics/")
        if self.bpp == 32:
            self.fb = np.memmap(aygit, dtype=np.uint8, mode="r+", shape=(self.H, stride // 4, 4))
        elif self.bpp == 16:
            self.fb = np.memmap(aygit, dtype=np.uint16, mode="r+", shape=(self.H, stride // 2))
        else:
            raise SystemExit(f"desteklenmeyen renk derinligi: {self.bpp} bit")
        self.kare, self.kosul, self.calisiyor = None, threading.Condition(), True
        self._imlec(False)
        self.fb[:] = 0
        self.th = threading.Thread(target=self._dongu, daemon=True); self.th.start()
        print(f"HDMI: {self.W}x{self.H}, {self.bpp} bit ({aygit})", flush=True)

    @staticmethod
    def _imlec(goster):
        for yol, deger in (("/sys/class/graphics/fbcon/cursor_blink", "1" if goster else "0"),):
            try:
                open(yol, "w").write(deger)
            except OSError:
                pass
        try:
            with open("/dev/tty1", "w") as t:
                t.write("\033[?25h" if goster else "\033[?25l\033[2J")
        except OSError:
            pass

    def gonder(self, img):
        with self.kosul:
            self.kare = img; self.kosul.notify()

    def _dongu(self):
        while self.calisiyor:
            with self.kosul:
                self.kosul.wait(timeout=0.5)
                img, self.kare = self.kare, None
            if img is None:
                continue
            h, w = img.shape[:2]
            r = min(self.W / w, self.H / h)
            nw, nh = int(w * r) // 2 * 2, int(h * r) // 2 * 2
            x0, y0 = (self.W - nw) // 2, (self.H - nh) // 2
            k = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            if self.bpp == 32:
                self.fb[y0:y0 + nh, x0:x0 + nw] = cv2.cvtColor(k, cv2.COLOR_BGR2BGRA)
            else:
                self.fb[y0:y0 + nh, x0:x0 + nw] = cv2.cvtColor(k, cv2.COLOR_BGR2BGR565).view(np.uint16)[..., 0]

    def kapat(self):
        self.calisiyor = False
        with self.kosul:
            self.kosul.notify()
        self.th.join(timeout=1)
        self.fb[:] = 0
        self.fb.flush()
        self._imlec(True)
