# dosya: ekran.py — v1: görüntüyü masaüstü olmadan, doğrudan karta bağlı HDMI monitöre çizer
#
# Minimal imajda pencere sistemi yoktur; monitörde yalnız metin konsolu görünür. Çekirdek o konsolu /dev/fb0 belleğinden gösterir.
# Aynı belleğe yazınca görüntü monitöre çıkar. Bu sırada konsol grafik kipine alınır ki yazılar görüntünün üstüne binmesin;
# kapanınca metin kipine geri dönülür.
import glob
import mmap
import os
import struct
import time

import cv2
import numpy as np

try:
    import fcntl
except ImportError:      # Windows: yalnız kartsız testler çalışır
    fcntl = None

# ==== AYARLAR ====
DEVICE, CONSOLE = "/dev/fb0", "/dev/tty0"
PANEL_MIN = 200                                   # görüntünün yanında en az bu kadar piksel boşsa bilgi sütunu çizilir
SHADE, INK, SOFT = (17, 17, 17), (255, 255, 255), (170, 170, 170)
FBIOGET_VSCREENINFO, KDSETMODE, KD_TEXT, KD_GRAPHICS = 0x4600, 0x4B3A, 0, 1


def check():
    states = [open(path, encoding="ascii").read().strip() for path in glob.glob("/sys/class/drm/card*-HDMI*/status")]
    if "connected" not in states or not os.path.exists(DEVICE):
        raise SystemExit("Monitör bulunamadı. HDMI kablosunu ve monitörün açık olduğunu denetleyin, sonra kartı yeniden başlatın.")


class Screen:
    """fit(görüntü) oranı bozmadan büyütür; show(büyük görüntü, satırlar) onu sola, satırları sağdaki boşluğa yazar"""

    def __init__(self):
        check()
        self.file = os.open(DEVICE, os.O_RDWR)
        info = fcntl.ioctl(self.file, FBIOGET_VSCREENINFO, bytes(160))
        self.width, self.height, _, _, _, _, bits = struct.unpack_from("7I", info)
        if bits != 32:
            raise SystemExit(f"Ekran {bits} bit; yalnız 32 bit destekleniyor.")
        with open(f"/sys/class/graphics/{os.path.basename(DEVICE)}/stride", encoding="ascii") as file:
            stride = int(file.read())
        self.memory = mmap.mmap(self.file, stride * self.height)
        self.pixels = np.ndarray((self.height, self.width, 4), np.uint8, self.memory, strides=(stride, 4, 1))      # satır sonunda dolgu olabilir
        self.console, self.panel = os.open(CONSOLE, os.O_RDWR | os.O_NOCTTY), {}
        self.drawn, self.free = 0.0, 0
        fcntl.ioctl(self.console, KDSETMODE, KD_GRAPHICS)
        self.pixels[:] = (*SHADE, 0)

    def fit(self, image):
        """(ekrana sığacak boya büyütülmüş BGRA görüntü, ölçek). Kutu ve yazılar bunun üstüne çizilir ki net olsun. En yakın piksel: yumuşatarak
        büyütmek tam HD'de kare başına 13 ms, bu 3 ms sürüyor."""
        scale = min(self.width / image.shape[1], self.height / image.shape[0])
        size = int(image.shape[1] * scale), int(image.shape[0] * scale)
        self.free = self.width - size[0]
        return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2BGRA), size, interpolation=cv2.INTER_NEAREST), scale

    def show(self, large, lines):
        height, width = large.shape[:2]
        left, top = 0 if self.free >= PANEL_MIN else self.free // 2, (self.height - height) // 2
        self.pixels[top:top + height, left:left + width] = large
        if self.free >= PANEL_MIN and time.monotonic() - self.drawn > 0.4:      # sayılar okunabilsin diye seyrek yenilenir
            self.drawn, y = time.monotonic(), int(self.height * 0.06)
            for place, (words, size) in enumerate(lines):
                tall = int(self.free / 480 * 70 * size)
                if self.panel.get(place) != words:                              # yalnız değişen satır yazılır (bütün sütun 34 ms sürüyordu)
                    self.panel[place] = words
                    self.pixels[y:y + tall, width:] = strip(words, size, self.free, tall)[:max(0, self.height - y)]
                y += tall

    def close(self):
        if self.memory:
            self.pixels[:] = 0
            fcntl.ioctl(self.console, KDSETMODE, KD_TEXT)
            os.close(self.console), os.close(self.file)
            self.memory = self.pixels = None


def strip(words, size, width, tall):
    """Bilgi sütununun bir satırı; size 1 = büyük yazı. Uzun yazı sütuna sığacak kadar küçülür."""
    row, scale = np.full((tall, width, 4), (*SHADE, 0), np.uint8), 1.6 * width / 480 * size
    thick = max(1, round(2.4 * scale))
    wide = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
    scale *= min(1.0, 0.88 * width / max(wide, 1))
    cv2.putText(row, words, (int(0.06 * width), int(tall * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (*(INK if size >= 0.6 else SOFT), 0), thick, cv2.LINE_AA)
    return row
