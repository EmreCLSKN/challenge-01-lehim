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
BAR, NATIVE = 0.0625, 1.15                        # üst şeridin yüksekliği (ekranın oranı); bundan az büyütme gerekiyorsa hiç büyütülmez
SHADE, INK, SOFT = (17, 17, 17), (255, 255, 255), (170, 170, 170)
FBIOGET_VSCREENINFO, KDSETMODE, KD_TEXT, KD_GRAPHICS = 0x4600, 0x4B3A, 0, 1


def check():
    states = [open(path, encoding="ascii").read().strip() for path in glob.glob("/sys/class/drm/card*-HDMI*/status")]
    if "connected" not in states or not os.path.exists(DEVICE):
        raise SystemExit("Monitör bulunamadı. HDMI kablosunu ve monitörün açık olduğunu denetleyin, sonra kartı yeniden başlatın.")


class Screen:
    """fit(görüntü) oranı bozmadan ekrana sığdırır; show(görüntü, satırlar) onu bilgi satırlarıyla birlikte gösterir"""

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
        self.drawn, self.bar = 0.0, None
        fcntl.ioctl(self.console, KDSETMODE, KD_GRAPHICS)
        self.pixels[:] = (*SHADE, 0)

    def fit(self, image):
        """Ekrana sığacak boya getirilmiş BGRA görüntü. Kutular bunun üstüne çizilir ki net olsun. Görüntü ekrandan biraz küçükse hiç büyütülmez:
        bire bir piksel en keskinidir, artan yere bilgi şeridi girer."""
        scale = min(self.width / image.shape[1], self.height / image.shape[0])
        scale = 1.0 if 1.0 <= scale < NATIVE else scale
        size = int(image.shape[1] * scale), int(image.shape[0] * scale)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        return image if scale == 1.0 else cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)

    def show(self, large, lines):
        """lines: [(yazı, boy)]. Yanda yer varsa sütun, yoksa üstte tek satırlık şerit. Yazılar saniyede ~2 kez yenilenir ki okunabilsin."""
        (height, width), due = large.shape[:2], time.monotonic() - self.drawn > 0.4
        left, top = (self.width - width) // 2, (self.height - height) // 2
        if due:
            self.drawn = time.monotonic()
        if self.width - width >= PANEL_MIN:
            left, y = 0, int(self.height * 0.06)
            for place, (words, size) in enumerate(lines if due else []):
                tall = int((self.width - width) / 480 * 70 * size)
                if self.panel.get(place) != words:                              # yalnız değişen satır yazılır (bütün sütun 34 ms sürüyordu)
                    self.panel[place] = words
                    self.pixels[y:y + tall, width:] = strip(words, size, self.width - width, tall)[:max(0, self.height - y)]
                y += tall
        else:
            tall = int(self.height * BAR)
            if due or self.bar is None:
                self.bar = strip(" | ".join(words for words, _ in lines if words), 1.0, self.width, tall)
            if self.height - height >= tall:                                    # şerit görüntünün üstündeki boş yere sığıyor
                top = max(top, tall)
                self.pixels[top - tall:top] = self.bar
            else:
                large[:tall] = self.bar[:, left:left + width]
        self.pixels[top:top + height, left:left + width] = large

    def close(self):
        if self.memory:
            self.pixels[:] = 0
            fcntl.ioctl(self.console, KDSETMODE, KD_TEXT)
            os.close(self.console), os.close(self.file)
            self.memory = self.pixels = None


def strip(words, size, width, tall):
    """Bir satır yazı; yüksekliği tall, sığmayan yazı küçülür. size < 0.6 soluk yazılır."""
    row, scale, margin = np.full((tall, width, 4), (*SHADE, 0), np.uint8), tall * 0.0229, int(0.06 * min(width, 480))
    thick = max(1, round(2.4 * scale))
    wide = cv2.getTextSize(words, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
    scale *= min(1.0, (width - 2 * margin) / max(wide, 1))
    cv2.putText(row, words, (margin, int(tall * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (*(INK if size >= 0.6 else SOFT), 0), max(1, round(2.4 * scale)), cv2.LINE_AA)
    return row
