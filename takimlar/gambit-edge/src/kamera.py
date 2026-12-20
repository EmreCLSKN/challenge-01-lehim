"""Kamera, kalibrasyon ve ekrana çizim yardımcıları (kartta çalışır)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

import tahta

KALIBRASYON = Path(__file__).resolve().parent.parent / "ayarlar" / "kalibrasyon.json"


class HikrobotKamera:
    """USB3 Vision kamera (Hikrobot MV-CU020-90UC) için cv2.VideoCapture benzeri sarmalayıcı.

    Kamera UVC değildir, /dev/video* olarak görünmez; görüntü Aravis ile alınır
    (apt: aravis-tools gir1.2-aravis-0.8 python3-gi). Ham Bayer (BayerGB8) görüntü
    OpenCV ile BGR'ye çevrilir. GenICam ve OpenCV Bayer adları bir satır kaydığı için
    GenICam BayerGB8 -> cv2.COLOR_BayerGR2BGR.
    """

    BAYER = {"BayerGB8": cv2.COLOR_BayerGR2BGR, "BayerRG8": cv2.COLOR_BayerBG2BGR,
             "BayerGR8": cv2.COLOR_BayerGB2BGR, "BayerBG8": cv2.COLOR_BayerRG2BGR}

    def __init__(self, pozlama_us: float = 20000, fps: float = 10):
        import gi
        gi.require_version("Aravis", "0.8")
        from gi.repository import Aravis
        self._A = Aravis
        self.cam = Aravis.Camera.new(None)
        for ayar in (lambda: self.cam.set_exposure_time_auto(Aravis.Auto.OFF),
                     lambda: self.cam.set_exposure_time(pozlama_us),
                     lambda: self.cam.set_gain_auto(Aravis.Auto.CONTINUOUS),
                     lambda: self.cam.set_string("BalanceWhiteAuto", "Continuous"),
                     lambda: self.cam.set_frame_rate(fps)):
            try:
                ayar()
            except Exception:  # bazı modellerde bazı ayarlar yok
                pass
        self.donusum = self.BAYER.get(self.cam.get_pixel_format_as_string())
        self.akis = self.cam.create_stream(None, None)
        for _ in range(4):
            self.akis.push_buffer(Aravis.Buffer.new_allocate(self.cam.get_payload()))
        self.cam.start_acquisition()
        self._acik = True

    def isOpened(self) -> bool:
        return self._acik

    def grab(self) -> bool:
        return True  # read() zaten kuyruktaki en güncel kareyi döndürür

    def set(self, *_):
        return False

    def read(self):
        A = self._A
        son = None
        while True:  # kuyruktakileri boşalt, en günceli al
            b = self.akis.try_pop_buffer() if son is not None else self.akis.timeout_pop_buffer(2_000_000)
            if b is None:
                break
            if b.get_status() == A.BufferStatus.SUCCESS:
                h, w = b.get_image_height(), b.get_image_width()
                son = np.frombuffer(b.get_data(), np.uint8).reshape(h, w).copy()
            self.akis.push_buffer(b)
            if son is None:
                continue
        if son is None:
            return False, None
        img = cv2.cvtColor(son, self.donusum) if self.donusum is not None else cv2.cvtColor(son, cv2.COLOR_GRAY2BGR)
        return True, img

    def release(self):
        if self._acik:
            self.cam.stop_acquisition()
            self._acik = False


def kamera_ac(kaynak: str, genislik: int = 1280, yukseklik: int = 720):
    """kaynak: 'hikrobot' (USB3 Vision, Aravis), '0', '/dev/video2' ya da GStreamer boru hattı."""
    if kaynak in ("hikrobot", "aravis"):
        return HikrobotKamera()
    if kaynak.isdigit():
        cap = cv2.VideoCapture(int(kaynak), cv2.CAP_V4L2)
    elif "!" in kaynak:
        cap = cv2.VideoCapture(kaynak, cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(kaynak, cv2.CAP_V4L2)
    if "!" not in kaynak:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"Kamera açılamadı: {kaynak}")
    return cap


def kare_al(cap: cv2.VideoCapture, atla: int = 2) -> np.ndarray:
    """Tampondaki eski kareleri atlayıp güncel kareyi döndürür."""
    for _ in range(atla):
        cap.grab()
    ok, img = cap.read()
    if not ok:
        raise SystemExit("Kameradan görüntü alınamadı")
    return img


def kalibrasyon_oku(yol: Path = KALIBRASYON) -> np.ndarray:
    if not yol.exists():
        raise SystemExit(f"Kalibrasyon yok: panelde (http://<kart>:8080) dört köşeyi seçin ({yol})")
    return np.float32(json.loads(yol.read_text())["koseler"])


def kalibrasyon_yaz(koseler, yol: Path = KALIBRASYON):
    yol.parent.mkdir(parents=True, exist_ok=True)
    yol.write_text(json.dumps({"koseler": np.asarray(koseler).tolist(), "sira": "a8,h8,h1,a1"}, indent=1))


def otomatik_koseler(img: np.ndarray):
    """Boş tahtada 7x7 iç köşeyi bulup dış köşeleri çıkarır. Sıra görüntüde sol üstten saat yönü."""
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ic = None
    # Farklı ölçek ve ayarları sırayla dene (gölge, çerçeve yazıları vb. tek bir ayarı şaşırtabiliyor)
    for olcek in (1.0, 0.5, 0.35):
        s = cv2.resize(gri, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA) if olcek < 1 else gri
        for bayrak in (cv2.CALIB_CB_NORMALIZE_IMAGE, 0, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY):
            ok, c = cv2.findChessboardCornersSB(s, (7, 7), flags=bayrak)
            if ok:
                ic = c / olcek
                break
        if ic is None:
            ok, c = cv2.findChessboardCorners(s, (7, 7), flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if ok:
                c = cv2.cornerSubPix(s, c, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
                ic = c / olcek
        if ic is not None:
            break
    if ic is None:
        return None
    ideal = np.float32([[c + 1, r + 1] for r in range(7) for c in range(7)])
    H, _ = cv2.findHomography(ideal, ic.reshape(-1, 2))
    dis = cv2.perspectiveTransform(np.float32([[0, 0], [8, 0], [8, 8], [0, 8]]).reshape(-1, 1, 2), H)
    return tahta.koseleri_sirala(dis.reshape(4, 2))


# ------------------------------------------------------------------ çizim
TASLAR = {"K": "S", "Q": "V", "R": "K", "B": "F", "N": "A", "P": "P"}  # Türkçe kısaltmalar


def dijital_tahta(fen_tas: str, boy: int = 480, vurgu: list[str] | None = None,
                  ok: tuple[str, str] | None = None) -> np.ndarray:
    """FEN taş kısmından basit bir tahta resmi (beyaz altta)."""
    k = boy // 8
    img = np.zeros((boy, boy, 3), np.uint8)
    t = tahta.fen_tahta(fen_tas)
    for r in range(8):
        for c in range(8):
            ad = f"{tahta.SUTUNLAR[c]}{8 - r}"
            renk = (181, 217, 240) if (r + c) % 2 == 0 else (99, 136, 181)
            if vurgu and ad in vurgu:
                renk = (90, 200, 230)
            cv2.rectangle(img, (c * k, r * k), ((c + 1) * k, (r + 1) * k), renk, -1)
            p = t.get(ad)
            if p:
                beyaz = p.isupper()
                merkez = (c * k + k // 2, r * k + k // 2)
                cv2.circle(img, merkez, int(k * 0.38), (245, 245, 245) if beyaz else (30, 30, 30), -1)
                cv2.circle(img, merkez, int(k * 0.38), (0, 0, 0), 2)
                harf = TASLAR[p.upper()]
                (w, h), _ = cv2.getTextSize(harf, cv2.FONT_HERSHEY_DUPLEX, k / 60, 2)
                cv2.putText(img, harf, (merkez[0] - w // 2, merkez[1] + h // 2), cv2.FONT_HERSHEY_DUPLEX, k / 60,
                            (20, 20, 20) if beyaz else (235, 235, 235), 2, cv2.LINE_AA)
    if ok:
        def m(ad):
            return (tahta.SUTUNLAR.index(ad[0]) * k + k // 2, (8 - int(ad[1])) * k + k // 2)
        cv2.arrowedLine(img, m(ok[0]), m(ok[1]), (40, 170, 40), max(3, k // 12), tipLength=0.25)
    return img


def yazi(img, satirlar: list[str], x: int = 12, y: int = 30, olcek: float = 0.8, renk=(255, 255, 255)):
    for i, s in enumerate(satirlar):
        yy = y + int(i * 34 * olcek)
        cv2.putText(img, s, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, olcek, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, 2, cv2.LINE_AA)
    return img


def yan_yana(sol: np.ndarray, sag: np.ndarray, yukseklik: int = 540) -> np.ndarray:
    def olcek(im):
        o = yukseklik / im.shape[0]
        return cv2.resize(im, (int(im.shape[1] * o), yukseklik))
    return np.hstack([olcek(sol), olcek(sag)])


def koseleri_ciz(img, koseler):
    img = img.copy()
    pts = np.int32(koseler)
    cv2.polylines(img, [pts], True, (0, 255, 0), 2)
    for ad, p in zip(("a8", "h8", "h1", "a1"), pts):
        cv2.circle(img, tuple(int(v) for v in p), 6, (0, 0, 255), -1)
        yazi(img, [ad], int(p[0]) + 8, int(p[1]) - 8, 0.7)
    return img
