#!/usr/bin/env python3
"""Canli demo: drone kamerasi akisini T3 Gemstone O1 uzerinde isler ve tarayicida gosterir.

Kaynak: Gazebo simulasyonunda ucan drone'un kamera kareleri (sirali JPEG klasoru) ya da bir
USB/CSI kamera (--kamera /dev/videoX, OpenCV varsa). Kareler gercek zamanli hizda (varsayilan
12 kare/sn) okunur; her kare kart uzerinde TIDL hizlandiricisiyla islenir.

Cikti: http://localhost:8080 adresinde MJPEG akisi + terminalde kare basina sonuc satiri.
"""
import argparse
import functools
import glob
import http.server
import io
import os
import socketserver
import sys
import threading
import time

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cikarim import Algilayici, SINIFLAR, SINIF_TR  # noqa: E402

RENK = {0: (230, 40, 40), 1: (40, 200, 70), 2: (255, 200, 0), 3: (150, 150, 150),
        4: (60, 160, 255), 5: (170, 80, 220)}
# guvenlik acisindan dikkat gerektiren durumlar kirmizi, normal durumlar yesil/gri


@functools.lru_cache(maxsize=None)
def font(boyut):  # yazi tipi bir kez yuklenir; her karede diskten okumak kartta cok yavas
    for yol in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(yol):
            return ImageFont.truetype(yol, boyut)
    try:
        return ImageFont.load_default(size=boyut)  # Pillow >= 10.1: olceklenebilir yerlesik yazi tipi
    except TypeError:
        return ImageFont.load_default()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


class KararliTespit:
    """Tek karelik yanlis tespitleri ayiklar: bir nesne son PENCERE karenin en az GEREKEN'inde
    (ayni nesne turu, kutular ortusuyor) goruldugunde ekrana yazilir. Durum (acik/kapali), nesnenin
    son karelerdeki tespitlerinin skor agirlikli cogunlugudur. Model ciktisini degistirmez;
    yalnizca gosterim ve ev raporu icindir (resmi olcum her kareyi ayri degerlendirir)."""

    def __init__(self, pencere=5, gereken=3, kayip=4, iou_esik=0.25):
        self.pencere, self.gereken, self.kayip, self.iou_esik = pencere, gereken, kayip, iou_esik
        self.izler = []

    def guncelle(self, tahmin):
        for iz in self.izler:
            iz["gecmis"].append(None)
        for c, skor, *kutu in sorted(tahmin, key=lambda t: -t[1]):
            tur = SINIFLAR[c].split("_")[0]
            aday = [iz for iz in self.izler if iz["tur"] == tur and iz["gecmis"][-1] is None
                    and iou(iz["kutu"], kutu) >= self.iou_esik]
            if aday:
                iz = max(aday, key=lambda z: iou(z["kutu"], kutu))
            else:
                iz = {"tur": tur, "gecmis": [None], "kayip": 0, "onayli": 0}
                self.izler.append(iz)
            iz["gecmis"][-1] = (c, skor)
            iz["kutu"] = kutu
        cikti, biten = [], []
        for iz in self.izler:
            iz["gecmis"] = iz["gecmis"][-self.pencere:]
            iz["kayip"] = 0 if iz["gecmis"][-1] else iz["kayip"] + 1
            goruldu = [g for g in iz["gecmis"] if g]
            if len(goruldu) >= self.gereken:
                oy = {}
                for c, s in goruldu:
                    oy[c] = oy.get(c, 0.0) + s
                c = max(oy, key=oy.get)
                iz["onayli"] += 1
                iz["durum"] = c
                if iz["gecmis"][-1]:
                    cikti.append((c, max(s for k, s in goruldu if k == c), *iz["kutu"]))
            if iz["kayip"] > self.kayip:
                biten.append(iz)
        self.izler = [iz for iz in self.izler if iz not in biten]
        return cikti


class EvRaporu:
    """Ucus boyunca kararli olarak gorulen nesne durumlarini biriktirir (nesne turu -> gorulen durumlar)."""
    SIRA = ["vana", "isik", "perde"]
    AD = {"vana": "Vana", "isik": "Isik", "perde": "Perde"}

    def __init__(self, en_az=6):
        self.en_az = en_az
        self.gorulen = {}  # tur -> {sinif: ilk goruldugu kare}

    def guncelle(self, izci, n):
        for iz in izci.izler:
            if iz["onayli"] >= self.en_az:
                self.gorulen.setdefault(iz["tur"], {}).setdefault(iz["durum"], n)

    def satirlar(self):
        out = []
        for tur in self.SIRA:
            if tur not in self.gorulen:
                continue
            durumlar = sorted(self.gorulen[tur], key=self.gorulen[tur].get)
            metin = ", ".join(SINIF_TR[SINIFLAR[c]].split(" ", 1)[1].lower() for c in durumlar)
            uyari = tur == "vana" and SINIFLAR.index("vana_acik") in durumlar
            out.append((f"{self.AD[tur]}: {metin}", (255, 90, 90) if uyari else (230, 230, 230)))
        if any(r[1][0] == 255 for r in out):
            out.append(("! Acik vana var", (255, 90, 90)))
        return out


class Yayin:
    def __init__(self):
        self.kilit = threading.Condition()
        self.jpeg = None

    def koy(self, jpeg):
        with self.kilit:
            self.jpeg = jpeg
            self.kilit.notify_all()


def sunucu_baslat(yayin, port):
    class Isleyici(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(
                    b"<html><body style='margin:0;background:#111;display:flex;justify-content:center'>"
                    b"<img src='/akis' style='max-height:100vh'></body></html>")
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.end_headers()
            try:
                while True:
                    with yayin.kilit:
                        yayin.kilit.wait(timeout=2)
                        j = yayin.jpeg
                    if j is None:
                        continue
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                     str(len(j)).encode() + b"\r\n\r\n" + j + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    class Sunucu(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    s = Sunucu(("0.0.0.0", port), Isleyici)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def kareler_klasor(klasor, fps, dongu):
    dosyalar = sorted(glob.glob(os.path.join(klasor, "*.jpg")))
    if not dosyalar:
        raise FileNotFoundError(f"{klasor} icinde .jpg yok")
    aralik = 1.0 / fps
    while True:
        sonraki = time.perf_counter()
        for d in dosyalar:
            yield Image.open(d).convert("RGB"), os.path.basename(d)
            sonraki += aralik
            bekle = sonraki - time.perf_counter()
            if bekle > 0:
                time.sleep(bekle)
        if not dongu:
            return


def kareler_kamera(aygit):
    import cv2  # yalnizca kamera modunda gerekir
    cap = cv2.VideoCapture(aygit)
    while True:
        ok, kare = cap.read()
        if not ok:
            return
        yield Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)), None


def ciz(im, tahmin, ms, fps, cihaz, kaynak, takip=None, rapor=None):
    W, H = im.size
    olcek = max(1.0, 640 / W)  # kucuk kaynaklar 640'a buyutulur; 640x480 kaynak oldugu gibi cizilir
    if olcek > 1.0:
        im = im.resize((int(W * olcek), int(H * olcek)), Image.BILINEAR)
    else:
        im = im.copy()
    cz = ImageDraw.Draw(im)
    f_kucuk, f_orta = font(13), font(15)
    durumlar = {}
    for c, skor, x0, y0, x1, y1 in tahmin:
        x0, y0, x1, y1 = x0 * olcek, y0 * olcek, x1 * olcek, y1 * olcek
        renk = RENK.get(c, (255, 255, 255))
        cz.rectangle([x0, y0, x1, y1], outline=renk, width=3)
        etiket = f"{SINIF_TR[SINIFLAR[c]]} {skor:.2f}"
        tw = cz.textlength(etiket, font=f_kucuk)
        ey = y0 - 18 if y0 >= 44 else y0 + 2  # kutu ustteki seride degiyorsa etiketi kutunun icine yaz
        cz.rectangle([x0, ey, x0 + tw + 8, ey + 18], fill=renk)
        cz.text((x0 + 4, ey + 1), etiket, fill=(0, 0, 0), font=f_kucuk)
        tur = SINIFLAR[c].split("_")[0]
        if tur not in durumlar or durumlar[tur][1] < skor:
            durumlar[tur] = (SINIF_TR[SINIFLAR[c]], skor, renk)
    # ust bilgi seridi
    cz.rectangle([0, 0, im.width, 26], fill=(0, 0, 0))
    cz.text((8, 5), f"T3 Gemstone O1 | {cihaz} | model: {ms:.1f} ms | akis: {fps:.1f} kare/sn",
            fill=(255, 255, 255), font=f_orta)
    # alt durum paneli
    y = im.height - 26
    cz.rectangle([0, y, im.width, im.height], fill=(0, 0, 0))
    x = 10
    for tur in ["vana", "isik", "perde"]:
        if tur in durumlar:
            metin, _, renk = durumlar[tur]
            cz.text((x, y + 5), metin, fill=renk, font=f_orta)
            x += cz.textlength(metin, font=f_orta) + 24
    cz.text((im.width - cz.textlength(kaynak, font=f_kucuk) - 10, y + 6), kaynak,
            fill=(180, 180, 180), font=f_kucuk)
    if takip is not None:  # sag ustte drone'u disaridan gosteren kucuk pencere (yalnizca gosterim)
        tw = im.width // 4
        t = takip.resize((tw, int(tw * takip.height / takip.width)), Image.BILINEAR, reducing_gap=2.0)
        x0, y0 = im.width - tw - 8, 34
        im.paste(t, (x0, y0))
        cz.rectangle([x0 - 2, y0 - 2, x0 + tw + 1, y0 + t.height + 1], outline=(255, 255, 255), width=2)
        cz.text((x0 + 4, y0 + t.height - 15), "drone (dis kamera)", fill=(255, 255, 255), font=font(11))
    if rapor:  # sol ustte: ucus boyunca gorulen durumlarin ozeti (panel yalnizca degisince yeniden cizilir)
        im.paste(rapor_paneli(tuple(rapor)), (8, 34))
    return im


@functools.lru_cache(maxsize=64)
def rapor_paneli(rapor):
    f_r = font(13)
    satirlar = (("Ev raporu", (255, 230, 0)),) + rapor
    gen = int(max(f_r.getlength(m) for m, _ in satirlar)) + 16
    p = Image.new("RGB", (gen, 8 + 18 * len(satirlar)), (0, 0, 0))
    cz = ImageDraw.Draw(p)
    for i, (m, renk) in enumerate(satirlar):
        cz.text((8, 4 + 18 * i), m, fill=renk, font=f_r)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--kareler", help="simulasyon kamera karelerinin klasoru")
    ap.add_argument("--kamera", help="USB/CSI kamera aygiti, ornek /dev/video2")
    ap.add_argument("--takip", help="istege bagli: drone'u disaridan gosteren kareler (ayni dosya adlari)")
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--esik", type=float, default=0.4)
    ap.add_argument("--dongu", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--kaydet", help="islenmis kareleri bu klasore JPEG olarak da yaz (demo videosu icin)")
    ap.add_argument("--ham", action="store_true",
                    help="kararli tespit ve ev raporu olmadan, her karenin ham model ciktisini goster")
    a = ap.parse_args()
    izci, rapor = (None, None) if a.ham else (KararliTespit(), EvRaporu())
    if a.kaydet:
        os.makedirs(a.kaydet, exist_ok=True)

    alg = Algilayici(a.model, hizlandirici=not a.cpu, esik=a.esik)
    yayin = Yayin()
    sunucu_baslat(yayin, a.port)
    print(f"Model yuklendi: {alg.cihaz}. Goruntu: http://localhost:{a.port}", flush=True)
    if a.kamera:
        kaynak, akis = "Kaynak: kamera", kareler_kamera(a.kamera)
    else:
        kaynak, akis = "Kaynak: Gazebo simulasyonu (drone kamerasi)", kareler_klasor(a.kareler, a.fps, a.dongu)

    son = time.perf_counter()
    fps_ort = 0.0
    for n, (im, ad) in enumerate(akis):
        tahmin, ms = alg.tahmin(im)
        takip = None
        if a.takip and ad and os.path.exists(os.path.join(a.takip, ad)):
            takip = Image.open(os.path.join(a.takip, ad))
            takip.draft("RGB", (takip.width // 4, takip.height // 4))  # JPEG'i dogrudan kucuk coz
            takip = takip.convert("RGB")
        simdi = time.perf_counter()
        anlik = 1.0 / max(simdi - son, 1e-6)
        son = simdi
        fps_ort = anlik if n == 0 else 0.9 * fps_ort + 0.1 * anlik
        gosterilen = tahmin
        if izci:
            gosterilen = izci.guncelle(tahmin)
            rapor.guncelle(izci, n)
        cikti = ciz(im, gosterilen, ms, fps_ort, alg.cihaz, kaynak, takip, rapor.satirlar() if rapor else None)
        b = io.BytesIO()
        cikti.save(b, format="JPEG", quality=85)
        yayin.koy(b.getvalue())
        if a.kaydet:
            with open(os.path.join(a.kaydet, f"kare_{n:05d}.jpg"), "wb") as f:
                f.write(b.getvalue())
        ozet = ", ".join(f"{SINIF_TR[SINIFLAR[c]]}({s:.2f})" for c, s, *_ in tahmin) or "-"
        print(f"kare {n:04d} | {ms:5.1f} ms | akis {fps_ort:4.1f} kare/sn | {ozet}", flush=True)


if __name__ == "__main__":
    main()
