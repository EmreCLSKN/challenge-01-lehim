#!/usr/bin/env python3
"""Wasteye canlı sistem (kartta, internetsiz).

Kamera (IMX708) -> donanım ISP + donanım ölçekleyici (tiovxisp, tiovxmultiscaler) -> 640x360 kare
-> segmentasyon modeli C7x hızlandırıcıda (TIDL) -> tepsi gözlerinin bulunması -> göz başına kalan
yemek oranı, gram ve CO2e -> tarayıcı arayüzü (http://<kart>:8081) ve günlük kayıt (CSV).

Çalıştırma (kartta, kamera-sunucu servisi durdurulmuş olmalı; kamerayı tek süreç açabilir):
    sudo systemctl stop kamera-sunucu
    sudo bash -c 'source /opt/t3-edgeai-env; python3 src/canli.py --model-dizini model'
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from bolmeler import GOZ_ADLARI, GozAnalizi
from cikarim import Segmentor
from emisyon import TARIFLER, artik_hesabi, katsayi

KOK = Path(__file__).resolve().parent
GOZ_ETIKET = {"sol_ust": "Küçük göz", "sol_uzun": "Uzun göz", "sag_ust": "Büyük göz 1", "sag_alt": "Büyük göz 2"}
VARSAYILAN_MENU = {
    "sol_ust": {"yemek": "Boş göz", "porsiyon_g": 0},
    "sol_uzun": {"yemek": "Yoğurt çorbası", "porsiyon_g": 250},
    "sag_ust": {"yemek": "Etli nohut", "porsiyon_g": 250},
    "sag_alt": {"yemek": "Pirinç pilavı", "porsiyon_g": 200},
}
BOS_TARAMA_SN = 2.0  # boş tepsi / boş zemin taramasında ortalaması alınan süre
ZEMIN_ESIK = 14.0    # boş zeminden bu kadar (LAB) farklı olmayan yer arka plan sayılır
GOZ_RENK = [(255, 200, 80), (120, 220, 120), (90, 170, 255), (230, 120, 230), (160, 160, 160)]  # BGR


def kamera_borusu(g: int, y: int, fps: int) -> str:
    isp = ("tiovxisp sensor-name=imx708 dcc-isp-file=/opt/imaging/imx708/linear/dcc_viss.bin format-msb=9 "
           "sink_0::dcc-2a-file=/opt/imaging/imx708/linear/dcc_2a.bin sink_0::device=/dev/v4l-imx708-subdev0")
    return ("v4l2src device=/dev/video-imx708-cam0 io-mode=dmabuf-import ! queue leaky=2 ! "
            "video/x-bayer,width=1536,height=864,format=rggb10,framerate=60/1 ! " + isp +
            f" ! video/x-raw,format=NV12 ! videorate drop-only=true ! video/x-raw,framerate={fps}/1 ! "
            f"tiovxmultiscaler ! video/x-raw,width={g},height={y} ! videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=true max-buffers=1 sync=false")


class Kamera(threading.Thread):
    def __init__(self, kaynak, g, y, fps):
        super().__init__(daemon=True)
        self.kaynak, self.g, self.y, self.fps = kaynak, g, y, fps
        self.kosul = threading.Condition()
        self.kare, self.sayac = None, 0
        self.start()

    def run(self):
        while True:
            if self.kaynak == "imx708":
                kap = cv2.VideoCapture(kamera_borusu(self.g, self.y, self.fps), cv2.CAP_GSTREAMER)
                ters = True  # tiovxisp çıkışında kırmızı/mavi yer değiştirmiş (ölçüldü)
            else:
                kap = cv2.VideoCapture(int(self.kaynak) if self.kaynak.isdigit() else self.kaynak)
                ters = False
            while kap.isOpened():
                ok, f = kap.read()
                if not ok:
                    break
                # tiovxisp çıkışı RGB sırasında geliyor: model RGB istediği için dönüşüm yok
                if not ters:
                    f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                if f.shape[1] != self.g:
                    f = cv2.resize(f, (self.g, self.y), interpolation=cv2.INTER_AREA)
                with self.kosul:
                    self.kare, self.sayac = f, self.sayac + 1
                    self.kosul.notify_all()
                if not ters:  # video dosyası: gerçek zaman hızında oynat
                    time.sleep(1 / self.fps)
            kap.release()
            time.sleep(1)

    def bekle(self, son):
        with self.kosul:
            self.kosul.wait_for(lambda: self.sayac != son, timeout=2)
            return self.kare, self.sayac


class Kayit:
    """Tepsi başına bir satır: zaman ve her göz için yemek, kalan %, gram, CO2e. Fotoğraf saklanmaz."""

    def __init__(self, dizin: Path):
        self.dizin = dizin
        dizin.mkdir(parents=True, exist_ok=True)
        self.kilit = threading.Lock()

    def dosya(self, gun=None):
        return self.dizin / f"{(gun or dt.date.today()).isoformat()}.csv"

    def ekle(self, satirlar):
        with self.kilit:
            yol = self.dosya()
            yeni = not yol.exists()
            with yol.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if yeni:
                    w.writerow(["zaman", "goz", "yemek", "kalan_yuzde", "gram", "co2e_g"])
                for s in satirlar:
                    w.writerow(s)

    def ozet(self):
        tepsiler, gram, co2 = set(), 0.0, 0.0
        yemekler = {}
        yol = self.dosya()
        if yol.exists():
            with self.kilit, yol.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    tepsiler.add(r["zaman"])
                    g, c = float(r["gram"]), float(r["co2e_g"])
                    gram += g
                    co2 += c
                    y = yemekler.setdefault(r["yemek"], [0.0, 0.0, 0])
                    y[0] += g
                    y[1] += float(r["kalan_yuzde"])
                    y[2] += 1
        return {"tepsi": len(tepsiler), "kg": gram / 1000, "co2e_kg": co2 / 1000,
                "yemekler": sorted(([k, v[0] / 1000, v[1] / v[2]] for k, v in yemekler.items()),
                                   key=lambda x: -x[1])}


class Sistem(threading.Thread):
    def __init__(self, a):
        super().__init__(daemon=True)
        self.seg = Segmentor(a.model_dizini, saglayici=a.saglayici)
        # kamera doğrudan model giriş boyutunda (donanım ölçekleyici): CPU'da yeniden boyutlandırma yok
        self.kamera = Kamera(a.kaynak, self.seg.g, self.seg.y, a.fps)
        self.goz = GozAnalizi()
        self.kayit = Kayit(Path(a.kayit_dizini))
        self.menu_yolu = Path(a.kayit_dizini) / "menu.json"
        self.menu = json.loads(self.menu_yolu.read_text(encoding="utf-8")) if self.menu_yolu.exists() \
            else dict(VARSAYILAN_MENU)
        self.dolu_kaplama = a.dolu_kaplama
        # Boş tepsi taraması: boş tepside modelin "yemek" sandığı oran (silik iz, leke, parlama) her göz
        # için kaydedilir ve ölçümden düşülür.
        self.bos_yolu = Path(a.kayit_dizini) / "bos_tepsi.json"
        self.taban = json.loads(self.bos_yolu.read_text(encoding="utf-8")) if self.bos_yolu.exists() else {}
        self._bos_bitis, self._bos_ornek = None, []
        self._kaydetme = False  # bu tepsi (boş tepsi taraması) günlük kayda yazılmaz
        # Boş zemin taraması: kameranın altı boşken zemin (masa) öğrenilir. Zeminden farklı olmayan yer
        # model ne derse desin tepsi ya da yemek sayılmaz (masayı tepsi sanma hatası için).
        self.zemin_yolu = Path(a.kayit_dizini) / "bos_zemin.npy"
        self.zemin = np.load(self.zemin_yolu) if self.zemin_yolu.exists() else None
        self._zemin_bitis, self._zemin_ornek = None, []
        self.kosul = threading.Condition()
        self.jpeg, self.jsayac = None, 0
        self.durum = {"fps": 0.0, "model_ms": 0.0, "tepsi_var": False, "gozler": [], "son_tepsi": None,
                      "bos_tepsi": self._bos_durum("hazir" if self.taban else "yok"),
                      "bos_zemin": {"durum": "hazir" if self.zemin is not None else "yok", "mesaj": ""}}
        self._ema = None
        self._tepsi_bas = self._tepsi_son = None
        self._son_kare = None
        threading.Thread(target=self._kodlayici, daemon=True).start()
        self.start()

    def menu_kaydet(self, yeni):
        for ad, v in yeni.items():
            if ad in self.menu and v.get("yemek") in TARIFLER:
                self.menu[ad] = {"yemek": v["yemek"], "porsiyon_g": float(v.get("porsiyon_g", 200))}
        self.menu_yolu.write_text(json.dumps(self.menu, ensure_ascii=False, indent=1), encoding="utf-8")

    def _bos_durum(self, d, mesaj=""):
        return {"durum": d, "mesaj": mesaj, "taban": {k: round(v * 100, 1) for k, v in self.taban.items()}}

    def bos_tara(self, sil=False):
        if sil:
            self.taban = {}
            self.bos_yolu.unlink(missing_ok=True)
            self.durum["bos_tepsi"] = self._bos_durum("yok", "Boş tepsi kaydı silindi")
            return
        self._bos_ornek, self._bos_bitis = [], time.time() + BOS_TARAMA_SN
        self.durum["bos_tepsi"] = self._bos_durum("taraniyor", "Boş tepsi taranıyor, kıpırdatmayın")

    def _bos_adim(self, sonuc, simdi):
        if self._bos_bitis is None:
            return
        if sonuc:
            self._kaydetme = True
            self._bos_ornek.append(np.array(sonuc[1]))
        if simdi < self._bos_bitis:
            return
        self._bos_bitis = None
        if len(self._bos_ornek) < 10:
            self.durum["bos_tepsi"] = self._bos_durum("hata", "Tepsi görülmedi: boş tepsiyi kameranın altına koyup tekrar deneyin")
            return
        ort = np.mean(self._bos_ornek, 0)
        if max(o for ad, o in zip(GOZ_ADLARI, ort) if ad != "catal") > 0.35:
            self.durum["bos_tepsi"] = self._bos_durum(
                "hazir" if self.taban else "yok", "Tepsi boş görünmüyor (bir gözde yemek var), kaydedilmedi")
            return
        self.taban = {ad: float(o) for ad, o in zip(GOZ_ADLARI, ort) if ad != "catal"}
        self.bos_yolu.write_text(json.dumps(self.taban, indent=1), encoding="utf-8")
        self.durum["bos_tepsi"] = self._bos_durum("hazir", "Boş tepsi kaydedildi")

    def zemin_tara(self, sil=False):
        if sil:
            self.zemin = None
            self.zemin_yolu.unlink(missing_ok=True)
            self.durum["bos_zemin"] = {"durum": "yok", "mesaj": "Boş zemin kaydı silindi"}
            return
        self._zemin_ornek, self._zemin_bitis = [], time.time() + BOS_TARAMA_SN
        self.durum["bos_zemin"] = {"durum": "taraniyor", "mesaj": "Zemin taranıyor, kamera altında bir şey olmasın"}

    @staticmethod
    def _lab(kare, boyut):
        return cv2.cvtColor(cv2.resize(kare, boyut, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB).astype(np.float32)

    def _zemin_adim(self, kare, boyut, simdi):
        if self._zemin_bitis is None:
            return
        self._zemin_ornek.append(self._lab(kare, boyut))
        if simdi < self._zemin_bitis:
            return
        self._zemin_bitis = None
        y = np.stack(self._zemin_ornek)
        if len(y) < 10 or float(np.abs(y - y.mean(0)).mean()) > 4.0:
            durum = "hazir" if self.zemin is not None else "yok"
            self.durum["bos_zemin"] = {"durum": durum, "mesaj": "Görüntü kıpırdadı, zemin kaydedilmedi; tekrar deneyin"}
            return
        self.zemin = np.median(y, 0).astype(np.float32)
        np.save(self.zemin_yolu, self.zemin)
        self.durum["bos_zemin"] = {"durum": "hazir", "mesaj": "Boş zemin kaydedildi"}

    def _zeminden_farkli(self, kare, boyut):
        """Boş zeminden farklı bölge (delikleri doldurulmuş). Pozlama kayması kenar şeritten ölçülür."""
        lab = self._lab(kare, boyut)
        kenar = np.ones(lab.shape[:2], bool)
        kenar[4:-4, 4:-4] = False
        kayma = np.median(lab[kenar] - self.zemin[kenar], 0)
        kayma[1:] = 0  # yalnız parlaklık kayması düzeltilir
        d = np.abs(lab - self.zemin - kayma)
        fark = (0.5 * d[..., 0] + d[..., 1] + d[..., 2] > ZEMIN_ESIK).astype(np.uint8)
        fark = cv2.morphologyEx(fark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fark = cv2.morphologyEx(fark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        kont, _ = cv2.findContours(fark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dolu = np.zeros_like(fark)
        cv2.drawContours(dolu, [k for k in kont if cv2.contourArea(k) > 40], -1, 1, -1)
        return dolu.astype(bool)

    def _gozler(self, oranlar):
        g = []
        for ad, o in zip(GOZ_ADLARI, oranlar):
            if ad == "catal":
                continue
            t = self.taban.get(ad, 0.0)
            o = max(0.0, (o - t) / (1 - t))  # boş tepside görünen yalancı yemek payı düşülür
            m = self.menu[ad]
            h = artik_hesabi(o, m["yemek"], m["porsiyon_g"], self.dolu_kaplama)
            g.append({"ad": ad, "etiket": GOZ_ETIKET[ad], "yemek": m["yemek"], "porsiyon_g": m["porsiyon_g"],
                      "katsayi": round(katsayi(m["yemek"]), 2), **{k: round(v, 1) for k, v in h.items()}})
        return g

    def _tepsi_olayi(self, var, simdi):
        """Tepsi en az 1 sn görünüp sonra 0,8 sn kaybolunca bir tepsi kaydı yazılır."""
        if var:
            self._tepsi_bas = self._tepsi_bas or simdi
            self._tepsi_son = simdi
            return
        if self._tepsi_bas and simdi - self._tepsi_son > 0.8:
            if self._tepsi_son - self._tepsi_bas > 1.0 and self._ema is not None and not self._kaydetme:
                gozler = self._gozler(self._ema)
                zaman = dt.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
                self.kayit.ekle([[zaman, g["ad"], g["yemek"], g["kalan_yuzde"], g["gram"], g["co2e_g"]]
                                 for g in gozler])
                self.durum["son_tepsi"] = {"zaman": zaman[11:], "gozler": gozler,
                                           "co2e_g": round(sum(g["co2e_g"] for g in gozler), 1),
                                           "gram": round(sum(g["gram"] for g in gozler), 1)}
            self._tepsi_bas = self._tepsi_son = None
            self._ema = None
            self._kaydetme = False

    def run(self):
        sayac, t_son, fps = 0, time.time(), 0.0
        son_kare_zamani = time.time()
        while True:
            kare, yeni = self.kamera.bekle(sayac)
            if yeni == sayac or kare is None:
                # bekçi: kamera 10 sn kare vermezse süreç çıkar, systemd yeniden başlatır
                if time.time() - son_kare_zamani > 10:
                    print("kamera kare vermiyor, yeniden başlatılıyor", flush=True)
                    self.seg.kapat()  # TIDL belleğini bırak (sızıntı olmasın)
                    os._exit(3)
                continue
            sayac, son_kare_zamani = yeni, time.time()
            t0 = time.perf_counter()
            lg = self.seg.logit(self.seg.tensor_rgb(kare))[0]
            model_ms = (time.perf_counter() - t0) * 1000
            # göz analizi logit çözünürlüğünde (128x72): hızlı. Ekran maskesi kodlayıcıda büyütülür.
            kucuk = np.argmax(lg, 0).astype(np.uint8)
            boyut = (kucuk.shape[1], kucuk.shape[0])
            self._zemin_adim(kare, boyut, time.time())
            if self.zemin is not None and self._zemin_bitis is None and self.zemin.shape[:2] == kucuk.shape:
                kucuk[~self._zeminden_farkli(kare, boyut)] = 0
            # göz yerleşimi yavaş değişir: analiz iki karede bir (görüntü her karede güncellenir)
            self._n = getattr(self, "_n", 0) + 1
            if self._n % 2 or not hasattr(self, "_son_sonuc"):
                self._son_sonuc = self.goz.analiz(kucuk)
            sonuc = self._son_sonuc
            simdi = time.time()
            if sonuc:
                _, oran = sonuc
                oran = np.array(oran)
                self._ema = oran if self._ema is None else 0.7 * self._ema + 0.3 * oran
            self._bos_adim(sonuc, simdi)
            self._tepsi_olayi(sonuc is not None, simdi)
            n_pencere = getattr(self, "_np", 0) + 1  # son ~1 sn'de işlenen kare sayısı
            if simdi - t_son >= 1.0:
                fps, n_pencere, t_son = n_pencere / (simdi - t_son), 0, simdi
            self._np = n_pencere
            self.durum.update({"kamera_sayac": self.kamera.sayac, "fps": round(fps, 1), "model_ms": round(model_ms, 1), "tepsi_var": sonuc is not None,
                               "gozler": self._gozler(self._ema) if self._ema is not None else []})
            with self.kosul:
                self._son_kare = (kare, lg, sonuc, kucuk.shape)
                self.kosul.notify_all()

    def _kodlayici(self):
        """Çizim ve JPEG ayrı iş parçacığında: model döngüsünü yavaşlatmaz."""
        renk = np.array([[0, 0, 0], [255, 170, 40], [40, 150, 255]], np.uint8)
        while True:
            with self.kosul:
                self.kosul.wait_for(lambda: self._son_kare is not None, timeout=2)
                is_ = self._son_kare
                self._son_kare = None
            if is_ is None:
                continue
            kare, lg, sonuc, kb = is_
            kare = cv2.cvtColor(kare, cv2.COLOR_RGB2BGR)
            h, w = kare.shape[:2]
            buyuk = np.argmax(np.stack([cv2.resize(c, (w // 2, h // 2), interpolation=cv2.INTER_LINEAR) for c in lg]), 0)
            m = cv2.resize(buyuk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            kat = np.zeros_like(kare)
            kat[:] = renk[2]
            karisim = cv2.addWeighted(kare, 0.45, kat, 0.55, 0)
            cizim = np.where((m == 2)[..., None], karisim, kare)
            if sonuc:
                cg, _ = sonuc
                k = w / kb[1]
                for i, c in enumerate(cg[:-1]):
                    p = np.round(c * k).astype(np.int32)
                    cv2.polylines(cizim, [p], True, GOZ_RENK[i], 2, cv2.LINE_AA)
                    cv2.putText(cizim, str(i + 1), tuple(p[0] + 6 + np.array([0, 16])), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, GOZ_RENK[i], 2, cv2.LINE_AA)
            ok, enc = cv2.imencode(".jpg", cizim, [cv2.IMWRITE_JPEG_QUALITY, 75])
            with self.kosul:
                self.jpeg, self.jsayac = enc.tobytes(), self.jsayac + 1
                self.kosul.notify_all()

    def bekle_jpeg(self, son):
        with self.kosul:
            self.kosul.wait_for(lambda: self.jsayac != son, timeout=2)
            return self.jpeg, self.jsayac


def isleyici(s: Sistem):
    arayuz = (KOK / "arayuz.html").read_bytes()

    class I(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _gonder(self, tur, govde, kod=200, ek=None):
            self.send_response(kod)
            self.send_header("Content-Type", tur)
            self.send_header("Content-Length", str(len(govde)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (ek or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(govde)

        def _json(self, d):
            self._gonder("application/json; charset=utf-8", json.dumps(d, ensure_ascii=False).encode())

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._gonder("text/html; charset=utf-8", arayuz)
            elif self.path == "/durum":
                self._json({**s.durum, "bugun": s.kayit.ozet()})
            elif self.path == "/menu":
                self._json({"menu": s.menu, "etiket": GOZ_ETIKET,
                            "yemekler": {k: round(katsayi(k), 2) for k in TARIFLER}})
            elif self.path == "/rapor.csv":
                yol = s.kayit.dosya()
                self._gonder("text/csv; charset=utf-8", yol.read_bytes() if yol.exists() else b"",
                             ek={"Content-Disposition": f"attachment; filename=wasteye-{yol.stem}.csv"})
            elif self.path.startswith("/akis.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                self.end_headers()
                n = 0
                try:
                    while True:
                        j, n = s.bekle_jpeg(n)
                        if j:
                            self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                             % len(j) + j + b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
            else:
                self._gonder("text/plain", b"yok", 404)

        def do_POST(self):
            if self.path == "/menu":
                n = int(self.headers.get("Content-Length", 0))
                s.menu_kaydet(json.loads(self.rfile.read(n) or b"{}"))
                self._json({"menu": s.menu})
            elif self.path in ("/bos-zemin", "/bos-zemin/sil"):
                s.zemin_tara(sil=self.path.endswith("/sil"))
                self._json(s.durum["bos_zemin"])
            elif self.path in ("/bos-tepsi", "/bos-tepsi/sil"):
                s.bos_tara(sil=self.path.endswith("/sil"))
                self._json(s.durum["bos_tepsi"])
            else:
                self._gonder("text/plain", b"yok", 404)

    return I


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dizini", default=str(KOK.parent / "model"))
    p.add_argument("--saglayici", default="tidl", choices=["tidl", "cpu"])
    p.add_argument("--kaynak", default="imx708", help="imx708, USB kamera numarası ya da video dosyası")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--dolu-kaplama", type=float, default=0.85)
    p.add_argument("--kayit-dizini", default=str(KOK.parent / "kayit"))
    p.add_argument("--port", type=int, default=8081)
    a = p.parse_args()
    s = Sistem(a)
    print(f"Wasteye: http://0.0.0.0:{a.port}  ({s.seg.saglayici})", flush=True)
    try:
        ThreadingHTTPServer(("0.0.0.0", a.port), isleyici(s)).serve_forever()
    except KeyboardInterrupt:  # systemd SIGINT ile durdurur
        pass
    finally:
        s.seg.kapat()
        os._exit(0)


if __name__ == "__main__":
    main()
