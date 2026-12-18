"""Kameradan canlı insan ve araç tespiti; görüntü, kutular ve FPS tarayıcıda.

Kartta (root gerekir: TIDL hızlandırıcısı):
    sudo ./calistir.sh                    CSI0'daki IMX219 (Raspberry Pi Camera V2), ISP ile
    sudo ./calistir.sh --kaydet           kutulu görüntüyü kayitlar/ klasörüne MP4 olarak kaydet
    sudo ./calistir.sh --ham-kaydet 2     2 sn'de bir kutusuz kareyi kayitlar/ham-<tarih>/ altına kaydet (test seti için)
    sudo ./calistir.sh --kaynak 3         USB kamera (/dev/video3 gibi; v4l2-ctl --list-devices)

Bilgisayarın tarayıcısında: http://192.168.7.2:8000
"""
import argparse
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from pathlib import Path

import cv2

from dedektor import Dedektor, ciz
from paylasim import Paylasim, Takipci, WifiAP, ciz_paylasim
from sensor import SensorAyar

KOK = Path(__file__).resolve().parent.parent
# IMX219 (Raspberry Pi Camera V2) -> donanım ISP'si (tiovxisp) -> ölçekleme -> BGR -> OpenCV.
# Ham Bayer görüntüyü renkli görüntüye ISP çevirir; otomatik pozlama ve beyaz dengesi de ISP'de.
CSI_ISP = ("v4l2src device=/dev/video-imx219-cam{cam} io-mode=dmabuf ! queue leaky=2 ! "
           "video/x-bayer,width=1920,height=1080,framerate=30/1,format=rggb ! "
           "tiovxisp {cihaz}sensor-name=SENSOR_SONY_IMX219_RPI "
           "dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss.bin "
           "sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a.bin format-msb=7 ! "
           "video/x-raw,format=NV12,width=1920,height=1080 ! ")
# Ölçekleme: önce donanım ölçekleyici (tiovxmultiscaler), açılmazsa işlemcide (videoscale).
OLCEK_DONANIM = "tiovxmultiscaler ! video/x-raw,format=NV12,width={w},height={h} ! "
OLCEK_CPU = "videoscale ! video/x-raw,width={w},height={h} ! "
CIKIS = "videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1 sync=false"
SAYFA = """<!doctype html><html lang=tr><head><meta charset=utf-8><title>Canlı tespit</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px system-ui,sans-serif;display:flex;flex-direction:column;
align-items:center;justify-content:center;height:100vh}img{max-width:100%;max-height:calc(100vh - 64px)}
p{margin:6px}#ayar{display:flex;gap:24px;margin:4px;align-items:center}#ayar input{width:260px;vertical-align:middle}code{color:#fc6}b.i{color:#ff5050}b.a{color:#3aa0ff}</style></head><body>
<img src="/akis" alt="Kamera akışı bekleniyor (ilk kare 30-60 sn sürebilir)">
<p><b style=color:#3c3>Yeşil</b> internet paylaşılan insan &nbsp; <b class=a>Mavi</b> araç &nbsp; · T3 Gemstone O1, kartta TIDL</p>
<div id=ayar></div>
<script>
const ADLAR = {exposure: "Pozlama süresi", analogue_gain: "Kazanç (ISO)", digital_gain: "Dijital kazanç"};
let bekleyen = null;
function gonder(ad, v) {
  clearTimeout(bekleyen);
  bekleyen = setTimeout(() => fetch("/ayar?" + ad + "=" + v), 80);
}
fetch("/ayar").then(r => r.json()).then(d => {
  const kutu = document.getElementById("ayar");
  if (!d.manuel) {
    kutu.innerHTML = "Otomatik pozlama. Güneşte görüntü patlıyorsa elle ayar için <code>--pozlama 200</code> ile başlatın.";
    return;
  }
  for (const ad of ["exposure", "analogue_gain"]) {
    const a = d.ayarlar[ad];
    if (!a) continue;
    const s = document.createElement("label");
    s.innerHTML = ADLAR[ad] + ` <input type=range min=${a.min} max=${a.max} value=${a.deger}> <b>${a.deger}</b>`;
    const giris = s.querySelector("input"), yazi = s.querySelector("b");
    giris.oninput = () => { yazi.textContent = giris.value; gonder(ad, giris.value); };
    kutu.appendChild(s);
  }
});
</script>
</body></html>""".encode()


def kaynak_ac(kaynak, genislik, yukseklik, manuel=False):
    """manuel=True: elle pozlama. ISP'ye sensör aygıtı verilmez ki otomatik pozlama sensörü değiştirmesin.
    Döner: (cap, isp_sensoru_yonetiyor_mu)."""
    sensor_yonetimi = True
    if kaynak in ("csi0", "csi1"):
        cam = kaynak[-1]
        cihaz = f"sink_0::device=/dev/v4l-imx219-subdev{cam} "
        denemeler = [("", "elle pozlama"), (cihaz, "elle pozlama, 2A açık")] if manuel else [(cihaz, "otomatik pozlama")]
        for c, mod in denemeler:
            for ad, olcek in (("donanım ölçekleyici", OLCEK_DONANIM), ("işlemci ölçekleyici", OLCEK_CPU)):
                hat = CSI_ISP.format(cam=cam, cihaz=c) + olcek.format(w=genislik, h=yukseklik) + CIKIS
                cap = cv2.VideoCapture(hat, cv2.CAP_GSTREAMER)
                if cap.isOpened():
                    sensor_yonetimi = bool(c)
                    print(f"Kamera: IMX219 {kaynak}, ISP + {ad}, {genislik}x{yukseklik}, {mod}", flush=True)
                    break
                cap.release()
            if cap.isOpened():
                break
    else:
        cap = cv2.VideoCapture(int(kaynak) if kaynak.isdigit() else kaynak)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
    if not cap.isOpened():
        raise SystemExit(f"Kamera açılamadı: {kaynak}  (kameraları listele: v4l2-ctl --list-devices)")
    return cap, sensor_yonetimi


class SonKare:
    """Kamerayı ayrı iş parçacığında okur, yalnızca en yeni kareyi tutar; gecikme birikmez."""

    def __init__(self, cap):
        self.cap, self.kare, self.no, self.bitti = cap, None, 0, False
        self.kosul = threading.Condition()
        threading.Thread(target=self._oku, daemon=True).start()

    def _oku(self):
        while True:
            ok, kare = self.cap.read()
            with self.kosul:
                if ok:
                    self.kare, self.no = kare, self.no + 1
                else:
                    self.bitti = True
                self.kosul.notify_all()
            if not ok:
                return

    def al(self, son_no, bekleme=10):
        with self.kosul:
            self.kosul.wait_for(lambda: self.no != son_no or self.bitti, timeout=bekleme)
            return (None, son_no) if self.no == son_no else (self.kare, self.no)


class Yayin:
    """Son JPEG'i tarayıcıya MJPEG akışı olarak gönderir."""

    def __init__(self, port, ayar=None):
        self.jpg, self.no, self.ayar = None, 0, ayar
        self.kosul = threading.Condition()
        yayin = self

        class Istek(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/akis":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                    self.end_headers()
                    no = 0
                    try:
                        while True:
                            with yayin.kosul:
                                yayin.kosul.wait_for(lambda: yayin.no != no, timeout=5)
                                jpg, no = yayin.jpg, yayin.no
                            if jpg:
                                self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        return
                elif self.path.startswith("/ayar"):
                    # /ayar: durum (JSON). /ayar?exposure=200&analogue_gain=0: elle pozlamada sensöre yaz.
                    sorgu = parse_qs(urlparse(self.path).query)
                    ayar = yayin.ayar
                    if ayar and ayar.manuel and sorgu:
                        ayar.uygula(**{k: int(v[0]) for k, v in sorgu.items() if v and v[0].lstrip("-").isdigit()})
                    govde = json.dumps(ayar.durum() if ayar else {"manuel": False, "ayarlar": {}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(govde)))
                    self.end_headers()
                    self.wfile.write(govde)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(SAYFA)

            def log_message(self, *_):
                pass

        sunucu = ThreadingHTTPServer(("0.0.0.0", port), Istek)
        sunucu.daemon_threads = True
        threading.Thread(target=sunucu.serve_forever, daemon=True).start()

    def gonder(self, jpg):
        with self.kosul:
            self.jpg, self.no = jpg, self.no + 1
            self.kosul.notify_all()


# Kutulu görüntüyü donanım H.264 kodlayıcıyla MP4'e yazar. fragment-duration sayesinde program
# beklenmedik şekilde kapansa bile o ana kadarki kayıt oynatılabilir.
KAYIT_HW = ("appsrc ! videoconvert ! video/x-raw,format=NV12 ! v4l2h264enc ! h264parse ! "
            "mp4mux fragment-duration=1000 ! filesink location={dosya}")


def kayit_ac(dosya, genislik, yukseklik, fps=30):
    dosya = str(dosya)
    yaz_ = cv2.VideoWriter(KAYIT_HW.format(dosya=dosya), cv2.CAP_GSTREAMER, 0, fps, (genislik, yukseklik), True)
    if yaz_.isOpened():
        print(f"Kayıt: {dosya} (donanım H.264, {fps} FPS)", flush=True)
        return yaz_
    yedek = str(Path(dosya).with_suffix(".avi"))
    yaz_ = cv2.VideoWriter(yedek, cv2.VideoWriter_fourcc(*"MJPG"), fps, (genislik, yukseklik))
    if yaz_.isOpened():
        print(f"Kayıt: {yedek} (MJPG, işlemcide)", flush=True)
        return yaz_
    print("Kayıt açılamadı, sadece canlı yayın yapılıyor.", flush=True)
    return None


def yaz(kare, satirlar):
    y = 30
    for s in satirlar:
        cv2.putText(kare, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(kare, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        y += 30


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kaynak", default="csi0", help="csi0 (varsayılan, IMX219), USB kamera numarası ya da /dev/videoN")
    p.add_argument("--model", default=KOK / "model" / "yolox-nano-lite-person-vehicle")
    p.add_argument("--hizlandirici", choices=["tidl", "cpu"], default="tidl")
    p.add_argument("--esik", type=float, default=0.15, help="en düşük güven skoru")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--genislik", type=int, default=1280)
    p.add_argument("--yukseklik", type=int, default=720)
    p.add_argument("--paylasim-suresi", type=int, default=300,
                   help="insan görülünce erişim noktasının kesintisiz açık kalacağı süre, saniye (varsayılan 300 = 5 dk)")
    p.add_argument("--ssid", default="ACIL_SOS", help="Wi-Fi erişim noktasının adı")
    p.add_argument("--sifre", default=None,
                   help="erişim noktasının şifresi (en az 8 karakter); verilmezse rastgele üretilir ve ekranda gösterilir")
    p.add_argument("--pozlama", type=int, default=None,
                   help="elle pozlama süresi (IMX219 satır). Verilmezse otomatik. Güneşte ~50-300")
    p.add_argument("--kazanc", type=int, default=None,
                   help="elle analog kazanç (ISO). --pozlama ile; verilmezse en düşük")
    p.add_argument("--kaydet", nargs="?", const="otomatik", default=None,
                   help="kutulu görüntüyü MP4 olarak kaydet (dosya adı verilmezse kayitlar/ klasörüne)")
    p.add_argument("--ham-kaydet", nargs="?", type=float, const=1.0, default=None, metavar="SN",
                   help="kutusuz (ham) kareleri SN saniyede bir JPEG olarak kayitlar/ham-<tarih>/ altına kaydet "
                        "(test seti hazırlamak için; varsayılan 1 sn)")
    a = p.parse_args()

    dedektor = Dedektor(a.model, a.hizlandirici, esik=a.esik)
    takipci = Takipci()
    wifi = WifiAP(ssid=a.ssid, sifre=a.sifre)
    paylasim = Paylasim(wifi, sure_sn=a.paylasim_suresi)
    print(f"Paylaşım: insan görülünce {a.paylasim_suresi} sn kesintisiz, {wifi.etiket()}", flush=True)
    saglayici = dedektor.saglayici.replace("ExecutionProvider", "")
    print(f"Model: {a.model}  giriş: {dedektor.w}x{dedektor.h}  çalıştıran: {dedektor.saglayici}", flush=True)
    manuel = a.pozlama is not None and a.kaynak in ("csi0", "csi1")
    ayar = None
    if a.kaynak in ("csi0", "csi1"):
        ayar = SensorAyar(f"/dev/v4l-imx219-subdev{a.kaynak[-1]}", manuel, a.pozlama, a.kazanc)
        if manuel:
            ayar.yaz()
    yayin = Yayin(a.port, ayar)
    cap, isp_yonetiyor = kaynak_ac(a.kaynak, a.genislik, a.yukseklik, manuel=manuel)
    okuyucu = SonKare(cap)
    if manuel:
        print(f"Elle pozlama: {ayar.durum()['ayarlar']}  (tarayıcıdaki kaydırma çubuklarıyla değiştirin)", flush=True)
        if isp_yonetiyor:
            print("Uyarı: ISP sensörü yönetiyor; elle değerler sık sık yeniden yazılacak (titreme olabilir).", flush=True)
    print(f"Canlı görüntü: http://localhost:{a.port} (Mac'te mac-izle.sh ile) ya da "
          f"http://192.168.7.2:{a.port}   (durdurmak için Ctrl+C)", flush=True)

    # TI kütüphaneleri Ctrl+C'yi kendi üstlerine alıyor; Python'un KeyboardInterrupt'ı gelmiyor.
    # Tüm başlatmalar bittikten sonra kendi işleyicimizi kuruyoruz: döngü bayrağı görüp düzgün kapanır.
    dur = threading.Event()

    def _dur(*_):
        if not dur.is_set():
            print("\nDurduruluyor...", flush=True)
        dur.set()

    signal.signal(signal.SIGINT, _dur)
    signal.signal(signal.SIGTERM, _dur)
    if manuel:
        ayar.surekli_yaz(dur, aralik_sn=0.2 if isp_yonetiyor else 1.0)

    no, ort_ms, ort_fps, son_log = 0, 0.0, 0.0, 0.0
    kayit = None
    ham_dizin, ham_no, ham_son = None, 0, 0.0
    if a.ham_kaydet:
        ham_dizin = KOK / "kayitlar" / time.strftime("ham-%Y%m%d-%H%M%S")
        ham_dizin.mkdir(parents=True, exist_ok=True)
        print(f"Ham kareler: {ham_dizin} ({a.ham_kaydet:g} sn'de bir, kutusuz)", flush=True)
    onceki = time.perf_counter()
    try:
        while not dur.is_set():
            if no == 0:
                print("İlk kare bekleniyor (kameranın açılması 30-60 sn sürebilir)...", flush=True)
            kare, no = okuyucu.al(no, bekleme=90 if no == 0 else 10)
            if kare is None:
                print("Kamera görüntü vermiyor.", flush=True)
                break
            if ham_dizin and time.time() - ham_son >= a.ham_kaydet:
                # Üstüne hiçbir şey çizilmeden önceki kare: test setine etiketlenmek üzere.
                ham_son, ham_no = time.time(), ham_no + 1
                cv2.imwrite(str(ham_dizin / f"kare_{ham_no:04d}.jpg"), kare, [cv2.IMWRITE_JPEG_QUALITY, 95])
            t = time.perf_counter()
            tespit = dedektor(kare)
            ms = (time.perf_counter() - t) * 1000
            simdi = time.perf_counter()
            anlik = 1 / max(simdi - onceki, 1e-6)
            onceki = simdi
            ort_ms = 0.9 * ort_ms + 0.1 * ms if ort_ms else ms
            ort_fps = 0.9 * ort_fps + 0.1 * anlik if ort_fps else anlik

            insan = [d for d in tespit if d[5] == "person"]
            arac = [(*d[:5], "arac" if d[5] == "vehicle" else d[5]) for d in tespit if d[5] != "person"]
            kisiler = takipci.guncelle([d[:5] for d in insan], simdi)
            paylasim.guncelle(bool(kisiler), simdi)
            kare = kare.copy()
            ciz(kare, arac, renk=(255, 160, 0))
            ciz_paylasim(kare, kisiler)
            satirlar = [f"{saglayici}  model: {ort_ms:.1f} ms ({1000 / max(ort_ms, 1e-6):.0f} FPS)",
                        f"toplam: {ort_fps:.1f} FPS",
                        f"insan: {len(kisiler)}  arac: {len(arac)}",
                        wifi.etiket()]
            yaz(kare, satirlar)
            # Kaydı, gerçek FPS ölçüldükten sonra (ilk ~3 sn) aç: video doğru hızda oynasın.
            if a.kaydet and kayit is None and no >= 30:
                dosya = a.kaydet
                if dosya == "otomatik":
                    (KOK / "kayitlar").mkdir(exist_ok=True)
                    dosya = KOK / "kayitlar" / time.strftime("tespit-%Y%m%d-%H%M%S.mp4")
                kayit = kayit_ac(dosya, kare.shape[1], kare.shape[0], fps=max(1, round(ort_fps))) or False
            if kayit:
                kayit.write(kare)
            ok, jpg = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                yayin.gonder(jpg.tobytes())
            if time.time() - son_log > 2:
                son_log = time.time()
                print("  ".join(satirlar), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        wifi.kapat()
        if ham_dizin:
            print(f"Ham kare: {ham_no} dosya, {ham_dizin}", flush=True)
        if kayit:
            kayit.release()
            print("Kayıt kapatıldı.", flush=True)


if __name__ == "__main__":
    main()
