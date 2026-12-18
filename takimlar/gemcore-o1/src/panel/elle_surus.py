#!/usr/bin/env python3
"""O1 elle surus (MEB surus.py'nin ELLE modu, mecanum, PCA9685 + 4 GeekServo).

Kartta:   python3 ~/meb/elle_surus.py            (port 8083, yalniz 127.0.0.1)
Laptop:   ssh -N -L 8093:127.0.0.1:8083 -o HostKeyAlias=192.168.7.2 gemstone@<kart-ip>
          -> http://localhost:8093
Donanimsiz deneme: python3 elle_surus.py --sahte
Kamera ile:  sudo python3 elle_surus.py --kamera   (TIOVX /dev/mem ister -> root). KAMERA_CEVIR=180 ters takiliysa.

W/A/S/D basili tut, birak = dur. Bosluk/ESC = dur. Teker testi: her motoru tek tek 1 sn "ileri" dondurur.
Emniyet: tarayicidan 0,5 sn sinyal gelmezse, program kapanirsa, hata olursa -> hepsine DUR (965).
Motor Lab ile AYNI ANDA calistirma (ikisi de PCA9685'e yazar).
"""
import json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8083
BUS, ADRES, PRESCALE = 1, 0x40, 121
MODE1, MODE2, PRE, LED0 = 0x00, 0x01, 0xFE, 0x06

# takimin olcumu (2026-12-01): CW 830 hizli .. 950 yavas, DUR 965, CCW 980 yavas .. 1100 hizli.
DUR, CCW_YAVAS, CCW_HIZLI, CW_YAVAS, CW_HIZLI = 965, 980, 1100, 950, 830

# Kanal eslemesi (README, 2026-12-02): 0 sol on, 1 sag on, 2 sol arka, 3 sag arka.
# YON: +1 -> "ileri" CCW tarafina, -1 -> CW tarafina. ILK TAHMIN: sag taraf ayna takili.
# Teker testinde ters donen motorun isaretini cevir.
MOTORLAR = {"sol_on": 0, "sag_on": 1, "sol_arka": 2, "sag_arka": 3}
YON = {"sol_on": +1, "sag_on": -1, "sol_arka": +1, "sag_arka": -1}

KAMERA_W, KAMERA_H, JPEG_KALITE = 640, 480, 70
KAMERA_CEVIR = int(os.environ.get("KAMERA_CEVIR", "0"))
KAMERA_BORU = f"""
v4l2src device=/dev/video-imx219-cam0 io-mode=5 ! queue leaky=2 !
video/x-bayer,width=1640,height=1232,format=rggb10 !
tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI
  dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss_10b_1640x1232.bin format-msb=9
  sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a_10b_1640x1232.bin
  sink_0::device=/dev/v4l-imx219-subdev0 !
video/x-raw,format=NV12,width=1640,height=1232 !
tiovxmultiscaler ! video/x-raw,format=NV12,width={KAMERA_W},height={KAMERA_H} !
tiovxdlcolorconvert ! video/x-raw,format=RGB ! appsink name=k max-buffers=1 drop=true sync=false
"""

# 2026-12-09: Camera Module 3 Wide (IMX708, muozka/gemstone-o1-imx708 portu) takiliysa Pi surus.py ile ayni goruntu:
# tam gorus 2304x1296 (102x67 derece, takim: "genis aci olsun") -> ISP -> 640x360 (kirpma yok), 180 derece surus_o1'de.
# Kip (2304x1296, vblank 40 = 56 fps) baslat.sh'ta imx708_kip.sh ile kurulur. Zorlamak icin KAMERA=imx219|imx708.
KAMERA = os.environ.get("KAMERA") or ("imx708" if os.path.exists("/dev/video-imx708-cam0") else "imx219")
# 2026-12-09 takim: "mavi turuncu, turuncu mavi gorunuyor". Sensor renk cubugu deseni bu hattan: kirmizi<->mavi ve
# sari<->camgobegi takasli (yesil/eflatun yerinde); ayni ISP NV12'si jpegenc yolunda dogru. IMX708 yolunda
# appsink "RGB" tamponu fiilen BGR sirasinda -> RGB2BGR yapilmaz. IMX219 yolu degismedi (kayitlarda renk dogru).
KAMERA_BGR_SIRA = False
if KAMERA == "imx708":
    KAMERA_BGR_SIRA = True
    KAMERA_W, KAMERA_H = 640, 360
    KAMERA_BORU = f"""
v4l2src device=/dev/video-imx708-cam0 io-mode=dmabuf-import ! queue leaky=2 max-size-buffers=1 max-size-bytes=0 max-size-time=0 !
video/x-bayer,width=2304,height=1296,format=rggb10 !
tiovxisp sensor-name=imx708
  dcc-isp-file=/opt/imaging/imx708/linear/dcc_viss.bin format-msb=9
  sink_0::dcc-2a-file=/opt/imaging/imx708/linear/dcc_2a.bin
  sink_0::device=/dev/v4l-imx708-subdev0 !
video/x-raw,format=NV12,width=2304,height=1296 !
tiovxmultiscaler ! video/x-raw,format=NV12,width={KAMERA_W},height={KAMERA_H} !
tiovxdlcolorconvert ! video/x-raw,format=RGB ! appsink name=k max-buffers=1 drop=true sync=false
"""

ELLE_HIZ, ELLE_DONUS = 0.40, 0.35   # surus.py ile ayni (Build HAT pwm orani)
ISARET_ZAMAN_ASIMI = 0.5


def adim(x):
    """-1..1 -> PCA9685 adimi. 0 = DUR; olu bant (950-980) atlanir."""
    x = max(-1.0, min(1.0, x))
    if abs(x) < 1e-3:
        return DUR
    if x > 0:
        return round(CCW_YAVAS + (CCW_HIZLI - CCW_YAVAS) * x)
    return round(CW_YAVAS + (CW_YAVAS - CW_HIZLI) * x)


class SahteBus:
    def read_byte_data(self, a, r): return PRESCALE
    def write_byte_data(self, a, r, v): pass
    def write_i2c_block_data(self, a, r, v): pass


class Robot:
    def __init__(self, bus):
        self.bus, self.kilit, self.son = bus, threading.Lock(), {}
        if bus.read_byte_data(ADRES, PRE) != PRESCALE:
            bus.write_byte_data(ADRES, MODE1, 0x10)
            bus.write_byte_data(ADRES, PRE, PRESCALE)
        bus.write_byte_data(ADRES, MODE2, 0x04)
        bus.write_byte_data(ADRES, MODE1, 0x20)
        time.sleep(0.005)
        bus.write_byte_data(ADRES, MODE1, 0xA0)
        self.dur()

    def _yaz(self, kanal, a):
        if self.son.get(kanal) != a:
            self.bus.write_i2c_block_data(ADRES, LED0 + 4 * kanal, [0, 0, a & 0xFF, a >> 8])
            self.son[kanal] = a

    def sur(self, hiz):
        """hiz: {motor_adi: -1..1}, + = o tekerin ileri yonu."""
        with self.kilit:
            for ad, k in MOTORLAR.items():
                self._yaz(k, adim(YON[ad] * hiz.get(ad, 0.0)))

    def dur(self):
        with self.kilit:
            for k in MOTORLAR.values():
                self.son.pop(k, None)
                self._yaz(k, DUR)

    def adimlar(self):
        return {ad: self.son.get(k) for ad, k in MOTORLAR.items()}


def tus_hizi(tus, hiz):
    e, r = hiz, hiz * ELLE_DONUS / ELLE_HIZ
    hepsi = lambda sl, sg: {"sol_on": sl, "sol_arka": sl, "sag_on": sg, "sag_arka": sg}
    return {"w": hepsi(e, e), "s": hepsi(-e, -e), "a": hepsi(-r, r), "d": hepsi(r, -r)}.get(tus, {})


kamera = {"jpeg": None, "no": 0, "fps": 0.0, "hata": ""}
kamera_kosul = threading.Condition()


def kamera_dongusu():
    """io-mode=5 + leaky queue: TI edgeai-gst-apps ile ayni (mmap hareketli sahnede renkli cizgi verdi, 2026-12-02).
    Tam gorus alani: sensor 1640x1232 10 bit (2x2 binning) -> ISP -> 640x480 RGB -> JPEG.
    Sensor/CSI modunu baslat.sh ayarlar (gem-camera-setup + media-ctl); 1920x1080 modu ortadan kirpar."""
    try:
        import cv2
        import numpy as np
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        boru = Gst.parse_launch(KAMERA_BORU)
        sink = boru.get_by_name("k")
        boru.set_state(Gst.State.PLAYING)
    except Exception as exc:
        kamera["hata"] = f"kamera açılamadı: {exc}"
        print(kamera["hata"], flush=True)
        return
    zamanlar = []
    while True:
        ornek = sink.emit("try-pull-sample", 500 * Gst.MSECOND)
        if ornek is None:
            kamera["hata"] = "kameradan kare gelmiyor"
            continue
        buf = ornek.get_buffer()
        ok, m = buf.map(Gst.MapFlags.READ)
        if not ok:
            continue
        try:
            stride = len(m.data) // KAMERA_H
            rgb = np.frombuffer(m.data, np.uint8).reshape(KAMERA_H, stride)[:, :KAMERA_W * 3].reshape(KAMERA_H, KAMERA_W, 3)
            bgr = rgb.copy() if KAMERA_BGR_SIRA else cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        finally:
            buf.unmap(m)
        if KAMERA_CEVIR == 180:
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_KALITE])
        if not ok:
            continue
        t = time.monotonic()
        zamanlar = [z for z in zamanlar if t - z < 2.0] + [t]
        with kamera_kosul:
            kamera.update(jpeg=jpg.tobytes(), no=kamera["no"] + 1, fps=round(len(zamanlar) / 2.0, 1), hata="")
            kamera_kosul.notify_all()


komut = {"tus": "", "test": "", "test_bitis": 0.0, "son_isaret": 0.0, "hiz": ELLE_HIZ}
durum = {"tus": "", "uyari": "", "adimlar": {}, "test": "", "hiz": ELLE_HIZ}
kilit = threading.Lock()


def dongu(robot):
    while True:
        time.sleep(0.05)
        t = time.monotonic()
        with kilit:
            tus, test, bitis, isaret, hiz = komut["tus"], komut["test"], komut["test_bitis"], komut["son_isaret"], komut["hiz"]
            if test and t > bitis:
                komut["test"] = test = ""
            if (tus or test) and t - isaret > ISARET_ZAMAN_ASIMI:
                komut.update(tus="", test="")
                tus = test = ""
                durum["uyari"] = "tarayıcı sinyali kesildi → DUR"
        try:
            if test:
                durum["uyari"] = ""
                robot.sur({test: hiz})
            elif tus:
                durum["uyari"] = ""
                robot.sur(tus_hizi(tus, hiz))
            else:
                robot.dur()
        except Exception as exc:
            durum["uyari"] = f"motor hatası: {exc}"
            try:
                robot.dur()
            except Exception:
                pass
        durum.update(tus=tus, test=test, hiz=hiz, adimlar=robot.adimlar(), kamera_fps=kamera["fps"], kamera_hata=kamera["hata"])


SAYFA = """<!doctype html><html lang=tr><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>O1 elle sürüş</title><style>
body{margin:0;background:#111;color:#eee;font:16px system-ui,sans-serif;display:flex;flex-direction:column;align-items:center;gap:18px;padding:24px}
h1{font-size:20px;margin:0}.k{display:grid;grid-template-columns:repeat(3,72px);gap:8px}
.t{height:72px;border:2px solid #444;border-radius:10px;display:flex;align-items:center;justify-content:center;font-size:26px;user-select:none;touch-action:none;background:#1c1c1c}
.t.on{background:#ff7a1a;color:#111;border-color:#ff7a1a}#dur{grid-column:1/4;height:48px;font-size:18px;background:#3a1010;border-color:#a33}
.m{display:grid;grid-template-columns:repeat(2,150px);gap:8px}.m button{height:44px;background:#1c1c1c;color:#eee;border:1px solid #555;border-radius:8px;font-size:15px}
.m button.on{background:#ff7a1a;color:#111}#u{color:#ff7a1a;min-height:1.2em}.h{display:flex;align-items:center;gap:12px}.h input{width:260px;accent-color:#ff7a1a}.h b{min-width:3.5em;font-size:20px;color:#ff7a1a}code{color:#9ad}small{color:#888}</style>
<h1>O1 elle sürüş</h1>
<img id=kam src="/kamera.mjpg" alt="kamera yok" width=640 height=480 style="max-width:96vw;height:auto;background:#000;border:1px solid #333;border-radius:6px">
<div>kamera: <code id=kf>-</code></div>
<div class=k><div></div><div class=t data-k=w>W</div><div></div><div class=t data-k=a>A</div><div class=t data-k=s>S</div><div class=t data-k=d>D</div>
<div class="t" id=dur>DUR (boşluk)</div></div>
<div class=h><label for=hz>hız</label><input id=hz type=range min=5 max=100 step=5 value=40><b id=hv>%40</b></div>
<small>[ / ] veya - / + ile %5 değişir. Dönüş hızı bunun 0,875 katı.</small>
<div id=u></div><div>adımlar: <code id=ad>-</code></div>
<small>Teker testi: seçilen motor 1 sn "ileri" döner. Ters dönerse söyle, yönü çevrilir.</small>
<div class=m><button data-m=sol_on>sol ön (k0)</button><button data-m=sag_on>sağ ön (k1)</button>
<button data-m=sol_arka>sol arka (k2)</button><button data-m=sag_arka>sağ arka (k3)</button></div>
<script>
let tus="",test="";const $=s=>document.querySelector(s);const hz=()=>$("#hz").value/100;
const hzGoster=()=>{$("#hv").textContent="%"+$("#hz").value;yolla()};
const yolla=()=>fetch("/komut",{method:"POST",headers:{"Content-Type":"application/json","X-Surus":"1"},body:JSON.stringify({tus,test,hiz:hz()})}).catch(()=>{});
const ciz=()=>document.querySelectorAll(".t[data-k]").forEach(e=>e.classList.toggle("on",e.dataset.k===tus));
const bas=k=>{test="";tus=k;ciz();yolla()},birak=k=>{if(tus===k){tus="";ciz();yolla()}};
const dur=()=>{tus="";test="";ciz();yolla()};
addEventListener("keydown",e=>{const k=e.key.toLowerCase();if("wasd".includes(k)&&k.length===1){if(!e.repeat)bas(k)}else if(k===" "||k==="escape"){e.preventDefault();dur()}else if(k==="]"||k==="+"){$("#hz").stepUp();hzGoster()}else if(k==="["||k==="-"){$("#hz").stepDown();hzGoster()}});
$("#hz").oninput=hzGoster;
addEventListener("keyup",e=>birak(e.key.toLowerCase()));addEventListener("blur",dur);
document.addEventListener("visibilitychange",()=>{if(document.hidden)dur()});
document.querySelectorAll(".t[data-k]").forEach(e=>{e.onpointerdown=()=>bas(e.dataset.k);e.onpointerup=e.onpointerleave=()=>birak(e.dataset.k)});
$("#dur").onpointerdown=dur;
document.querySelectorAll(".m button").forEach(b=>b.onclick=()=>{tus="";test=b.dataset.m;ciz();yolla()});
setInterval(()=>{if(tus||test)yolla()},150);
setInterval(async()=>{try{const d=await(await fetch("/durum")).json();$("#u").textContent=d.uyari;$("#ad").textContent=JSON.stringify(d.adimlar);$("#kf").textContent=d.kamera_hata||(d.kamera_fps+" kare/sn");
if(!d.test)test="";document.querySelectorAll(".m button").forEach(b=>b.classList.toggle("on",b.dataset.m===d.test))}catch(e){$("#u").textContent="karta ulaşılamıyor"}},250);
</script></html>"""


class Isleyici(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def yanit(self, kod, govde, tur="application/json"):
        veri = govde.encode() if isinstance(govde, str) else json.dumps(govde, ensure_ascii=False).encode()
        self.send_response(kod)
        self.send_header("Content-Type", tur)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(veri)

    def do_GET(self):
        if self.path == "/":
            self.yanit(200, SAYFA, "text/html; charset=utf-8")
        elif self.path == "/durum":
            self.yanit(200, durum)
        elif self.path == "/kamera.mjpg":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            son = -1
            try:
                while True:
                    with kamera_kosul:
                        kamera_kosul.wait_for(lambda: kamera["no"] != son, timeout=2.0)
                        jpg, son = kamera["jpeg"], kamera["no"]
                    if jpg is None:
                        continue
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self.yanit(404, {})

    def do_POST(self):
        if self.path != "/komut" or self.headers.get("X-Surus") != "1":
            return self.yanit(403, {})
        try:
            v = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except Exception:
            v = {}
        tus = v.get("tus") if v.get("tus") in ("w", "a", "s", "d") else ""
        test = v.get("test") if v.get("test") in MOTORLAR else ""
        try:
            hiz = max(0.05, min(1.0, float(v.get("hiz", ELLE_HIZ))))
        except (TypeError, ValueError):
            hiz = ELLE_HIZ
        with kilit:
            if test and test != komut["test"]:
                komut["test_bitis"] = time.monotonic() + 1.0
            komut.update(tus="" if test else tus, test=test, hiz=hiz, son_isaret=time.monotonic())
        self.yanit(200, {"ok": True})


def main():
    sahte = "--sahte" in sys.argv
    if sahte:
        bus = SahteBus()
    else:
        from smbus2 import SMBus
        bus = SMBus(BUS)
    robot = Robot(bus)

    def kapat(*_):
        try:
            robot.dur()
            print(f"kapanis: {DUR} gonderildi", flush=True)
        finally:
            sys.exit(0)

    signal.signal(signal.SIGTERM, kapat)
    signal.signal(signal.SIGINT, kapat)
    threading.Thread(target=dongu, args=(robot,), daemon=True).start()
    if "--kamera" in sys.argv:
        threading.Thread(target=kamera_dongusu, daemon=True).start()
    else:
        kamera["hata"] = "kapalı (--kamera ile başlat)"
    print(f"elle surus: http://127.0.0.1:{PORT}  sahte={sahte}", flush=True)
    try:
        ThreadingHTTPServer(("127.0.0.1", PORT), Isleyici).serve_forever()
    finally:
        robot.dur()


if __name__ == "__main__":
    main()
