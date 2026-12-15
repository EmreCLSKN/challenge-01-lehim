"""AzizVision cevrimdisi hafif MJPEG web paneli (sifir ek bagimlilik).

Python standart kutuphanesi (http.server + threading) ve mevcut OpenCV ile
canli kamera/video/test-seti HUD akisini yerel agdaki tarayiciya sunar.
Harici CDN, font veya internet baglantisi kullanmaz.
"""

from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

IZINLI_UZANTILAR = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
MAKS_YUKLEME_BAYT = 100 * 1024 * 1024  # 100 MB

PANEL_HTML = """<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AzizVision — Canlı O1 Web Paneli</title>
<style>
  :root {
    --bg: #0c0f14;
    --card: #151a22;
    --border: #252d3a;
    --text: #e6ecf5;
    --muted: #8b97ab;
    --green: #3ceb50;
    --amber: #f5b428;
    --red: #f24242;
    --blue: #38bdf8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    padding: 16px;
  }
  .top {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 14px;
  }
  .brand { font-size: 20px; font-weight: 700; letter-spacing: 0.3px; }
  .brand span { color: var(--green); }
  .badge {
    padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 13px;
    border: 1px solid var(--border); background: var(--card);
  }
  .badge.GUVENLI { color: var(--green); border-color: rgba(60,235,80,.45); }
  .badge.DIKKAT { color: var(--amber); border-color: rgba(245,180,40,.55); }
  .badge.TEHLIKE { color: #fff; background: var(--red); border-color: var(--red); }
  .grid {
    display: grid; grid-template-columns: minmax(0, 2.2fr) minmax(260px, 1fr);
    gap: 14px; align-items: start;
  }
  @media (max-width: 880px) { .grid { grid-template-columns: 1fr; } }
  .panel {
    background: var(--card); border: 1px solid var(--border);
    border-radius: 12px; overflow: hidden;
  }
  .stream-wrap { background: #05070a; display: flex; justify-content: center; align-items: center; min-height: 260px; }
  .stream-wrap img { width: 100%; height: auto; display: block; }
  .legend {
    display: flex; flex-wrap: wrap; gap: 14px; padding: 10px 14px;
    font-size: 12px; color: var(--muted); border-top: 1px solid var(--border);
  }
  .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: -1px; }
  .cards { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; padding: 12px; }
  .metric {
    background: #10141b; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
  }
  .metric .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .5px; }
  .metric .v { font-size: 20px; font-weight: 700; margin-top: 4px; }
  .metric.full { grid-column: 1 / -1; }
  .metric .v.small { font-size: 13px; font-weight: 600; word-break: break-all; }
  .alerts, .upload-box { padding: 0 12px 12px; }
  .alerts h3, .upload-box h3 { font-size: 12px; color: var(--muted); text-transform: uppercase; margin-bottom: 8px; }
  .alert-item {
    font-size: 13px; padding: 8px 10px; border-radius: 6px; margin-bottom: 6px;
    background: #10141b; border-left: 3px solid var(--amber);
  }
  .alert-item.TEHLIKE { border-left-color: var(--red); }
  .empty { font-size: 13px; color: var(--muted); }
  .upload-card {
    background: #10141b; border: 1px dashed var(--border); border-radius: 8px; padding: 10px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .upload-card input[type=file] { color: var(--muted); font-size: 12px; width: 100%; }
  .btn {
    background: var(--green); color: #08120a; border: none; border-radius: 6px;
    padding: 8px 12px; font-weight: 700; font-size: 13px; cursor: pointer;
  }
  .btn:disabled { opacity: 0.5; cursor: not-allowed; }
  .up-msg { font-size: 12px; color: var(--muted); min-height: 16px; }
</style>
</head>
<body>
  <div class="top">
    <div class="brand">Aziz<span>Vision</span> · T3-GEM-O1 Canlı Panel</div>
    <div id="badge" class="badge GUVENLI">BAĞLANIYOR...</div>
  </div>
  <div class="grid">
    <div class="panel">
      <div class="stream-wrap">
        <img id="stream" src="/stream.mjpg" alt="AzizVision Canlı Akış">
      </div>
      <div class="legend">
        <span><i class="dot" style="background:#78dcff"></i>Mevcut 17-eklem iskelet</span>
        <span><i class="dot" style="background:#3ceb50"></i>+1.0s yeşil hayalet iskelet (SiMLPe2D)</span>
        <span><i class="dot" style="background:#ffa028"></i>Araç &amp; Singer Kalman rotası</span>
      </div>
    </div>
    <div class="panel">
      <div class="cards">
        <div class="metric"><div class="k">FPS</div><div id="fps" class="v">--</div></div>
        <div class="metric"><div class="k">Gecikme</div><div id="ms" class="v">-- ms</div></div>
        <div class="metric"><div class="k">Yaya / Araç</div><div id="sayilar" class="v">0 / 0</div></div>
        <div class="metric"><div class="k">En Yakın TTC</div><div id="ttc" class="v">--</div></div>
        <div class="metric full"><div class="k">Çıkarım Sağlayıcısı</div><div id="saglayici" class="v small">--</div></div>
        <div class="metric full"><div class="k">Kaynak · Kare</div><div id="kaynak" class="v small">--</div></div>
      </div>
      <div id="uploadBox" class="upload-box" style="display:none">
        <h3>Test Videosu Yükle</h3>
        <div class="upload-card">
          <input id="vidFile" type="file" accept="video/mp4,video/webm,video/quicktime,.mp4,.mov,.webm,.avi,.mkv">
          <button id="vidBtn" class="btn" type="button">Yükle ve Canlı İşle</button>
          <div id="upMsg" class="up-msg">MP4 / MOV / WebM (maks. 100 MB)</div>
        </div>
      </div>
      <div class="alerts">
        <h3>Aktif TTC Uyarıları</h3>
        <div id="uyarilar" class="empty">Aktif çarpışma uyarısı yok.</div>
      </div>
    </div>
  </div>
<script>
async function guncelle() {
  try {
    const r = await fetch('/api/durum', { cache: 'no-store' });
    if (!r.ok) return;
    const d = await r.json();
    const b = document.getElementById('badge');
    b.textContent = d.durum || 'GUVENLI';
    b.className = 'badge ' + (d.durum || 'GUVENLI');
    document.getElementById('fps').textContent = (d.fps ?? 0).toFixed(1);
    document.getElementById('ms').textContent = (d.gecikme_ms ?? 0).toFixed(1) + ' ms';
    document.getElementById('sayilar').textContent = (d.yaya_sayisi ?? 0) + ' / ' + (d.arac_sayisi ?? 0);
    document.getElementById('ttc').textContent = d.ttc_s != null ? d.ttc_s.toFixed(2) + ' s' : '--';
    document.getElementById('saglayici').textContent = d.saglayici || '--';
    document.getElementById('kaynak').textContent = (d.kaynak || '--') + ' · #' + (d.kare_no ?? 0);
    if (d.yukleme_aktif) {
      document.getElementById('uploadBox').style.display = 'block';
    }
    const box = document.getElementById('uyarilar');
    if (d.uyarilar && d.uyarilar.length) {
      box.innerHTML = d.uyarilar.map(u =>
        '<div class="alert-item ' + u.seviye + '"><strong>' + u.seviye +
        '</strong> · TTC ' + u.ttc_s.toFixed(2) + 's (Yaya #' + u.yaya_id + ' - Araç #' + u.arac_id + ')</div>'
      ).join('');
    } else {
      box.innerHTML = '<div class="empty">Aktif çarpışma uyarısı yok.</div>';
    }
  } catch (_) {}
}

document.getElementById('vidBtn').addEventListener('click', async () => {
  const inp = document.getElementById('vidFile');
  const btn = document.getElementById('vidBtn');
  const msg = document.getElementById('upMsg');
  if (!inp.files || !inp.files.length) {
    msg.textContent = 'Önce bir video dosyası seçin.';
    return;
  }
  const dosya = inp.files[0];
  if (dosya.size > 100 * 1024 * 1024) {
    msg.textContent = 'Dosya 100 MB sınırını aşıyor.';
    return;
  }
  btn.disabled = true;
  msg.textContent = 'Yükleniyor (' + (dosya.size / 1048576).toFixed(1) + ' MB)...';
  try {
    const r = await fetch('/api/video-yukle', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/octet-stream',
        'X-Filename': encodeURIComponent(dosya.name)
      },
      body: dosya
    });
    const j = await r.json();
    if (r.ok && j.ok) {
      msg.textContent = 'Aktif edildi: ' + j.dosya;
      inp.value = '';
    } else {
      msg.textContent = 'Hata: ' + (j.hata || r.status);
    }
  } catch (e) {
    msg.textContent = 'Yükleme başarısız: ' + e;
  } finally {
    btn.disabled = false;
  }
});

setInterval(guncelle, 250);
guncelle();
</script>
</body>
</html>
"""


class WebPanelSunucu:
    """Thread-safe cevrimdisi MJPEG, JSON telemetri ve opsiyonel video yukleme sunucusu."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        jpeg_kalite: int = 80,
        yukleme_dizini: Optional[Path] = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.jpeg_kalite = int(jpeg_kalite)
        self.yukleme_dizini: Optional[Path] = Path(yukleme_dizini) if yukleme_dizini else None
        if self.yukleme_dizini is not None:
            self.yukleme_dizini.mkdir(parents=True, exist_ok=True)
        self._kilit = threading.Lock()
        self._kosul = threading.Condition(self._kilit)
        self._son_jpeg: Optional[bytes] = None
        self._kare_sayac: int = 0
        self._bekleyen_video: Optional[Path] = None
        self._durum: Dict[str, Any] = {
            "durum": "HAZIRLANIYOR",
            "fps": 0.0,
            "gecikme_ms": 0.0,
            "saglayici": "-",
            "kare_no": 0,
            "yaya_sayisi": 0,
            "arac_sayisi": 0,
            "ttc_s": None,
            "uyarilar": [],
            "kaynak": "-",
            "yukleme_aktif": self.yukleme_dizini is not None,
        }
        self._kapaniyor = False
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def gercek_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    def bekleyen_video_al(self) -> Optional[Path]:
        with self._kilit:
            v = self._bekleyen_video
            self._bekleyen_video = None
            return v

    def baslat(self) -> None:
        sunucu = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _json_gonder(self, kod: int, veri: Dict[str, Any]) -> None:
                ham = json.dumps(veri, ensure_ascii=False).encode("utf-8")
                self.send_response(kod)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(ham)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(ham)

            def do_GET(self) -> None:  # noqa: N802
                yol = self.path.split("?", 1)[0]
                if yol in ("/", "/index.html"):
                    veri = PANEL_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(veri)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(veri)
                    return

                if yol == "/api/durum":
                    with sunucu._kilit:
                        kopya = dict(sunucu._durum)
                    kopya["yukleme_aktif"] = sunucu.yukleme_dizini is not None
                    self._json_gonder(HTTPStatus.OK, kopya)
                    return

                if yol == "/stream.mjpg":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    self.end_headers()
                    son_id = -1
                    try:
                        while not sunucu._kapaniyor:
                            with sunucu._kosul:
                                if sunucu._kare_sayac == son_id or sunucu._son_jpeg is None:
                                    sunucu._kosul.wait(timeout=1.0)
                                jpeg = sunucu._son_jpeg
                                son_id = sunucu._kare_sayac
                            if jpeg is None:
                                continue
                            parca = (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                                + jpeg
                                + b"\r\n"
                            )
                            self.wfile.write(parca)
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:  # noqa: N802
                yol = self.path.split("?", 1)[0]
                if yol != "/api/video-yukle":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if sunucu.yukleme_dizini is None:
                    self._json_gonder(HTTPStatus.FORBIDDEN, {"ok": False, "hata": "Video yukleme kapali"})
                    return
                try:
                    uzunluk = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self._json_gonder(HTTPStatus.BAD_REQUEST, {"ok": False, "hata": "Gecersiz Content-Length"})
                    return
                if uzunluk <= 0 or uzunluk > MAKS_YUKLEME_BAYT:
                    self._json_gonder(
                        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        {"ok": False, "hata": "Dosya boyutu 0..100 MB araliginda olmali"},
                    )
                    return

                ham_ad = self.headers.get("X-Filename", "video.mp4")
                uzanti = Path(ham_ad).suffix.lower()
                if uzanti not in IZINLI_UZANTILAR:
                    uzanti = ".mp4"
                hedef = sunucu.yukleme_dizini / f"yuklenen_{int(time.time() * 1000)}{uzanti}"

                kalan = uzunluk
                try:
                    with hedef.open("wb") as f:
                        while kalan > 0:
                            parca = self.rfile.read(min(65536, kalan))
                            if not parca:
                                break
                            f.write(parca)
                            kalan -= len(parca)
                except OSError:
                    hedef.unlink(missing_ok=True)
                    self._json_gonder(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "hata": "Yazma hatasi"})
                    return

                cap = cv2.VideoCapture(str(hedef))
                gecerli = cap.isOpened()
                if gecerli:
                    ok, _ = cap.read()
                    gecerli = bool(ok)
                cap.release()
                if not gecerli:
                    hedef.unlink(missing_ok=True)
                    self._json_gonder(HTTPStatus.BAD_REQUEST, {"ok": False, "hata": "Gecerli video okunamadi"})
                    return

                with sunucu._kilit:
                    sunucu._bekleyen_video = hedef
                self._json_gonder(HTTPStatus.OK, {"ok": True, "dosya": hedef.name})

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def guncelle(self, kare_bgr: np.ndarray, durum: Dict[str, Any]) -> None:
        ok, buf = cv2.imencode(
            ".jpg",
            kare_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_kalite],
        )
        jpeg = buf.tobytes() if ok else None
        with self._kosul:
            if jpeg is not None:
                self._son_jpeg = jpeg
                self._kare_sayac += 1
            yeni_durum = dict(durum)
            yeni_durum["yukleme_aktif"] = self.yukleme_dizini is not None
            self._durum = yeni_durum
            self._kosul.notify_all()

    def durdur(self) -> None:
        self._kapaniyor = True
        with self._kosul:
            self._kosul.notify_all()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
