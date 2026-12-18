"""Bakimli-O1: Tamamen internetsiz, sıfır dış bağımlılıklı canlı izleme paneli ve CLI uygulaması.

Kullanım örnekleri:
  # Kart üstü ICM-20948 IMU ile canlı çalışma (T3 Gemstone O1):
  python3 src/canli_panel.py --kaynak imu --saglayici tidl --port 8080

  # Test seti sinyalleriyle 4 sınıfı dönüşümlü göstererek canlı doğrulama:
  python3 src/canli_panel.py --kaynak test-akisi --test-seti test-seti --saglayici oto --port 8080
"""

from __future__ import annotations

import argparse
import json
import platform
import threading
import time
import urllib.parse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from cikarim import TitresimSiniflandirici
from imu_okuyucu import ICM20948SpiOkuyucu, KartLedKontrol
from on_isleme import SINIFLAR, SINIF_ETIKETLERI_TR, sinyal_oku

HTML_SAYFA = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Bakimli-O1 · Canlı Titreşim ve Arıza İzleme</title>
<style>
  :root { --bg:#0b1120; --card:#172033; --line:#2b3a55; --fg:#f8fafc; --muted:#94a3b8; --ok:#22c55e; --err:#ef4444; --acc:#38bdf8; }
  * { box-sizing:border-box; }
  body { margin:0; padding:14px; background:var(--bg); color:var(--fg); font-family:system-ui,-apple-system,sans-serif; }
  .wrap { max-width:1060px; margin:0 auto; display:grid; gap:12px; }
  .top { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px;
         background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px 16px; }
  .badge { padding:6px 12px; border-radius:999px; font-size:12px; font-weight:700; background:#0b3b24; color:#86efac; border:1px solid #166534; }
  .modes { display:flex; flex-wrap:wrap; align-items:center; gap:8px; background:var(--card); border:1px solid var(--line); border-radius:12px; padding:10px 14px; }
  .modes span { font-size:12px; color:var(--muted); font-weight:600; margin-right:4px; }
  .mbtn { background:#0f172a; color:var(--fg); border:1px solid var(--line); border-radius:8px; padding:7px 12px; font-size:12px; font-weight:600; cursor:pointer; }
  .mbtn.active { background:#0284c7; border-color:#38bdf8; color:#fff; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(310px,1fr)); gap:12px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:13px; }
  h1 { margin:0; font-size:19px; }
  h2 { margin:0 0 8px 0; font-size:12px; color:var(--muted); font-weight:700; text-transform:uppercase; letter-spacing:.04em; }
  canvas { width:100%; height:170px; background:#020617; border-radius:8px; display:block; }
  .status { display:flex; align-items:center; gap:12px; margin:6px 0 12px 0; }
  .led { width:22px; height:22px; border-radius:50%; background:var(--ok); box-shadow:0 0 16px var(--ok); flex-shrink:0; }
  .pred { font-size:21px; font-weight:700; }
  .kpi { display:grid; grid-template-columns:repeat(4,1fr); gap:8px; margin-top:10px; }
  .kpi div { background:#0f172a; border:1px solid var(--line); border-radius:8px; padding:8px; }
  .kpi small { display:block; color:var(--muted); font-size:11px; }
  .kpi strong { font-size:14px; font-variant-numeric:tabular-nums; }
  .bar-row { display:grid; grid-template-columns:145px 1fr 52px; align-items:center; gap:8px; margin:7px 0; font-size:13px; }
  .bar { height:10px; background:#0f172a; border-radius:99px; overflow:hidden; }
  .bar > i { display:block; height:100%; background:var(--acc); transition:width .2s; }
  .hist { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
  .pill { font-size:12px; padding:4px 9px; border-radius:999px; border:1px solid var(--line); background:#0f172a; }
  .pill.ok { border-color:#166534; color:#86efac; }
  .pill.err { border-color:#991b1b; color:#fca5a5; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <h1>Bakimli-O1 · Uçta Motor Titreşim ve Rulman Arıza Dedektörü</h1>
      <div id="hwLine" style="color:var(--muted);font-size:12px;margin-top:3px;">T3 Gemstone O1 · İnternetsiz Yerel Çıkarım</div>
    </div>
    <div id="metaBadge" class="badge">Bağlanıyor...</div>
  </div>

  <div class="modes">
    <span>Canlı Giriş Kaynağı:</span>
    <button class="mbtn" id="btn-imu" onclick="setMode('imu')">1. Canlı Kart Üstü ICM-20948 IMU (/dev/spidev0.3)</button>
    <button class="mbtn" id="btn-test-akisi" onclick="setMode('test-akisi')">2. 3 HP Motor Arıza Akışı (Görülmemiş Yük)</button>
    <button class="mbtn" id="btn-saha-gurultulu" onclick="setMode('saha-gurultulu')">3. Gürültülü Saha Testi (Test Seti Dışı · SNR 8 dB)</button>
  </div>

  <div class="grid">
    <div class="card">
      <h2>1. Ham Titreşim Sinyali (2048 Örnek)</h2>
      <canvas id="wave" width="460" height="170"></canvas>
    </div>
    <div class="card">
      <h2>2. 2B STFT Spektrogram (64×64 · VibraNet2D Girdisi)</h2>
      <canvas id="spec" width="256" height="170"></canvas>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>3. Anlık 4 TOPS Yapay Zekâ Kararı &amp; Donanım LED</h2>
      <div class="status">
        <div id="led" class="led"></div>
        <div>
          <div id="pred" class="pred">—</div>
          <div id="sub" style="color:var(--muted);font-size:12.5px;margin-top:2px;">Bekleniyor...</div>
        </div>
      </div>
      <div class="kpi">
        <div><small>Model (C7x TIDL)</small><strong id="modMs">—</strong></div>
        <div><small>Uçtan Uca</small><strong id="totMs">—</strong></div>
        <div><small>Titreşim RMS</small><strong id="rmsVal">—</strong></div>
        <div><small>Ölçüm #</small><strong id="sayac">0</strong></div>
      </div>
    </div>

    <div class="card">
      <h2>4. Sınıf Olasılıkları</h2>
      <div id="bars"></div>
    </div>
  </div>

  <div class="card">
    <h2>5. Son Karar Geçmişi</h2>
    <div id="hist" class="hist"></div>
  </div>
</div>
<script>
const waveC = document.getElementById('wave'), wCtx = waveC.getContext('2d');
const specC = document.getElementById('spec'), sCtx = specC.getContext('2d');

async function setMode(m) {
  try { await fetch('/api/mod?kaynak=' + encodeURIComponent(m)); poll(); } catch (e) {}
}

function drawWave(pts, ariza) {
  const w = waveC.width, h = waveC.height;
  wCtx.fillStyle = '#020617'; wCtx.fillRect(0, 0, w, h);
  wCtx.strokeStyle = 'rgba(148,163,184,0.2)';
  wCtx.beginPath(); wCtx.moveTo(0, h/2); wCtx.lineTo(w, h/2); wCtx.stroke();
  if (!pts || !pts.length) return;
  let mx = 0.005; for (const v of pts) mx = Math.max(mx, Math.abs(v));
  wCtx.strokeStyle = ariza ? '#ef4444' : '#22c55e'; wCtx.lineWidth = 1.8;
  wCtx.beginPath();
  for (let i = 0; i < pts.length; i++) {
    const x = (i / (pts.length - 1)) * w;
    const y = h/2 - (pts[i] / mx) * (h * 0.42);
    if (i === 0) wCtx.moveTo(x, y); else wCtx.lineTo(x, y);
  }
  wCtx.stroke();
}

function drawSpec(grid) {
  const w = specC.width, h = specC.height;
  sCtx.fillStyle = '#020617'; sCtx.fillRect(0, 0, w, h);
  if (!grid || !grid.length) return;
  const rows = grid.length, cols = grid[0].length;
  const cw = w / cols, rh = h / rows;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = Math.max(0, Math.min(1, grid[rows - 1 - r][c]));
      const red = Math.round(255 * Math.min(1, v * 1.7));
      const grn = Math.round(255 * Math.max(0, Math.min(1, (v - 0.25) * 1.4)));
      const blu = Math.round(255 * Math.max(0, 1 - v * 1.6));
      sCtx.fillStyle = `rgb(${red},${grn},${blu})`;
      sCtx.fillRect(c * cw, r * rh, Math.ceil(cw), Math.ceil(rh));
    }
  }
}

async function poll() {
  try {
    const r = await fetch('/api/durum');
    const d = await r.json();
    const ariza = d.sinif_adi && d.sinif_adi !== 'normal';
    document.getElementById('hwLine').textContent =
      `Kart: ${d.makine || '-'} (${d.cekirdek || '-'}) · Hızlandırıcı: 13/13 C7x 4 TOPS · Donanım LED: ${d.led_donanim || '-'}`;
    document.getElementById('metaBadge').textContent =
      `Sağlayıcı: ${(d.saglayici || '-').toUpperCase()} · ${d.fps_tahmini || 0} FPS`;
    for (const id of ['imu', 'test-akisi', 'saha-gurultulu']) {
      const el = document.getElementById('btn-' + id);
      if (el) el.className = 'mbtn' + (d.kaynak === id ? ' active' : '');
    }
    document.getElementById('pred').textContent = d.etiket_tr || '—';
    document.getElementById('sub').textContent =
      `Güven: %${((d.guven || 0) * 100).toFixed(1)} · ${d.ornek_bilgi || ''}`;
    const led = document.getElementById('led');
    led.style.background = ariza ? '#ef4444' : '#22c55e';
    led.style.boxShadow = ariza ? '0 0 16px #ef4444' : '0 0 16px #22c55e';
    document.getElementById('modMs').textContent = (d.model_ms || 0).toFixed(2) + ' ms';
    document.getElementById('totMs').textContent = (d.toplam_ms || 0).toFixed(2) + ' ms';
    document.getElementById('rmsVal').textContent = (d.rms_g || 0).toFixed(4) + ' g';
    document.getElementById('sayac').textContent = d.sayac || 0;

    const bars = document.getElementById('bars');
    bars.innerHTML = '';
    for (const [k, v] of Object.entries(d.olasiliklar || {})) {
      const pct = (v * 100).toFixed(1);
      bars.innerHTML += `<div class="bar-row"><span>${k}</span><div class="bar"><i style="width:${pct}%"></i></div><span>%${pct}</span></div>`;
    }
    const hist = document.getElementById('hist');
    hist.innerHTML = '';
    for (const item of (d.gecmis || [])) {
      const cls = item.ariza ? 'err' : 'ok';
      hist.innerHTML += `<span class="pill ${cls}">#${item.sayac} ${item.etiket} (%${(item.guven*100).toFixed(0)})</span>`;
    }
    drawWave(d.dalga || [], ariza);
    drawSpec(d.spektrogram_kucuk || []);
  } catch (e) {}
}
setInterval(poll, 350);
poll();
</script>
</body>
</html>
"""


def donusumlu_test_dosyalari(test_seti: Path) -> list[Path]:
    """4 sınıfı sırayla (normal -> ic_bilezik -> dis_bilezik -> bilya) dönüşümlü listeler."""
    ornekler_koku = test_seti / "ornekler"
    listeler: list[list[Path]] = []
    for sinif in SINIFLAR:
        klasor = ornekler_koku / sinif
        if klasor.is_dir():
            listeler.append(sorted(klasor.glob("*.npy")))
    sirali: list[Path] = []
    en_uzun = max((len(x) for x in listeler), default=0)
    for i in range(en_uzun):
        for lst in listeler:
            if i < len(lst):
                sirali.append(lst[i])
    return sirali


def sunucu_baslat(
    port: int,
    kilit: threading.Lock,
    son_durum: dict[str, Any],
    mod_ref: dict[str, str] | None = None,
) -> ThreadingHTTPServer:
    class Isleyici(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            ayris = urllib.parse.urlparse(self.path)
            if ayris.path == "/api/mod" and mod_ref is not None:
                sorgu = urllib.parse.parse_qs(ayris.query)
                yeni = sorgu.get("kaynak", [""])[0]
                if yeni in ("imu", "test-akisi", "saha-gurultulu"):
                    with kilit:
                        mod_ref["kaynak"] = yeni
                govde = json.dumps({"ok": True, "kaynak": mod_ref["kaynak"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(govde)
                return
            if ayris.path == "/api/durum":
                with kilit:
                    govde = json.dumps(son_durum, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(govde)
                return
            govde = HTML_SAYFA.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(govde)

        def log_message(self, format: str, *a) -> None:
            return

    sunucu = ThreadingHTTPServer(("0.0.0.0", port), Isleyici)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    return sunucu


def saha_bozulmasi_uygula(sinyal: np.ndarray, rng: np.random.Generator, snr_db: float = 8.0) -> np.ndarray:
    """Test seti dışından yeni gürültülü, faz ve genlik kaymalı saha sinyali üretir."""
    kaymis = np.roll(sinyal, int(rng.integers(64, 1500))) * float(rng.uniform(0.82, 1.22))
    guc = float(np.mean(kaymis**2)) + 1e-12
    gurultu_std = float(np.sqrt(guc / (10.0 ** (snr_db / 10.0))))
    return (kaymis + rng.normal(0.0, gurultu_std, size=kaymis.shape)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bakimli-O1 canlı titreşim izleme uygulaması")
    parser.add_argument("--kaynak", choices=("imu", "test-akisi", "saha-gurultulu"), default="imu")
    parser.add_argument("--spi-aygit", type=str, default="/dev/spidev0.3")
    parser.add_argument("--test-seti", type=Path, default=Path("test-seti"))
    parser.add_argument("--model-dizini", type=Path, default=Path("model"))
    parser.add_argument("--saglayici", choices=("oto", "tidl", "cpu"), default="oto")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--aralik-sn", type=float, default=1.8)
    args = parser.parse_args()

    siniflandirici = TitresimSiniflandirici(args.model_dizini, saglayici=args.saglayici)
    led = KartLedKontrol()
    kilit = threading.Lock()
    gecmis: deque[dict[str, Any]] = deque(maxlen=8)
    mod_ref = {"kaynak": args.kaynak}
    makine = platform.node()
    cekirdek = platform.release()

    son_durum: dict[str, Any] = {
        "sayac": 0,
        "kaynak": args.kaynak,
        "saglayici": siniflandirici.aktif_saglayici,
        "makine": makine,
        "cekirdek": cekirdek,
        "gecmis": [],
    }

    sunucu = sunucu_baslat(args.port, kilit, son_durum, mod_ref)
    print(f"Canlı panel hazır -> http://0.0.0.0:{args.port} (sağlayıcı={siniflandirici.aktif_saglayici}, kaynak={args.kaynak})")

    dosyalar = donusumlu_test_dosyalari(args.test_seti)
    dosya_idx = 0
    rng = np.random.default_rng()
    imu_nesnesi: ICM20948SpiOkuyucu | None = None

    def led_oku() -> str:
        if not led.kullanilabilir:
            return "PC modu"
        try:
            g = led.yesil.read_text(encoding="utf-8").strip()
            r = led.kirmizi.read_text(encoding="utf-8").strip()
            return f"GREEN={g} RED={r}"
        except OSError:
            return "izin yok"

    def guncelle(sinyal: np.ndarray, ornek_bilgi: str, aktif_kaynak: str, sayac: int) -> None:
        sonuc = siniflandirici.tahmin_et(sinyal)
        ariza = sonuc["sinif_adi"] != "normal"
        led.durum_goster(ariza)
        led_metin = led_oku()

        sp = sonuc["spektrogram"]
        sp_kucuk = sp.reshape(32, 2, 32, 2).mean(axis=(1, 3))
        lo, hi = float(np.percentile(sp_kucuk, 5)), float(np.percentile(sp_kucuk, 98))
        sp_norm = np.clip((sp_kucuk - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        dalga = sinyal[::8][:256].tolist()

        gecmis.appendleft(
            {
                "sayac": sayac,
                "etiket": sonuc["etiket_tr"],
                "guven": round(sonuc["guven"], 4),
                "ariza": ariza,
            }
        )

        with kilit:
            son_durum.update(
                {
                    "sayac": sayac,
                    "kaynak": aktif_kaynak,
                    "saglayici": sonuc["saglayici"],
                    "makine": makine,
                    "cekirdek": cekirdek,
                    "led_donanim": led_metin,
                    "sinif_adi": sonuc["sinif_adi"],
                    "etiket_tr": sonuc["etiket_tr"],
                    "guven": sonuc["guven"],
                    "rms_g": sonuc["rms_g"],
                    "olasiliklar": {
                        SINIF_ETIKETLERI_TR.get(k, k): v for k, v in sonuc["olasiliklar"].items()
                    },
                    "toplam_ms": sonuc["toplam_ms"],
                    "model_ms": sonuc["model_ms"],
                    "fps_tahmini": round(1000.0 / max(sonuc["toplam_ms"], 0.01), 1),
                    "ornek_bilgi": ornek_bilgi,
                    "dalga": dalga,
                    "spektrogram_kucuk": np.round(sp_norm, 3).tolist(),
                    "gecmis": list(gecmis),
                }
            )
        print(
            f"[{sayac:04d}] [{aktif_kaynak:<14}] {sonuc['etiket_tr']:<32} güven=%{sonuc['guven']*100:5.1f} | "
            f"model={sonuc['model_ms']:4.2f}ms toplam={sonuc['toplam_ms']:4.2f}ms | {led_metin} | {ornek_bilgi}",
            flush=True,
        )

    try:
        sayac = 0
        while True:
            with kilit:
                aktif_kaynak = mod_ref["kaynak"]

            sayac += 1
            if aktif_kaynak == "imu":
                try:
                    if imu_nesnesi is None:
                        imu_nesnesi = ICM20948SpiOkuyucu(args.spi_aygit)
                    sinyal = imu_nesnesi.pencere_topla(ornek_sayisi=2048, ornekleme_hz=1000.0)
                    guncelle(sinyal, f"Canlı ICM-20948 ({args.spi_aygit})", aktif_kaynak, sayac)
                except Exception as exc:
                    print(f"IMU okunamadı ({exc}); test-akisi moduna geçiliyor.", flush=True)
                    with kilit:
                        mod_ref["kaynak"] = "test-akisi"
            else:
                if not dosyalar:
                    raise FileNotFoundError(f"Test dosyası bulunamadı: {args.test_seti / 'ornekler'}")
                yol = dosyalar[dosya_idx % len(dosyalar)]
                dosya_idx += 1
                ham = sinyal_oku(yol)
                gercek_tr = SINIF_ETIKETLERI_TR.get(yol.parent.name, yol.parent.name)
                if aktif_kaynak == "saha-gurultulu":
                    sinyal = saha_bozulmasi_uygula(ham, rng, snr_db=8.0)
                    bilgi = f"Yeni Gürültülü Sinyal (SNR 8 dB · Beklenen: {gercek_tr})"
                else:
                    sinyal = ham
                    bilgi = f"3 HP Kayıt: {yol.name} (Beklenen: {gercek_tr})"
                guncelle(sinyal, bilgi, aktif_kaynak, sayac)
                time.sleep(args.aralik_sn)
    except KeyboardInterrupt:
        print("\nDurduruluyor...", flush=True)
    finally:
        if imu_nesnesi is not None:
            imu_nesnesi.close()
        led.sondur()
        sunucu.shutdown()


if __name__ == "__main__":
    main()
