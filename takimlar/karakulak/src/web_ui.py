#!/usr/bin/env python3
"""NOCTIS-O1 Web UI (zero extra dependencies — stdlib http.server).

Upload any dark image -> runs NOCTIS-O1 v15s640 (ONNX/TIDL) detection + optional
V15-Bright low-light enhancement and returns side-by-side results in the browser.

Usage:
    python3 src/web_ui.py --onnx <path_to_v15s640_core1_o1_u8_relu.onnx> [--port 8080] [--art <tidl_art_dir>]
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
from degerlendir import load_class_names
from noctis_pipeline import compute_bt601_luma, decode_yolov8_heads, letterbox_rgb

COLORS = [
    (0, 230, 120), (255, 190, 40), (80, 200, 255), (255, 110, 110),
    (180, 120, 255), (60, 255, 220), (255, 150, 220), (120, 255, 100),
    (255, 220, 80), (100, 160, 255), (220, 255, 80), (255, 120, 60),
]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NOCTIS-O1 | Karanlık Ortam Nesne Tespiti</title>
<style>
  :root { --bg:#0b0f17; --card:#131a27; --border:#243044; --accent:#00e587; --accent2:#38bdf8; --text:#f1f5f9; --muted:#94a3b8; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:var(--text); min-height:100vh; padding:24px; }
  .wrap { max-width:1180px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:22px; border-bottom:1px solid var(--border); padding-bottom:16px; }
  h1 { font-size:1.55rem; font-weight:700; letter-spacing:-0.02em; }
  h1 span { color:var(--accent); }
  .badge { background:#102a22; color:var(--accent); border:1px solid #166549; padding:6px 12px; border-radius:999px; font-size:.82rem; font-weight:600; }
  .controls { display:grid; grid-template-columns:1fr auto auto auto; gap:14px; align-items:center; background:var(--card); border:1px solid var(--border); border-radius:14px; padding:16px 18px; margin-bottom:20px; }
  @media(max-width:780px){ .controls { grid-template-columns:1fr; } }
  .drop { border:2px dashed #334155; border-radius:10px; padding:12px 16px; cursor:pointer; text-align:center; color:var(--muted); transition:.2s; }
  .drop:hover, .drop.drag { border-color:var(--accent); color:var(--text); background:#0f201d; }
  input[type=file] { display:none; }
  label.opt { display:flex; align-items:center; gap:8px; font-size:.9rem; color:var(--text); cursor:pointer; }
  .slider-box { display:flex; align-items:center; gap:8px; font-size:.88rem; color:var(--muted); }
  button.run { background:var(--accent); color:#04120c; border:none; border-radius:10px; padding:12px 22px; font-weight:700; font-size:.95rem; cursor:pointer; transition:.15s; }
  button.run:hover { filter:brightness(1.08); }
  button.run:disabled { opacity:.45; cursor:not-allowed; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:18px; }
  @media(max-width:780px){ .grid { grid-template-columns:1fr; } }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:14px; overflow:hidden; }
  .panel-head { padding:10px 14px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; font-size:.88rem; font-weight:600; color:var(--muted); }
  .panel-body { min-height:280px; display:flex; align-items:center; justify-content:center; padding:10px; background:#070a10; }
  .panel-body img, .panel-body video { max-width:100%; max-height:540px; border-radius:8px; display:block; cursor:zoom-in; }
  .lightbox { display:none; position:fixed; inset:0; background:rgba(5,8,15,.92); z-index:9999; align-items:center; justify-content:center; padding:20px; cursor:zoom-out; }
  .lightbox.open { display:flex; }
  .lightbox img { max-width:96vw; max-height:94vh; border-radius:10px; box-shadow:0 20px 60px rgba(0,0,0,.6); }
  .dl { display:inline-block; margin-top:10px; background:#1e293b; color:var(--accent); border:1px solid #334155; padding:8px 14px; border-radius:8px; text-decoration:none; font-size:.86rem; font-weight:600; }
  .stats { display:flex; gap:10px; flex-wrap:wrap; margin-top:16px; }
  .chip { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:8px 14px; font-size:.85rem; }
  .chip strong { color:var(--accent); }
  .empty { color:#475569; font-size:.92rem; text-align:center; padding:24px; }
  table { width:100%; border-collapse:collapse; margin-top:16px; background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; font-size:.88rem; }
  th, td { text-align:left; padding:10px 14px; border-bottom:1px solid var(--border); }
  th { color:var(--muted); font-weight:600; background:#0f1622; }
  tr:last-child td { border-bottom:none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div style="display:flex;align-items:center;gap:14px;">
      <img src="/logo.svg" alt="Karakulak" style="width:88px;height:88px;background:none;border:none;padding:0;display:block;">
      <div>
        <h1>NOCTIS-O1 <span>· v15s640_acc9</span></h1>
        <div style="color:var(--muted);font-size:.88rem;margin-top:4px;">Takım Karakulak — T3 Gemstone O1 (TI AM67A Dual-C7x) | Karanlık Ortam Nesne Tespiti</div>
      </div>
    </div>
    <div class="badge" id="backendBadge">Model Hazır</div>
  </header>

  <div id="hwBar" style="background:#0c1f1a;border:1px solid #166549;color:#86efac;border-radius:10px;padding:9px 14px;margin-bottom:14px;font-size:.83rem;font-family:ui-monospace,Consolas,monospace;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
    <span>Donanım doğrulanıyor...</span><span></span>
  </div>

  <div class="controls">
    <div class="drop" id="dropZone">
      <strong id="fileName">Görsel veya video seçin / sürükleyin (.jpg / .png / .mp4 / .mov)</strong>
      <input type="file" id="fileInput" accept="image/*,video/*">
    </div>
    <label class="opt"><input type="checkbox" id="enhanceChk" checked> V15-Bright</label>
    <div class="slider-box">Eşik: <input type="range" id="confSlider" min="0.10" max="0.80" step="0.05" value="0.35"><span id="confVal">0.35</span></div>
    <div style="display:flex;gap:8px;">
      <button class="run" id="camBtn" style="background:#38bdf8;">Canlı Kamera</button>
      <button class="run" id="runBtn" disabled>Analiz Et</button>
    </div>
  </div>

  <div class="grid">
    <div class="panel">
      <div class="panel-head"><span>Orijinal Görüntü</span><span id="origMeta">—</span></div>
      <div class="panel-body" id="origBox"><div class="empty">Henüz görsel yüklenmedi.</div></div>
    </div>
    <div class="panel">
      <div class="panel-head"><span>NOCTIS-O1 Çıktısı</span><span id="outMeta">—</span></div>
      <div class="panel-body" id="outBox"><div class="empty">Analiz sonucu burada görünecek.</div></div>
    </div>
  </div>

  <div class="stats" id="statsBar"></div>
  <div id="tableBox"></div>
  <div style="margin-top:20px;padding:12px 16px;background:#0f1622;border:1px solid var(--border);border-radius:12px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;font-size:.82rem;color:var(--muted);">
    <span><b style="color:var(--text);">Resmî O1 (internetsiz):</b> mAP@0.5 = <b style="color:var(--accent);">0.7433</b> · mAP@0.5:0.95 = <b style="color:var(--accent);">0.5358</b> · 17.53 FPS (tek)</span>
    <span><b style="color:var(--text);">Karanlık (n=71):</b> <b style="color:var(--accent);">0.8836</b> · <b style="color:var(--text);">Dual-C7x:</b> <b style="color:var(--accent);">32.81 FPS</b> · 165/165 C7x · 0 DDR leak</span>
  </div>
</div>
<div class="lightbox" id="lightbox" onclick="this.classList.remove('open')"><img id="lightboxImg" src=""></div>

<script>
let selectedFile = null;
let selectedB64 = null;
let isVideo = false;
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const runBtn = document.getElementById('runBtn');
const confSlider = document.getElementById('confSlider');
const confVal = document.getElementById('confVal');
const enhanceChk = document.getElementById('enhanceChk');

confSlider.oninput = () => confVal.textContent = Number(confSlider.value).toFixed(2);
dropZone.onclick = () => fileInput.click();
dropZone.ondragover = e => { e.preventDefault(); dropZone.classList.add('drag'); };
dropZone.ondragleave = () => dropZone.classList.remove('drag');
dropZone.ondrop = e => { e.preventDefault(); dropZone.classList.remove('drag'); if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); };
fileInput.onchange = e => { if (e.target.files[0]) loadFile(e.target.files[0]); };

function loadFile(file) {
  selectedFile = file;
  isVideo = file.type.startsWith('video/') || /\.(mp4|mov|avi|mkv|webm)$/i.test(file.name);
  document.getElementById('fileName').textContent = `${file.name} (${(file.size/1e6).toFixed(1)} MB)`;
  if (isVideo) {
    const url = URL.createObjectURL(file);
    document.getElementById('origBox').innerHTML = `<video src="${url}" controls muted playsinline></video>`;
    document.getElementById('origMeta').textContent = 'Video hazır';
    runBtn.disabled = false;
  } else {
    const r = new FileReader();
    r.onload = () => {
      selectedB64 = r.result;
      document.getElementById('origBox').innerHTML = `<img src="${selectedB64}">`;
      runBtn.disabled = false;
      runAnalyze();
    };
    r.readAsDataURL(file);
  }
}

runBtn.onclick = runAnalyze;
enhanceChk.onchange = () => { if (!isVideo && selectedB64) runAnalyze(); };
confSlider.onchange = () => { if (!isVideo && selectedB64) runAnalyze(); };

let camStream = null, camActive = false, camBusy = false, camCanvas = null, camVideo = null;
const camBtn = document.getElementById('camBtn');
camBtn.onclick = async () => {
  if (camActive) {
    camActive = false;
    if (camStream) camStream.getTracks().forEach(t => t.stop());
    camStream = null;
    camBtn.textContent = 'Canlı Kamera';
    camBtn.style.background = '#38bdf8';
    return;
  }
  try {
    camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    camVideo = document.createElement('video');
    camVideo.srcObject = camStream;
    camVideo.muted = true;
    camVideo.playsInline = true;
    await camVideo.play();
    camCanvas = document.createElement('canvas');
    document.getElementById('origBox').innerHTML = '';
    camVideo.style.maxWidth = '100%';
    camVideo.style.maxHeight = '540px';
    camVideo.style.borderRadius = '8px';
    document.getElementById('origBox').appendChild(camVideo);
    document.getElementById('outBox').innerHTML = '<img id="camOut" style="max-width:100%;max-height:540px;border-radius:8px;">';
    camActive = true;
    camBtn.textContent = 'Kamerayı Durdur';
    camBtn.style.background = '#f87171';
    camLoop();
  } catch (e) {
    alert('Kamera açılamadı: ' + e.message);
  }
};

async function camLoop() {
  if (!camActive) return;
  if (!camBusy && camVideo && camVideo.videoWidth > 0) {
    camBusy = true;
    try {
      camCanvas.width = 480;
      camCanvas.height = Math.round(480 * camVideo.videoHeight / camVideo.videoWidth);
      camCanvas.getContext('2d').drawImage(camVideo, 0, 0, camCanvas.width, camCanvas.height);
      const b64 = camCanvas.toDataURL('image/jpeg', 0.55);
      const t0 = performance.now();
      const res = await fetch('/api/detect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: b64, conf: parseFloat(confSlider.value), enhance: enhanceChk.checked, live: true })
      });
      const d = await res.json();
      if (!d.error && camActive) {
        const dt = performance.now() - t0;
        const imgEl = document.getElementById('camOut');
        if (imgEl) imgEl.src = 'data:image/jpeg;base64,' + d.image_b64;
        document.getElementById('origMeta').textContent = `Canlı · luma ${d.luma.toFixed(3)}`;
        document.getElementById('outMeta').textContent = `NPU: ${d.ms.toFixed(1)} ms (${(1000/d.ms).toFixed(1)} FPS) · Tünel: ${(1000/dt).toFixed(1)} FPS · ${d.detections.length} tespit`;
        document.getElementById('backendBadge').textContent = d.provider;
      }
    } catch (e) {}
    camBusy = false;
  }
  setTimeout(camLoop, 0);
}

(async () => {
  document.addEventListener('click', e => {
    if (e.target && e.target.tagName === 'IMG' && e.target.closest('.panel-body')) {
      document.getElementById('lightboxImg').src = e.target.src;
      document.getElementById('lightbox').classList.add('open');
    }
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') document.getElementById('lightbox').classList.remove('open');
  });
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    document.getElementById('backendBadge').textContent = s.provider;
    document.getElementById('hwBar').innerHTML =
      `<span><b>HOST:</b> ${s.host} &nbsp;|&nbsp; <b>ARCH:</b> ${s.arch} &nbsp;|&nbsp; <b>KERNEL:</b> ${s.kernel} &nbsp;|&nbsp; <b>DSP:</b> ${s.dsp}</span>` +
      `<span><b>TIDL:</b> ${s.tidl ? 'AKTIF (165/165 C7x)' : 'CPU'} &nbsp;|&nbsp; <b>SAAT:</b> ${s.time}</span>`;
  } catch (e) {}
})();

async function runAnalyze() {
  if (!selectedFile) return;
  runBtn.disabled = true;
  runBtn.textContent = isVideo ? 'Video İşleniyor...' : 'İşleniyor...';
  try {
    if (isVideo) {
      document.getElementById('outBox').innerHTML = `<div class="empty">Video kare kare işleniyor (ByteTrack + ${enhanceChk.checked ? 'V15-Bright' : 'Ham'}), lütfen bekleyin...</div>`;
      const buf = await selectedFile.arrayBuffer();
      const qs = new URLSearchParams({ conf: confSlider.value, enhance: enhanceChk.checked ? '1' : '0', name: selectedFile.name });
      const res = await fetch('/api/detect_video?' + qs.toString(), {
        method: 'POST',
        headers: { 'Content-Type': 'application/octet-stream' },
        body: buf
      });
      const d = await res.json();
      if (d.error) throw new Error(d.error);
      document.getElementById('backendBadge').textContent = d.provider;
      document.getElementById('origMeta').textContent = `${d.width}×${d.height} · ${d.frames} kare`;
      document.getElementById('outMeta').textContent = `${d.fps.toFixed(1)} FPS · ${d.elapsed_sec.toFixed(1)} sn`;
      document.getElementById('outBox').innerHTML = `<div><video src="${d.video_url}" controls autoplay loop muted playsinline></video><a class="dl" href="${d.video_url}" download="noctis_o1_output.mp4">Çıktı Videoyu İndir (.mp4)</a></div>`;
      document.getElementById('statsBar').innerHTML = `
        <div class="chip">Kare: <strong>${d.frames}</strong></div>
        <div class="chip">Süre: <strong>${d.elapsed_sec.toFixed(1)} sn</strong></div>
        <div class="chip">Hız: <strong>${d.fps.toFixed(1)} FPS</strong></div>
        <div class="chip">Mod: <strong>${d.enhanced ? 'V15-Bright + ByteTrack' : 'Ham + ByteTrack'}</strong></div>
      `;
      const entries = Object.entries(d.counts || {}).sort((a,b) => b[1]-a[1]);
      if (entries.length) {
        const rows = entries.map(([k,v]) => `<tr><td><strong>${k}</strong></td><td>${v}</td></tr>`).join('');
        document.getElementById('tableBox').innerHTML = `<table><thead><tr><th>Sınıf</th><th>Stabilize Tespit Sayısı</th></tr></thead><tbody>${rows}</tbody></table>`;
      } else {
        document.getElementById('tableBox').innerHTML = '';
      }
      return;
    }

    const res = await fetch('/api/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: selectedB64, conf: parseFloat(confSlider.value), enhance: enhanceChk.checked })
    });
    const d = await res.json();
    if (d.error) throw new Error(d.error);
    document.getElementById('backendBadge').textContent = d.provider;
    document.getElementById('origMeta').textContent = `${d.width}×${d.height} · luma ${d.luma.toFixed(3)}`;
    document.getElementById('outMeta').textContent = `${d.detections.length} tespit · ${d.ms.toFixed(1)} ms`;
    document.getElementById('outBox').innerHTML = `<img src="data:image/jpeg;base64,${d.image_b64}">`;
    document.getElementById('statsBar').innerHTML = `
      <div class="chip">Süre: <strong>${d.ms.toFixed(1)} ms</strong></div>
      <div class="chip">Tespit: <strong>${d.detections.length}</strong></div>
      <div class="chip">Giriş Luma: <strong>${d.luma.toFixed(3)}</strong> ${d.is_dark ? '(Karanlık)' : '(Normal)'}</div>
      <div class="chip">Mod: <strong>${d.enhanced ? 'V15-Bright + Tespit' : 'Ham + Tespit'}</strong></div>
    `;
    if (d.detections.length) {
      const rows = d.detections.map((x,i) => `<tr><td>${i+1}</td><td><strong>${x.label}</strong></td><td>${(x.score*100).toFixed(1)}%</td><td>[${x.bbox.join(', ')}]</td></tr>`).join('');
      document.getElementById('tableBox').innerHTML = `<table><thead><tr><th>#</th><th>Sınıf</th><th>Güven</th><th>Kutu (x1,y1,x2,y2)</th></tr></thead><tbody>${rows}</tbody></table>`;
    } else {
      document.getElementById('tableBox').innerHTML = '';
    }
  } catch (err) {
    document.getElementById('outBox').innerHTML = `<div class="empty" style="color:#f87171;">Hata: ${err.message}</div>`;
  } finally {
    runBtn.disabled = false;
    runBtn.textContent = 'Analiz Et';
  }
}
</script>
</body>
</html>
"""


def v15_bright_image(bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]

    y_u8 = np.clip(y, 0, 255).astype(np.uint8)
    y_den = cv2.bilateralFilter(y_u8, d=5, sigmaColor=20, sigmaSpace=20).astype(np.float32)
    dark_mask = np.clip((45.0 - y) / 45.0, 0.0, 1.0)
    y_clean = dark_mask * y_den + (1.0 - dark_mask) * y

    mean_l = float(np.mean(y_clean))
    p98 = float(np.percentile(y_clean, 98))
    y_n = np.clip((y_clean - 1.5) / 253.5, 0.0, 1.0)
    gamma = float(np.clip(0.42 if mean_l < 25 else 0.50 if mean_l < 50 else 0.72, 0.36, 0.92))
    gain = float(np.clip(120.0 / max(p98, 22.0), 1.12, 2.50))
    y_lift = np.power(y_n, gamma) * 255.0
    y_lift = y_lift * (gain / (1.0 + (gain - 1.0) * (y_lift / 255.0)))
    y_lift = np.clip(y_lift, 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    y_final = cv2.addWeighted(y_lift, 0.55, clahe.apply(y_lift), 0.45, 0)

    sat_w = np.clip((y_clean - 4.0) / 36.0, 0.15, 1.0)
    cr_c = cv2.GaussianBlur(128.0 + (cr - 128.0) * (0.45 + 0.55 * sat_w), (5, 5), 0)
    cb_c = cv2.GaussianBlur(128.0 + (cb - 128.0) * (0.45 + 0.55 * sat_w), (5, 5), 0)
    out = cv2.cvtColor(np.clip(np.stack([y_final.astype(np.float32), cr_c, cb_c], axis=2), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    blur = cv2.GaussianBlur(out, (0, 0), 1.0)
    return cv2.addWeighted(out, 1.15, blur, -0.15, 0)


class DetectorService:
    def __init__(self, onnx_path: Path | None, art_dir: Path | None, imgsz: int = 640, pt_path: Path | None = None, core: int = 1) -> None:
        self.imgsz = imgsz
        self.pt_model = None
        self.sess = None
        if pt_path is not None:
            import torch
            import torch.nn as nn
            nn.SiLU.forward = lambda self, x: torch.relu(x)
            from ultralytics import YOLO
            self.pt_model = YOLO(str(pt_path))
            self.class_names = [self.pt_model.names[i] for i in sorted(self.pt_model.names)]
            self.provider = f"PyTorch Local ({pt_path.name})"
            return

        import onnxruntime as ort
        self.class_names = load_class_names(SRC_DIR.parent / "test-seti")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if art_dir and art_dir.is_dir() and "TIDLExecutionProvider" in ort.get_available_providers():
            self.sess = ort.InferenceSession(
                str(onnx_path),
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[{"artifacts_folder": str(art_dir), "core_number": core, "debug_level": 0}, {}],
                sess_options=so,
            )
            self.provider = "T3 Gemstone O1 · C7x NPU (TIDL)"
        else:
            self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"], sess_options=so)
            self.provider = "ONNXRuntime CPU (v15s640)"
        self.input_name = self.sess.get_inputs()[0].name

    def predict(self, bgr: np.ndarray, conf: float = 0.25, enhance: bool = True, live: bool = False) -> dict:
        h0, w0 = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        luma = compute_bt601_luma(rgb)
        if enhance and live:
            scale = min(1.0, 320.0 / max(w0, h0))
            small = cv2.resize(bgr, (max(1, round(w0 * scale)), max(1, round(h0 * scale))), interpolation=cv2.INTER_AREA)
            vis_bgr = cv2.resize(v15_bright_image(small), (w0, h0), interpolation=cv2.INTER_LINEAR)
        else:
            vis_bgr = v15_bright_image(bgr) if enhance else bgr.copy()

        t0 = time.perf_counter()
        if self.pt_model is not None:
            r = self.pt_model.predict(bgr, conf=conf, iou=0.45, imgsz=self.imgsz, verbose=False)[0]
            ms = (time.perf_counter() - t0) * 1000.0
            from noctis_pipeline import Detection
            dets = [
                Detection(int(b.cls), self.class_names[int(b.cls)], float(b.conf), *[float(x) for x in b.xyxy[0]])
                for b in r.boxes
            ]
        else:
            lb, sc, px, py = letterbox_rgb(rgb, self.imgsz)
            inp = np.ascontiguousarray(lb.transpose(2, 0, 1)[None, ...])
            outs = self.sess.run(None, {self.input_name: inp})
            ms = (time.perf_counter() - t0) * 1000.0
            dets = decode_yolov8_heads(
                outs, sc, px, py, w0, h0,
                input_size=self.imgsz, conf_thresh=conf, iou_thresh=0.45, class_names=self.class_names,
            )
        ser = []
        for d in dets:
            col = COLORS[d.class_id % len(COLORS)]
            p1, p2 = (int(round(d.x1)), int(round(d.y1))), (int(round(d.x2)), int(round(d.y2)))
            cv2.rectangle(vis_bgr, p1, p2, col, 2)
            txt = f"{d.class_name} {d.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
            ty = max(th + 6, p1[1] - 4)
            cv2.rectangle(vis_bgr, (p1[0], ty - th - 5), (p1[0] + tw + 6, ty + 3), col, -1)
            cv2.putText(vis_bgr, txt, (p1[0] + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (10, 14, 18), 2, cv2.LINE_AA)
            ser.append({"label": d.class_name, "score": round(float(d.confidence), 4), "bbox": [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)]})

        ok, jpg = cv2.imencode(".jpg", vis_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75 if live else 92])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return {
            "provider": self.provider,
            "width": w0,
            "height": h0,
            "luma": round(float(luma), 4),
            "is_dark": bool(luma < 0.08),
            "enhanced": bool(enhance),
            "ms": round(ms, 2),
            "detections": ser,
            "image_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
        }


def _iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ba - inter, 1e-6)


class TwoThreshTracker:
    def __init__(self, high=0.40, low=0.22, iou_thr=0.30, max_age=8, ema=0.50):
        self.high, self.low, self.iou_thr, self.max_age, self.ema = high, low, iou_thr, max_age, ema
        self.tracks = []
        self.next_id = 1

    def update(self, dets):
        hi = [d for d in dets if d.confidence >= self.high]
        lo = [d for d in dets if self.low <= d.confidence < self.high]
        matched_t = set()

        def match_pool(pool):
            pairs = []
            for ti, tr in enumerate(self.tracks):
                if ti in matched_t:
                    continue
                for di, d in enumerate(pool):
                    if d.class_id != tr["class_id"]:
                        continue
                    ov = _iou_xyxy(tr["box"], (d.x1, d.y1, d.x2, d.y2))
                    if ov >= self.iou_thr:
                        pairs.append((ov, ti, di))
            pairs.sort(reverse=True)
            used_d = set()
            for _, ti, di in pairs:
                if ti in matched_t or di in used_d:
                    continue
                matched_t.add(ti)
                used_d.add(di)
                tr, d = self.tracks[ti], pool[di]
                a = self.ema
                tr["box"] = [a * n + (1 - a) * o for o, n in zip(tr["box"], (d.x1, d.y1, d.x2, d.y2))]
                tr["score"] = max(float(d.confidence), tr["score"] * 0.92)
                tr["age"] = 0
                tr["hits"] += 1
            return used_d

        used_hi = match_pool(hi)
        match_pool(lo)
        for di, d in enumerate(hi):
            if di not in used_hi:
                self.tracks.append({
                    "id": self.next_id, "class_id": int(d.class_id), "label": str(d.class_name),
                    "box": [float(d.x1), float(d.y1), float(d.x2), float(d.y2)],
                    "score": float(d.confidence), "age": 0, "hits": 1,
                })
                self.next_id += 1
        out, kept = [], []
        for ti, tr in enumerate(self.tracks):
            if ti not in matched_t:
                tr["age"] += 1
            if tr["age"] <= self.max_age:
                kept.append(tr)
                out.append(tr)
        self.tracks = kept
        return out


VIDEO_CACHE: dict[str, Path] = {}
VIDEO_DIR = Path(tempfile.gettempdir()) / "noctis_o1_web_videos"
VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def make_handler(svc: DetectorService):
    from urllib.parse import parse_qs, urlparse

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/status":
                import platform, socket
                dsp = "unknown"
                try:
                    states = [p.read_text().strip() for p in sorted(Path("/sys/class/remoteproc").glob("remoteproc*/state"))]
                    names = [p.read_text().strip() for p in sorted(Path("/sys/class/remoteproc").glob("remoteproc*/name"))]
                    dsp_s = [st for nm, st in zip(names, states) if "dsp" in nm]
                    dsp = f"{sum(x=='running' for x in dsp_s)}/{len(dsp_s)} C7x running" if dsp_s else ",".join(states)
                except Exception:
                    pass
                info = {
                    "provider": svc.provider,
                    "host": socket.gethostname(),
                    "arch": platform.machine(),
                    "kernel": platform.release(),
                    "dsp": dsp,
                    "tidl": "TIDL" in svc.provider,
                    "time": time.strftime("%H:%M:%S"),
                }
                self._send(200, json.dumps(info).encode("utf-8"), "application/json")
                return
            if self.path == "/logo.svg":
                logo_p = SRC_DIR.parent / "docs" / "karakulak_logo.svg"
                if logo_p.is_file():
                    self._send(200, logo_p.read_bytes(), "image/svg+xml")
                    return
                self._send(404, b"Not found", "text/plain")
                return
            if self.path.startswith("/video/"):
                vid_id = self.path.split("/video/", 1)[1].split("?", 1)[0]
                p = VIDEO_CACHE.get(vid_id)
                if p and p.is_file():
                    self._send(200, p.read_bytes(), "video/mp4")
                    return
                self._send(404, b"Not found", "text/plain")
                return
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path == "/api/detect_video":
                try:
                    qs = parse_qs(parsed.query)
                    conf = float(qs.get("conf", ["0.35"])[0])
                    enhance = qs.get("enhance", ["1"])[0] == "1"
                    length = int(self.headers.get("Content-Length", 0))
                    raw_bytes = self.rfile.read(length)
                    vid_id = str(int(time.time() * 1000))
                    in_p = VIDEO_DIR / f"{vid_id}_in.mp4"
                    tmp_p = VIDEO_DIR / f"{vid_id}_tmp.mp4"
                    out_p = VIDEO_DIR / f"{vid_id}_out.mp4"
                    in_p.write_bytes(raw_bytes)

                    cap = cv2.VideoCapture(str(in_p))
                    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    wr = cv2.VideoWriter(str(tmp_p), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w0, h0))
                    tracker = TwoThreshTracker(high=max(conf, 0.25), low=max(0.15, conf * 0.55), iou_thr=0.30, max_age=8, ema=0.50)

                    t0 = time.perf_counter()
                    n = 0
                    counts: dict[str, int] = {}
                    low_thr = max(0.15, conf * 0.55)
                    while True:
                        ok, bgr = cap.read()
                        if not ok:
                            break
                        vis = v15_bright_image(bgr) if enhance else bgr.copy()
                        if svc.pt_model is not None:
                            r = svc.pt_model.predict(bgr, conf=low_thr, iou=0.45, imgsz=svc.imgsz, verbose=False)[0]
                            from noctis_pipeline import Detection
                            dets = [Detection(int(b.cls), svc.class_names[int(b.cls)], float(b.conf), *[float(x) for x in b.xyxy[0]]) for b in r.boxes]
                        else:
                            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                            lb, sc, px, py = letterbox_rgb(rgb, svc.imgsz)
                            outs = svc.sess.run(None, {svc.input_name: np.ascontiguousarray(lb.transpose(2, 0, 1)[None, ...])})
                            dets = decode_yolov8_heads(outs, sc, px, py, w0, h0, input_size=svc.imgsz, conf_thresh=low_thr, iou_thresh=0.45, class_names=svc.class_names)

                        for tr in tracker.update(dets):
                            col = COLORS[tr["class_id"] % len(COLORS)]
                            x1, y1, x2, y2 = [int(round(v)) for v in tr["box"]]
                            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2 if tr["age"] == 0 else 1)
                            lbl = f"{tr['label']} {tr['score']:.2f} #{tr['id']}"
                            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                            ty = max(th + 6, y1 - 4)
                            cv2.rectangle(vis, (x1, ty - th - 5), (x1 + tw + 6, ty + 3), col, -1)
                            cv2.putText(vis, lbl, (x1 + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (10, 14, 18), 2, cv2.LINE_AA)
                            counts[tr["label"]] = counts.get(tr["label"], 0) + 1
                        wr.write(vis)
                        n += 1
                    cap.release()
                    wr.release()
                    dt = time.perf_counter() - t0

                    subprocess.run([
                        "ffmpeg", "-y", "-i", str(tmp_p),
                        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_p)
                    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    tmp_p.unlink(missing_ok=True)
                    in_p.unlink(missing_ok=True)
                    VIDEO_CACHE[vid_id] = out_p
                    self._send(200, json.dumps({
                        "provider": svc.provider, "width": w0, "height": h0, "frames": n,
                        "elapsed_sec": round(dt, 2), "fps": round(n / max(dt, 1e-6), 2),
                        "enhanced": enhance, "counts": counts, "video_url": f"/video/{vid_id}",
                    }).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return

            if parsed.path != "/api/detect":
                self._send(404, b'{"error":"Not found"}', "application/json")
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                img_data = payload["image"]
                if "," in img_data:
                    img_data = img_data.split(",", 1)[1]
                arr = np.frombuffer(base64.b64decode(img_data), dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("Gorsel okunamadi.")
                out = svc.predict(bgr, conf=float(payload.get("conf", 0.35)), enhance=bool(payload.get("enhance", True)), live=bool(payload.get("live", False)))
                self._send(200, json.dumps(out).encode("utf-8"), "application/json")
            except Exception as exc:
                self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=None, type=Path)
    ap.add_argument("--pt", default=None, type=Path)
    ap.add_argument("--art", default=None, type=Path)
    ap.add_argument("--imgsz", default=640, type=int)
    ap.add_argument("--core", default=1, type=int)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", default=8080, type=int)
    args = ap.parse_args()
    if args.onnx is None and args.pt is None:
        ap.error("--onnx veya --pt belirtilmelidir.")

    svc = DetectorService(args.onnx, args.art, args.imgsz, pt_path=args.pt, core=args.core)
    srv = HTTPServer((args.host, args.port), make_handler(svc))
    print(f"[NOCTIS-O1 UI] {svc.provider} -> http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
