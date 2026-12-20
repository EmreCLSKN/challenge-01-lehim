"""AzizVision cevrimdisi hafif MJPEG web paneli (sifir ek bagimlilik).

Python standart kutuphanesi (http.server + threading) ve mevcut OpenCV ile
canli kamera/video/test-seti HUD akisini yerel agdaki tarayiciya sunar.
Harici CDN, font veya internet baglantisi kullanmaz.
"""

from __future__ import annotations

import json
import os
import platform
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

class _HizliHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer, ancak acilista ters DNS (socket.getfqdn) yapmaz.

    Standart HTTPServer.server_bind sunucu adini getfqdn ile bulur; cevrimdisi kartta bu ters DNS
    sorgusu zaman asimina kadar ~18 s bekletiyordu. Ad yalniz CGI ortam degiskenlerinde kullanilir.
    """

    def server_bind(self) -> None:
        import socketserver
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


IZINLI_UZANTILAR = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
MAKS_YUKLEME_BAYT = 100 * 1024 * 1024  # 100 MB
MAKS_KARE_BAYT = 4 * 1024 * 1024  # 4 MB

PANEL_HTML = """<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AzizVision — T3-GEM-O1 Canlı Kokpit Paneli</title>
<style>
  :root {
    --bg: #070a0f;
    --bg-grid: rgba(56, 189, 248, 0.035);
    --panel: #0d121a;
    --panel-2: #121925;
    --panel-3: #182233;
    --border: #1e2a3d;
    --border-hi: #2f4260;
    --text: #edf2f7;
    --muted: #8494ad;
    --dim: #55657d;
    --green: #22e568;
    --green-soft: rgba(34, 229, 104, 0.14);
    --amber: #f59e0b;
    --amber-soft: rgba(245, 158, 11, 0.16);
    --red: #ef4444;
    --red-soft: rgba(239, 68, 68, 0.18);
    --cyan: #38bdf8;
    --cyan-soft: rgba(56, 189, 248, 0.14);
    --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
    --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; }
  body {
    background-color: var(--bg);
    background-image:
      linear-gradient(var(--bg-grid) 1px, transparent 1px),
      linear-gradient(90deg, var(--bg-grid) 1px, transparent 1px),
      radial-gradient(ellipse 80% 50% at 50% -10%, rgba(34, 229, 104, 0.07), transparent 65%);
    background-size: 28px 28px, 28px 28px, 100% 100%;
    color: var(--text);
    font-family: var(--sans);
    padding: 14px 16px 20px;
    line-height: 1.4;
    overflow-x: clip;
  }
  @media (max-width: 640px) { body { padding: 10px; } }
  .shell { max-width: 1480px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; min-width: 0; }

  /* Ust Komuta Cubugu */
  .topbar {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; padding: 10px 16px;
    background: rgba(13, 18, 26, 0.92);
    border: 1px solid var(--border);
    border-radius: 10px;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.38);
  }
  .brand-wrap { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
  .brand-mark {
    width: 30px; height: 30px; border-radius: 7px;
    background: var(--green-soft); border: 1px solid rgba(34, 229, 104, 0.4);
    display: grid; place-items: center; color: var(--green); flex-shrink: 0;
  }
  .brand { font-size: 18px; font-weight: 800; letter-spacing: 0.04em; display: inline-flex; align-items: baseline; gap: 0; }
  .brand span { color: var(--green); }
  .hw-chip {
    font-family: var(--mono); font-size: 11px; font-weight: 600; color: var(--cyan);
    background: var(--cyan-soft); border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 3px 8px; border-radius: 5px; letter-spacing: 0.04em;
  }
  .top-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .conn-pill {
    display: inline-flex; align-items: center; gap: 7px;
    font-family: var(--mono); font-size: 11px; font-weight: 600; letter-spacing: 0.05em;
    color: var(--muted); background: var(--panel-2); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 6px;
  }
  .conn-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--dim); }
  .conn-pill.ok { color: #a7f3c1; border-color: rgba(34, 229, 104, 0.3); }
  .conn-pill.ok .conn-dot { background: var(--green); box-shadow: 0 0 8px var(--green); animation: pulse 2s infinite; }
  .conn-pill.warn { color: #fcd34d; border-color: rgba(245, 158, 11, 0.4); }
  .conn-pill.warn .conn-dot { background: var(--amber); }
  .conn-pill.err { color: #fca5a5; border-color: rgba(239, 68, 68, 0.45); }
  .conn-pill.err .conn-dot { background: var(--red); }

  .badge {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 6px 14px; border-radius: 6px;
    font-family: var(--mono); font-weight: 800; font-size: 12px; letter-spacing: 0.08em;
    border: 1px solid var(--border); background: var(--panel-2); color: var(--text);
    transition: background 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
  }
  .badge::before { content: ""; width: 8px; height: 8px; border-radius: 2px; background: currentColor; }
  .badge.GUVENLI { color: var(--green); background: var(--green-soft); border-color: rgba(34, 229, 104, 0.45); }
  .badge.DIKKAT { color: var(--amber); background: var(--amber-soft); border-color: rgba(245, 158, 11, 0.55); }
  .badge.TEHLIKE {
    color: #fff; background: var(--red); border-color: #ff7b7b;
    box-shadow: 0 0 18px rgba(239, 68, 68, 0.55);
    animation: alertPulse 0.9s ease-in-out infinite;
  }
  .badge.HAZIRLANIYOR { color: var(--cyan); background: var(--cyan-soft); border-color: rgba(56, 189, 248, 0.4); }

  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.45; } }
  @keyframes alertPulse {
    0%, 100% { box-shadow: 0 0 16px rgba(239, 68, 68, 0.55); }
    50% { box-shadow: 0 0 28px rgba(239, 68, 68, 0.9); }
  }

  /* Ana Izgara */
  .grid {
    display: grid;
    grid-template-columns: minmax(0, 2.25fr) minmax(300px, 1fr);
    gap: 12px;
    align-items: start;
  }
  @media (max-width: 960px) { .grid { grid-template-columns: minmax(0, 1fr); } }

  .grid > * { min-width: 0; }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    min-width: 0;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .panel.danger-ring {
    border-color: rgba(239, 68, 68, 0.78);
    box-shadow: 0 0 0 1px rgba(239, 68, 68, 0.35), 0 0 26px rgba(239, 68, 68, 0.22);
  }
  .panel.warn-ring {
    border-color: rgba(245, 158, 11, 0.6);
    box-shadow: 0 0 0 1px rgba(245, 158, 11, 0.2);
  }

  /* Video Kokpit Alani */
  .vp-head {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    padding: 8px 12px;
    background: var(--panel-2);
    border-bottom: 1px solid var(--border);
  }
  .vp-title {
    display: flex; align-items: center; gap: 8px;
    font-family: var(--mono); font-size: 11px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted);
  }
  .live-tag {
    display: inline-flex; align-items: center; gap: 5px;
    background: rgba(239, 68, 68, 0.16); color: #fca5a5;
    border: 1px solid rgba(239, 68, 68, 0.35);
    padding: 2px 7px; border-radius: 4px; font-size: 10px; font-weight: 700;
  }
  .live-tag i { width: 6px; height: 6px; border-radius: 50%; background: var(--red); display: inline-block; animation: pulse 1.2s infinite; }
  .vp-tools { display: flex; align-items: center; gap: 6px; }
  .icon-btn {
    display: inline-flex; align-items: center; gap: 5px;
    background: var(--panel); color: var(--muted);
    border: 1px solid var(--border); border-radius: 6px;
    padding: 5px 9px; font-family: var(--mono); font-size: 11px; font-weight: 600;
    cursor: pointer; transition: color 0.15s, border-color 0.15s, background 0.15s;
  }
  .icon-btn:hover { color: var(--text); border-color: var(--border-hi); background: var(--panel-3); }
  .icon-btn svg { width: 13px; height: 13px; stroke: currentColor; fill: none; stroke-width: 2; }

  .stream-wrap {
    position: relative;
    background: #040609;
    display: flex; justify-content: center; align-items: center;
    min-height: 320px;
    overflow: hidden;
  }
  .stream-wrap img { width: 100%; height: auto; max-height: 74vh; object-fit: contain; display: block; }
  .stream-wrap:fullscreen { background: #000; }
  .stream-wrap:fullscreen img { max-height: 100vh; height: 100vh; width: 100vw; object-fit: contain; }
  /* HUD kose nisangahlari */
  .hud-corner {
    position: absolute; width: 12px; height: 12px; pointer-events: none;
    border-color: rgba(56, 189, 248, 0.4); border-style: solid; border-width: 0;
  }
  .hud-corner.tl { top: 5px; left: 5px; border-top-width: 2px; border-left-width: 2px; }
  .hud-corner.tr { top: 5px; right: 5px; border-top-width: 2px; border-right-width: 2px; }
  .hud-corner.bl { bottom: 5px; left: 5px; border-bottom-width: 2px; border-left-width: 2px; }
  .hud-corner.br { bottom: 5px; right: 5px; border-bottom-width: 2px; border-right-width: 2px; }

  .vp-foot {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
    padding: 9px 14px; border-top: 1px solid var(--border); background: var(--panel-2);
  }
  .legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted); }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; }
  .kbd-hint { font-family: var(--mono); font-size: 11px; color: var(--dim); }
  .kbd {
    display: inline-block; padding: 1px 5px; border-radius: 4px;
    border: 1px solid var(--border-hi); background: var(--panel); color: var(--muted); font-size: 10px;
  }

  /* Canli Telemetri Sparkline Bar */
  .chart-strip {
    display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 10px;
    padding: 10px 12px; border-top: 1px solid var(--border); background: var(--panel);
  }
  @media (max-width: 640px) { .chart-strip { grid-template-columns: minmax(0, 1fr); } }
  .spark-card {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; min-width: 0;
  }
  .spark-head {
    display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap;
    font-family: var(--mono); font-size: 11px; color: var(--muted);
  }
  .spark-val { font-weight: 700; color: var(--text); font-variant-numeric: tabular-nums; }
  canvas.spark { width: 100%; max-width: 100%; height: 42px; display: block; }

  /* Kart Donanim Telemetrisi (CPU, RAM, GPU/C7x, Sicaklik) */
  .hw-strip {
    border-top: 1px solid var(--border);
    background: var(--panel);
    padding: 10px 12px 12px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .hw-strip-head {
    display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
    font-family: var(--mono); font-size: 10.5px; font-weight: 700;
    letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted);
  }
  .hw-model { color: var(--dim); font-weight: 600; text-transform: none; letter-spacing: 0.02em; }
  .hw-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
  }
  @media (max-width: 820px) { .hw-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .hw-tile {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 10px; display: flex; flex-direction: column; gap: 4px; min-width: 0;
  }
  .hw-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .hw-k {
    font-family: var(--mono); font-size: 10px; font-weight: 700;
    color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em;
  }
  .hw-v {
    font-family: var(--mono); font-size: 18px; font-weight: 800;
    font-variant-numeric: tabular-nums; color: var(--text); line-height: 1.2;
  }
  .hw-v.sm { font-size: 13.5px; }
  .hw-sub {
    font-family: var(--mono); font-size: 10px; color: var(--dim);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .zone-row { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 2px; }
  .zone-chip {
    font-family: var(--mono); font-size: 9.5px; color: var(--muted);
    background: var(--panel); border: 1px solid var(--border);
    padding: 1px 5px; border-radius: 4px; font-variant-numeric: tabular-nums;
  }

  /* Sag Telemetri ve Kontrol Sutunu */
  .rail { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
  .sec-head {
    display: flex; justify-content: space-between; align-items: center;
    padding: 9px 12px; background: var(--panel-2); border-bottom: 1px solid var(--border);
    font-family: var(--mono); font-size: 11px; font-weight: 700;
    letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted);
  }
  .sec-body { padding: 12px; display: flex; flex-direction: column; gap: 10px; }

  /* TTC Risk Gostergesi */
  .ttc-box {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 11px 12px;
  }
  .ttc-top { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }
  .ttc-lbl { font-family: var(--mono); font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .ttc-num {
    font-family: var(--mono); font-size: 22px; font-weight: 800; font-variant-numeric: tabular-nums;
    color: var(--green); white-space: nowrap;
  }
  .ttc-num.warn { color: var(--amber); }
  .ttc-num.danger { color: var(--red); }
  .gauge-track {
    position: relative; height: 8px; border-radius: 4px; overflow: hidden;
    background: #0a0e15; border: 1px solid var(--border);
  }
  .gauge-fill {
    height: 100%; width: 0%; border-radius: 3px;
    background: var(--green); transition: width 0.2s ease, background 0.2s ease;
  }
  .gauge-marks {
    display: flex; justify-content: space-between; margin-top: 5px;
    font-family: var(--mono); font-size: 10px; color: var(--dim);
  }

  /* 2x2 Metrik Izgarasi */
  .cards { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px; min-width: 0; }
  .metric {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 9px 11px; display: flex; flex-direction: column; gap: 4px; min-width: 0;
  }
  .metric .k {
    font-family: var(--mono); font-size: 10px; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.06em;
  }
  .metric .v {
    font-family: var(--mono); font-size: 19px; font-weight: 800;
    font-variant-numeric: tabular-nums; color: var(--text);
  }
  .metric .sub { font-family: var(--mono); font-size: 10px; color: var(--dim); }
  .metric.full { grid-column: 1 / -1; }
  .metric .v.small { font-size: 12px; font-weight: 700; word-break: break-word; line-height: 1.35; }
  .v.ok { color: var(--green); }
  .v.warn { color: var(--amber); }
  .v.err { color: var(--red); }
  .v.cyan { color: var(--cyan); }
  .mini-bar { height: 3px; background: #0a0e15; border-radius: 2px; overflow: hidden; margin-top: 2px; }
  .mini-bar > i { display: block; height: 100%; width: 0%; background: var(--green); transition: width 0.2s ease, background 0.2s ease; }

  .chip-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .pill {
    font-family: var(--mono); font-size: 10px; font-weight: 700; padding: 2px 7px; border-radius: 4px;
    border: 1px solid var(--border); background: var(--panel); color: var(--muted); white-space: nowrap;
  }
  .pill.c7x { color: var(--green); background: var(--green-soft); border-color: rgba(34, 229, 104, 0.35); }
  .pill.cpu { color: var(--amber); background: var(--amber-soft); border-color: rgba(245, 158, 11, 0.35); }
  .pill.hot { color: #fca5a5; background: var(--red-soft); border-color: rgba(239, 68, 68, 0.45); }
  .pill.stab { color: var(--cyan); background: var(--cyan-soft); border-color: rgba(56, 189, 248, 0.35); }

  /* Uyarilar */
  .alert-item {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    font-size: 12px; padding: 8px 10px; border-radius: 6px;
    background: var(--panel-2); border: 1px solid var(--border); border-left: 3px solid var(--amber);
    font-family: var(--mono);
  }
  .alert-item.TEHLIKE { border-left-color: var(--red); background: rgba(239, 68, 68, 0.08); }
  .alert-tag { font-weight: 800; color: var(--amber); }
  .alert-item.TEHLIKE .alert-tag { color: #fca5a5; }
  .empty {
    font-size: 12px; color: var(--muted); padding: 10px; border-radius: 6px;
    background: var(--panel-2); border: 1px dashed var(--border); text-align: center;
  }

  /* Kamera ve Surukle-Birak Yukleme */
  .ctrl-card {
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 10px; display: flex; flex-direction: column; gap: 8px;
  }
  .dropzone {
    position: relative;
    border: 1.5px dashed var(--border-hi); border-radius: 8px; padding: 14px 10px;
    text-align: center; background: rgba(7, 10, 15, 0.55); cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--green); background: rgba(34, 229, 104, 0.06); }
  .dropzone input[type=file] {
    position: absolute; inset: 0; opacity: 0; cursor: pointer; width: 100%; height: 100%;
  }
  .drop-title { font-size: 12px; font-weight: 700; color: var(--text); }
  .drop-sub { font-family: var(--mono); font-size: 11px; color: var(--muted); margin-top: 3px; word-break: break-all; }
  .prog-wrap { height: 5px; background: #0a0e15; border-radius: 3px; overflow: hidden; display: none; }
  .prog-bar { height: 100%; width: 0%; background: var(--green); transition: width 0.12s linear; }

  .btn {
    background: var(--green); color: #051b0c; border: 1px solid rgba(34, 229, 104, 0.6);
    border-radius: 7px; padding: 8px 12px; font-weight: 800; font-size: 12px;
    font-family: var(--mono); letter-spacing: 0.04em; text-transform: uppercase;
    cursor: pointer; transition: transform 0.1s, filter 0.15s;
  }
  .btn:hover:not(:disabled) { filter: brightness(1.08); transform: translateY(-1px); }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn.sec { background: var(--panel-3); color: var(--text); border-color: var(--border-hi); }
  .btn.danger { background: var(--red); color: #fff; border-color: #f87171; }
  .btn-row { display: flex; gap: 8px; }
  .btn-row .btn { flex: 1; }
  .up-msg { font-family: var(--mono); font-size: 11px; color: var(--muted); min-height: 16px; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand-wrap">
      <div class="brand-mark" aria-hidden="true">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
          <circle cx="12" cy="12" r="9" opacity="0.45"/>
          <circle cx="12" cy="12" r="4"/>
          <path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>
        </svg>
      </div>
      <div class="brand">Aziz<span>Vision</span></div>
      <span class="hw-chip">T3-GEM-O1 · C7x DSP</span>
    </div>
    <div class="top-right">
      <div id="connPill" class="conn-pill"><i class="conn-dot"></i><span id="connTxt">BAĞLANIYOR</span></div>
      <div id="badge" class="badge HAZIRLANIYOR">BAĞLANIYOR...</div>
    </div>
  </header>

  <main class="grid">
    <!-- Sol: Ana Akis Kokpiti -->
    <section id="vpPanel" class="panel">
      <div class="vp-head">
        <div class="vp-title">
          <span class="live-tag"><i></i>CANLI AKIŞ</span>
          <span id="vpKaynak">SOKAK KAMERASI / MJPEG</span>
        </div>
        <div class="vp-tools">
          <button id="snapBtn" class="icon-btn" type="button" title="Anlık kareyi PNG indir">
            <svg viewBox="0 0 24 24"><path d="M4 7h4l2-2h4l2 2h4v12H4z"/><circle cx="12" cy="13" r="3.5"/></svg>
            Kare Al
          </button>
          <button id="reloadBtn" class="icon-btn" type="button" title="MJPEG akışını yeniden bağla">
            <svg viewBox="0 0 24 24"><path d="M21 12a9 9 0 1 1-2.64-6.36"/><polyline points="21 3 21 9 15 9"/></svg>
            Yenile
          </button>
          <button id="fsBtn" class="icon-btn" type="button" title="Tam ekran (F)">
            <svg viewBox="0 0 24 24"><polyline points="15 3 21 3 21 9"/><polyline points="9 21 3 21 3 15"/><line x1="21" y1="3" x2="14" y2="10"/><line x1="3" y1="21" x2="10" y2="14"/></svg>
            Tam Ekran
          </button>
        </div>
      </div>

      <div id="streamWrap" class="stream-wrap">
        <span class="hud-corner tl"></span>
        <span class="hud-corner tr"></span>
        <span class="hud-corner bl"></span>
        <span class="hud-corner br"></span>
        <img id="stream" src="/stream.mjpg" alt="AzizVision Canlı Akış">
      </div>

      <div class="vp-foot">
        <div class="legend">
          <span><i class="dot" style="background:#22e568"></i>+0.5s / +1.0s yeşil hayalet (SiMLPe2D)</span>
          <span><i class="dot" style="background:#38bdf8"></i>Mevcut 17-eklem poz</span>
          <span><i class="dot" style="background:#f59e0b"></i>Araç &amp; Singer Kalman rotası</span>
        </div>
        <div class="kbd-hint"><span class="kbd">F</span> Tam ekran</div>
      </div>

      <div class="chart-strip">
        <div class="spark-card">
          <div class="spark-head">
            <span>ÇIKIŞ VERİMİ (FPS)</span>
            <span id="fpsAvg" class="spark-val">ort. --</span>
          </div>
          <canvas id="fpsChart" class="spark" width="320" height="44"></canvas>
        </div>
        <div class="spark-card">
          <div class="spark-head">
            <span>KARE GECİKMESİ (MS)</span>
            <span id="msAvg" class="spark-val">ort. --</span>
          </div>
          <canvas id="msChart" class="spark" width="320" height="44"></canvas>
        </div>
      </div>

      <div class="hw-strip">
        <div class="hw-strip-head">
          <span>KART DONANIM TELEMETRİSİ</span>
          <span id="hwModel" class="hw-model">--</span>
        </div>
        <div class="hw-grid">
          <div class="hw-tile">
            <div class="hw-top"><span class="hw-k">CPU</span><span id="cpuCores" class="pill">--</span></div>
            <div id="cpuVal" class="hw-v">--%</div>
            <div class="mini-bar"><i id="cpuBar"></i></div>
            <div id="cpuSub" class="hw-sub">yük: --</div>
          </div>
          <div class="hw-tile">
            <div class="hw-top"><span class="hw-k">RAM</span><span id="ramPct" class="pill">--%</span></div>
            <div id="ramVal" class="hw-v sm">-- / --</div>
            <div class="mini-bar"><i id="ramBar"></i></div>
            <div id="ramSub" class="hw-sub">süreç RSS: --</div>
          </div>
          <div class="hw-tile">
            <div class="hw-top"><span class="hw-k">GPU / C7x</span><span id="gpuPill" class="pill">--</span></div>
            <div id="gpuVal" class="hw-v sm">--</div>
            <div class="mini-bar"><i id="gpuBar"></i></div>
            <div id="gpuSub" class="hw-sub">--</div>
          </div>
          <div class="hw-tile">
            <div class="hw-top"><span class="hw-k">SICAKLIK</span><span id="tempZone" class="pill">--</span></div>
            <div id="tempVal" class="hw-v">-- °C</div>
            <div class="mini-bar"><i id="tempBar"></i></div>
            <div id="tempZones" class="zone-row"></div>
          </div>
        </div>
      </div>
    </section>

    <!-- Sag: Telemetri ve Kontroller -->
    <aside class="rail">
      <section class="panel">
        <div class="sec-head">
          <span>Canlı Telemetri</span>
          <span id="kareNo" style="color:var(--cyan);font-variant-numeric:tabular-nums;">#000000</span>
        </div>
        <div class="sec-body">
          <div class="ttc-box">
            <div class="ttc-top">
              <span class="ttc-lbl">En Yakın Çarpışma Süresi (TTC)</span>
              <span id="ttc" class="ttc-num">--</span>
            </div>
            <div class="gauge-track"><div id="ttcFill" class="gauge-fill"></div></div>
            <div class="gauge-marks">
              <span>0.0s KRİTİK</span>
              <span>1.0s TEHLİKE</span>
              <span>2.0s DİKKAT</span>
              <span>&gt;2.5s GÜVENLİ</span>
            </div>
          </div>

          <div class="cards">
            <div class="metric">
              <div class="k">FPS</div>
              <div id="fps" class="v">--</div>
              <div class="mini-bar"><i id="fpsBar"></i></div>
            </div>
            <div class="metric">
              <div class="k">Gecikme</div>
              <div id="ms" class="v">-- ms</div>
              <div class="mini-bar"><i id="msBar"></i></div>
            </div>
            <div class="metric">
              <div class="k">Yaya / Araç</div>
              <div id="sayilar" class="v cyan">0 / 0</div>
              <div class="sub">aktif izler</div>
            </div>
            <div class="metric">
              <div class="k">Kamera Titreme</div>
              <div id="titreme" class="v small">--</div>
              <div id="titremeSub" class="sub">LK + RANSAC</div>
            </div>
            <div class="metric full">
              <div class="chip-row">
                <div class="k">Çıkarım Sağlayıcısı</div>
                <span id="hwPill" class="pill">--</span>
              </div>
              <div id="saglayici" class="v small">--</div>
            </div>
            <div class="metric full">
              <div class="k">Kaynak · Kare</div>
              <div id="kaynak" class="v small">--</div>
            </div>
          </div>
        </div>
      </section>

      <section class="panel">
        <div class="sec-head">
          <span>Aktif TTC Uyarıları</span>
          <span id="uyariSay" style="color:var(--text);">0</span>
        </div>
        <div class="sec-body" id="uyarilar">
          <div class="empty">Aktif çarpışma uyarısı yok.</div>
        </div>
      </section>

      <section id="camBox" class="panel" style="display:none">
        <div class="sec-head"><span>Canlı Kamera (Webcam / Telefon)</span></div>
        <div class="sec-body">
          <div class="ctrl-card">
            <div class="btn-row">
              <button id="camBtn" class="btn" type="button">Canlı Kamera Aç</button>
              <button id="flipBtn" class="btn sec" type="button" style="display:none">Ön / Arka</button>
            </div>
            <div id="camMsg" class="up-msg">Kendi kameranı tarayıcıdan anlık işle</div>
          </div>
        </div>
      </section>

      <section id="uploadBox" class="panel" style="display:none">
        <div class="sec-head"><span>Test Videosu Yükle</span><span>MAKS 100 MB</span></div>
        <div class="sec-body">
          <div id="dropZone" class="dropzone">
            <input id="vidFile" type="file" accept="video/mp4,video/webm,video/quicktime,.mp4,.mov,.webm,.avi,.mkv">
            <div class="drop-title">Video sürükleyip bırakın veya seçin</div>
            <div id="dropName" class="drop-sub">MP4 · MOV · WebM · AVI · MKV</div>
          </div>
          <div id="progWrap" class="prog-wrap"><div id="progBar" class="prog-bar"></div></div>
          <button id="vidBtn" class="btn" type="button">Yükle ve Canlı İşle</button>
          <div id="upMsg" class="up-msg">Yüklenen video canlı akışa anında aktarılır.</div>
        </div>
      </section>
    </aside>
  </main>
</div>

<script>
let camAktif = false;
let camStream = null;
let camYuz = 'environment';
let camObjUrl = null;
let sonYanitT = 0;
const fpsHist = [];
const msHist = [];
const HIST_MAX = 60;

const camClientId = 'cam_' + Math.random().toString(36).slice(2, 10);
const camVideo = document.createElement('video');
camVideo.playsInline = true;
camVideo.muted = true;
const camCanvas = document.createElement('canvas');
const camCtx = camCanvas.getContext('2d');

function esc(s) {
  return String(s).replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
}

function drawSpark(canvasId, data, color, maxRef, warnThreshold) {
  const cv = document.getElementById(canvasId);
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = 'rgba(47, 66, 96, 0.35)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h * 0.5); ctx.lineTo(w, h * 0.5);
  ctx.stroke();
  if (data.length < 2) return;
  const hi = Math.max(maxRef, ...data) * 1.1;
  const step = w / (HIST_MAX - 1);
  const startX = w - (data.length - 1) * step;

  ctx.beginPath();
  data.forEach((v, i) => {
    const x = startX + i * step;
    const y = h - 4 - Math.min(1, Math.max(0, v / hi)) * (h - 8);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  const son = data[data.length - 1];
  const strokeCol = (warnThreshold != null && son > warnThreshold) ? '#f59e0b' : color;
  ctx.strokeStyle = strokeCol;
  ctx.lineWidth = 1.8;
  ctx.stroke();

  ctx.lineTo(w, h);
  ctx.lineTo(startX, h);
  ctx.closePath();
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, strokeCol + '38');
  grad.addColorStop(1, strokeCol + '00');
  ctx.fillStyle = grad;
  ctx.fill();
}

function baglantiDurumu(durum, metin) {
  const p = document.getElementById('connPill');
  const t = document.getElementById('connTxt');
  p.className = 'conn-pill ' + durum;
  t.textContent = metin;
}

function barRenk(pct, sari, kirmizi) {
  if (pct >= kirmizi) return 'var(--red)';
  if (pct >= sari) return 'var(--amber)';
  return 'var(--green)';
}

function mbBicim(mb) {
  if (mb == null) return '--';
  return mb >= 1024 ? (mb / 1024).toFixed(2) + ' GB' : Math.round(mb) + ' MB';
}

function sistemYaz(s) {
  if (s.kart_model) document.getElementById('hwModel').textContent = s.kart_model;

  // CPU
  const cpuVal = document.getElementById('cpuVal');
  const cpuBar = document.getElementById('cpuBar');
  if (s.cpu_yuzde != null) {
    const c = Number(s.cpu_yuzde);
    cpuVal.textContent = c.toFixed(1) + '%';
    cpuVal.className = 'hw-v ' + (c >= 85 ? 'err' : (c >= 65 ? 'warn' : 'ok'));
    cpuBar.style.width = Math.min(100, Math.max(0, c)).toFixed(0) + '%';
    cpuBar.style.background = barRenk(c, 65, 85);
  }
  document.getElementById('cpuCores').textContent = (s.cpu_cekirdek || '?') + 'C';
  document.getElementById('cpuSub').textContent = s.yuk_1dk != null ? ('yük ort: ' + Number(s.yuk_1dk).toFixed(2)) : 'yük: --';

  // RAM
  const ramVal = document.getElementById('ramVal');
  const ramBar = document.getElementById('ramBar');
  if (s.ram_kullanilan_mb != null && s.ram_toplam_mb != null) {
    const rp = Number(s.ram_yuzde ?? 0);
    ramVal.textContent = mbBicim(s.ram_kullanilan_mb) + ' / ' + mbBicim(s.ram_toplam_mb);
    document.getElementById('ramPct').textContent = rp.toFixed(0) + '%';
    ramBar.style.width = Math.min(100, Math.max(0, rp)).toFixed(0) + '%';
    ramBar.style.background = barRenk(rp, 72, 88);
  }
  document.getElementById('ramSub').textContent = s.surec_rss_mb != null
    ? ('süreç RSS: ' + Number(s.surec_rss_mb).toFixed(0) + ' MB') : 'süreç RSS: --';

  // GPU / C7x
  const gpuVal = document.getElementById('gpuVal');
  const gpuBar = document.getElementById('gpuBar');
  const gpuPill = document.getElementById('gpuPill');
  const gpuSub = document.getElementById('gpuSub');
  if (s.c7x_toplam > 0) {
    gpuVal.textContent = 'C7x ' + s.c7x_aktif_cekirdek + '/' + s.c7x_toplam + ' DSP';
    gpuVal.className = 'hw-v sm ' + (s.c7x_tidl ? 'ok' : 'cyan');
    gpuPill.textContent = s.c7x_tidl ? 'TIDL' : 'HAZIR';
    gpuPill.className = 'pill ' + (s.c7x_tidl ? 'c7x' : 'stab');
    gpuBar.style.width = s.c7x_tidl ? '100%' : '35%';
    gpuBar.style.background = s.c7x_tidl ? 'var(--green)' : 'var(--cyan)';
    const gEt = s.gpu_etiket ? ('GPU: ' + s.gpu_etiket + (s.gpu_durum ? ' (' + s.gpu_durum + ')' : '')) : 'TI AM67A C7x MMA';
    gpuSub.textContent = gEt;
  } else if (s.gpu_yuzde != null) {
    const g = Number(s.gpu_yuzde);
    gpuVal.textContent = g.toFixed(0) + '%';
    gpuVal.className = 'hw-v ' + (g >= 85 ? 'warn' : 'cyan');
    gpuPill.textContent = 'GPU';
    gpuPill.className = 'pill stab';
    gpuBar.style.width = Math.min(100, Math.max(0, g)).toFixed(0) + '%';
    gpuBar.style.background = 'var(--cyan)';
    gpuSub.textContent = s.gpu_etiket || 'GPU aktif';
  } else {
    gpuVal.textContent = s.gpu_etiket || 'CPU Modu';
    gpuVal.className = 'hw-v sm ' + (s.gpu_durum === 'active' ? 'cyan' : '');
    gpuPill.textContent = s.gpu_durum === 'active' ? 'AKTİF' : (s.gpu_durum === 'suspended' ? 'BOŞTA' : 'CPU');
    gpuPill.className = 'pill ' + (s.gpu_durum === 'active' ? 'stab' : 'cpu');
    gpuBar.style.width = s.gpu_durum === 'active' ? '45%' : '12%';
    gpuBar.style.background = s.gpu_durum === 'active' ? 'var(--cyan)' : 'var(--amber)';
    gpuSub.textContent = s.gpu_durum ? ('durum: ' + s.gpu_durum) : 'C7x hızlandırıcı yok';
  }

  // Sicaklik
  const tempVal = document.getElementById('tempVal');
  const tempBar = document.getElementById('tempBar');
  const tempZone = document.getElementById('tempZone');
  const tempZones = document.getElementById('tempZones');
  if (s.sicaklik_c != null) {
    const tc = Number(s.sicaklik_c);
    tempVal.textContent = tc.toFixed(1) + ' °C';
    tempVal.className = 'hw-v ' + (tc >= 80 ? 'err' : (tc >= 68 ? 'warn' : 'ok'));
    tempBar.style.width = Math.min(100, Math.max(5, ((tc - 20) / 80) * 100)).toFixed(0) + '%';
    tempBar.style.background = barRenk(tc, 68, 80);
    tempZone.textContent = (s.sicaklik_bolge || 'SoC').slice(0, 12);
    tempZone.className = 'pill ' + (tc >= 80 ? 'hot' : (tc >= 68 ? 'cpu' : 'c7x'));
  } else {
    tempVal.textContent = '-- °C';
    tempZone.textContent = '--';
  }
  if (Array.isArray(s.sicakliklar) && s.sicakliklar.length) {
    tempZones.innerHTML = s.sicakliklar.slice(0, 3).map(z =>
      '<span class="zone-chip">' + esc(z.ad) + ' ' + Number(z.c).toFixed(0) + '°</span>'
    ).join('');
  }
}

function telemetriYaz(d) {
  sonYanitT = Date.now();
  baglantiDurumu('ok', camAktif ? 'YEREL KAMERA' : 'BAĞLI');

  const rawDurum = String(d.durum || 'GUVENLI');
  const safeDurum = ['GUVENLI', 'DIKKAT', 'TEHLIKE', 'HAZIRLANIYOR'].includes(rawDurum) ? rawDurum : 'GUVENLI';
  const b = document.getElementById('badge');
  b.textContent = rawDurum;
  b.className = 'badge ' + safeDurum;

  const vp = document.getElementById('vpPanel');
  vp.className = 'panel' + (safeDurum === 'TEHLIKE' ? ' danger-ring' : (safeDurum === 'DIKKAT' ? ' warn-ring' : ''));

  const fps = Number(d.fps ?? 0);
  const ms = Number(d.gecikme_ms ?? 0);
  const fpsEl = document.getElementById('fps');
  fpsEl.textContent = fps.toFixed(1);
  fpsEl.className = 'v ' + (fps >= 10 ? 'ok' : (fps >= 5 ? 'warn' : ''));
  const fpsBar = document.getElementById('fpsBar');
  fpsBar.style.width = Math.min(100, (fps / 20) * 100).toFixed(0) + '%';
  fpsBar.style.background = fps >= 10 ? 'var(--green)' : (fps >= 5 ? 'var(--amber)' : 'var(--red)');

  const msEl = document.getElementById('ms');
  msEl.textContent = ms.toFixed(1) + ' ms';
  msEl.className = 'v ' + (ms > 0 && ms <= 100 ? 'ok' : (ms <= 160 ? 'warn' : (ms > 160 ? 'err' : '')));
  const msBar = document.getElementById('msBar');
  msBar.style.width = Math.min(100, (ms / 200) * 100).toFixed(0) + '%';
  msBar.style.background = ms <= 100 ? 'var(--cyan)' : (ms <= 160 ? 'var(--amber)' : 'var(--red)');

  if (fps > 0 || ms > 0) {
    fpsHist.push(fps); if (fpsHist.length > HIST_MAX) fpsHist.shift();
    msHist.push(ms); if (msHist.length > HIST_MAX) msHist.shift();
    const fOrt = fpsHist.reduce((a, c) => a + c, 0) / fpsHist.length;
    const mOrt = msHist.reduce((a, c) => a + c, 0) / msHist.length;
    document.getElementById('fpsAvg').textContent = 'ort. ' + fOrt.toFixed(1) + ' FPS';
    document.getElementById('msAvg').textContent = 'ort. ' + mOrt.toFixed(1) + ' ms';
    drawSpark('fpsChart', fpsHist, '#22e568', 22, null);
    drawSpark('msChart', msHist, '#38bdf8', 120, 140);
  }

  document.getElementById('sayilar').textContent = (d.yaya_sayisi ?? 0) + ' / ' + (d.arac_sayisi ?? 0);

  const ttcEl = document.getElementById('ttc');
  const ttcFill = document.getElementById('ttcFill');
  if (d.ttc_s != null) {
    const ttc = Number(d.ttc_s);
    ttcEl.textContent = ttc.toFixed(2) + ' s';
    const pct = Math.max(8, Math.min(100, (1 - Math.min(ttc, 2.5) / 2.5) * 100));
    ttcFill.style.width = pct.toFixed(0) + '%';
    if (ttc <= 1.0) {
      ttcEl.className = 'ttc-num danger'; ttcFill.style.background = 'var(--red)';
    } else if (ttc <= 2.0) {
      ttcEl.className = 'ttc-num warn'; ttcFill.style.background = 'var(--amber)';
    } else {
      ttcEl.className = 'ttc-num'; ttcFill.style.background = 'var(--green)';
    }
  } else {
    ttcEl.textContent = '--';
    ttcEl.className = 'ttc-num';
    ttcFill.style.width = '0%';
  }

  const titEl = document.getElementById('titreme');
  const titSub = document.getElementById('titremeSub');
  if (d.kamera_titreme_px != null) {
    titEl.textContent = Number(d.kamera_titreme_px).toFixed(2) + ' px';
    if (d.titreme_telafisi) {
      titEl.className = 'v small warn';
      titSub.textContent = 'TELAFİ AKTİF';
      titSub.style.color = 'var(--amber)';
    } else {
      titEl.className = 'v small ok';
      titSub.textContent = 'SABİT (OTOMATİK)';
      titSub.style.color = 'var(--dim)';
    }
  } else {
    titEl.textContent = '--';
    titSub.textContent = 'LK + RANSAC';
  }

  const sag = d.saglayici || '--';
  document.getElementById('saglayici').textContent = sag;
  const hwPill = document.getElementById('hwPill');
  if (sag.includes('TIDL')) {
    hwPill.textContent = 'C7x DSP'; hwPill.className = 'pill c7x';
  } else if (sag !== '--' && sag !== '-') {
    hwPill.textContent = 'CPU'; hwPill.className = 'pill cpu';
  } else {
    hwPill.textContent = '--'; hwPill.className = 'pill';
  }

  const kno = Number(d.kare_no ?? 0);
  const kay = d.kaynak || '--';
  document.getElementById('kareNo').textContent = '#' + String(kno).padStart(6, '0');
  document.getElementById('kaynak').textContent = kay + ' · #' + kno;
  document.getElementById('vpKaynak').textContent = kay;

  if (d.yukleme_aktif) document.getElementById('uploadBox').style.display = 'block';
  if (d.kamera_aktif) document.getElementById('camBox').style.display = 'block';

  if (d.sistem) sistemYaz(d.sistem);

  const box = document.getElementById('uyarilar');
  const list = Array.isArray(d.uyarilar) ? d.uyarilar : [];
  document.getElementById('uyariSay').textContent = String(list.length);
  if (list.length) {
    box.innerHTML = list.map(u => {
      const sev = u.seviye === 'TEHLIKE' ? 'TEHLIKE' : 'DIKKAT';
      return '<div class="alert-item ' + sev + '">' +
        '<div><span class="alert-tag">' + esc(u.seviye) + '</span> · Yaya #' + esc(u.yaya_id) + ' ↔ Araç #' + esc(u.arac_id) + '</div>' +
        '<strong>' + Number(u.ttc_s).toFixed(2) + 's</strong></div>';
    }).join('');
  } else {
    box.innerHTML = '<div class="empty">Aktif çarpışma uyarısı yok.</div>';
  }
}

async function guncelle() {
  if (camAktif) return;
  try {
    const r = await fetch('/api/durum', { cache: 'no-store' });
    if (!r.ok) { baglantiDurumu('warn', 'HTTP ' + r.status); return; }
    telemetriYaz(await r.json());
  } catch (_) {
    if (sonYanitT && Date.now() - sonYanitT > 2500) {
      baglantiDurumu('err', 'BAĞLANTI KOPUK');
    }
  }
}

function kamerayiKapat() {
  camAktif = false;
  if (camStream) {
    camStream.getTracks().forEach(t => t.stop());
    camStream = null;
  }
  if (camObjUrl) {
    URL.revokeObjectURL(camObjUrl);
    camObjUrl = null;
  }
  document.getElementById('stream').src = '/stream.mjpg?t=' + Date.now();
  const btn = document.getElementById('camBtn');
  btn.textContent = 'Canlı Kamera Aç';
  btn.className = 'btn';
  document.getElementById('flipBtn').style.display = 'none';
  document.getElementById('camMsg').textContent = 'Sunucu akışına dönüldü.';
}

async function kameraDongusu() {
  const img = document.getElementById('stream');
  const msg = document.getElementById('camMsg');
  while (camAktif) {
    if (camVideo.readyState < 2 || !camVideo.videoWidth) {
      await new Promise(r => setTimeout(r, 40));
      continue;
    }
    const maxW = 640;
    const w = Math.min(maxW, camVideo.videoWidth);
    const h = Math.max(2, Math.round(camVideo.videoHeight * (w / camVideo.videoWidth)));
    if (camCanvas.width !== w || camCanvas.height !== h) {
      camCanvas.width = w;
      camCanvas.height = h;
    }
    camCtx.drawImage(camVideo, 0, 0, w, h);
    const blob = await new Promise(res => camCanvas.toBlob(res, 'image/jpeg', 0.72));
    if (!blob || !camAktif) break;
    try {
      const r = await fetch('/api/kare-isle', {
        method: 'POST',
        headers: { 'Content-Type': 'image/jpeg', 'X-Client-Id': camClientId },
        body: blob
      });
      if (!r.ok || !camAktif) {
        msg.textContent = 'Sunucu hatası: ' + r.status;
        await new Promise(res => setTimeout(res, 200));
        continue;
      }
      const hdr = r.headers.get('X-Durum');
      if (hdr) {
        try { telemetriYaz(JSON.parse(decodeURIComponent(hdr))); } catch (_) {}
      }
      const outBlob = await r.blob();
      if (!camAktif) break;
      const yeniUrl = URL.createObjectURL(outBlob);
      img.src = yeniUrl;
      if (camObjUrl) URL.revokeObjectURL(camObjUrl);
      camObjUrl = yeniUrl;
    } catch (e) {
      msg.textContent = 'Bağlantı gecikmesi...';
      await new Promise(res => setTimeout(res, 200));
    }
  }
}

async function kamerayiAc() {
  const btn = document.getElementById('camBtn');
  const msg = document.getElementById('camMsg');
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    msg.textContent = 'Tarayıcı kamera erişimini desteklemiyor (HTTPS gerekli).';
    return;
  }
  msg.textContent = 'Kamera izni isteniyor...';
  try {
    if (camStream) camStream.getTracks().forEach(t => t.stop());
    camStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: camYuz }, width: { ideal: 640 }, height: { ideal: 360 } },
      audio: false
    });
    camVideo.srcObject = camStream;
    await camVideo.play();
    camAktif = true;
    btn.textContent = 'Kamerayı Kapat';
    btn.className = 'btn danger';
    document.getElementById('flipBtn').style.display = 'block';
    msg.textContent = 'Canlı kamera işleniyor (' + (camYuz === 'user' ? 'Ön' : 'Arka') + ')';
    kameraDongusu();
  } catch (e) {
    msg.textContent = 'Kamera açılamadı: ' + (e.message || e);
    kamerayiKapat();
  }
}

document.getElementById('camBtn').addEventListener('click', () => {
  if (camAktif) kamerayiKapat(); else kamerayiAc();
});

document.getElementById('flipBtn').addEventListener('click', async () => {
  camYuz = camYuz === 'environment' ? 'user' : 'environment';
  if (camAktif) {
    camAktif = false;
    await new Promise(r => setTimeout(r, 80));
    kamerayiAc();
  }
});

// Tam ekran, kare alma ve akis yenileme
function tamEkranGecis() {
  const wrap = document.getElementById('streamWrap');
  if (!document.fullscreenElement) {
    if (wrap.requestFullscreen) wrap.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}
document.getElementById('fsBtn').addEventListener('click', tamEkranGecis);
document.addEventListener('keydown', e => {
  if ((e.key === 'f' || e.key === 'F') && !/INPUT|TEXTAREA/.test(document.activeElement.tagName)) {
    tamEkranGecis();
  }
});
document.getElementById('reloadBtn').addEventListener('click', () => {
  if (!camAktif) document.getElementById('stream').src = '/stream.mjpg?t=' + Date.now();
});
document.getElementById('snapBtn').addEventListener('click', () => {
  const img = document.getElementById('stream');
  if (!img.naturalWidth) return;
  const c = document.createElement('canvas');
  c.width = img.naturalWidth; c.height = img.naturalHeight;
  c.getContext('2d').drawImage(img, 0, 0);
  const a = document.createElement('a');
  a.download = 'azizvision_kare_' + Date.now() + '.png';
  a.href = c.toDataURL('image/png');
  a.click();
});

// Surukle-birak + ilerleme cubuklu video yukleme
let seciliDosya = null;
const dropZone = document.getElementById('dropZone');
const vidInput = document.getElementById('vidFile');
const dropName = document.getElementById('dropName');

function dosyaSec(f) {
  seciliDosya = f || null;
  if (seciliDosya) {
    dropName.textContent = seciliDosya.name + ' (' + (seciliDosya.size / 1048576).toFixed(1) + ' MB)';
    dropName.style.color = '#86efac';
  } else {
    dropName.textContent = 'MP4 · MOV · WebM · AVI · MKV';
    dropName.style.color = '';
  }
}
vidInput.addEventListener('change', () => dosyaSec(vidInput.files && vidInput.files[0]));
['dragenter', 'dragover'].forEach(ev => dropZone.addEventListener(ev, e => {
  e.preventDefault(); dropZone.classList.add('drag');
}));
['dragleave', 'drop'].forEach(ev => dropZone.addEventListener(ev, e => {
  e.preventDefault(); dropZone.classList.remove('drag');
}));
dropZone.addEventListener('drop', e => {
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
    dosyaSec(e.dataTransfer.files[0]);
  }
});

document.getElementById('vidBtn').addEventListener('click', () => {
  const dosya = seciliDosya || (vidInput.files && vidInput.files[0]);
  const btn = document.getElementById('vidBtn');
  const msg = document.getElementById('upMsg');
  const pw = document.getElementById('progWrap');
  const pb = document.getElementById('progBar');
  if (!dosya) { msg.textContent = 'Önce bir video dosyası seçin veya sürükleyin.'; return; }
  if (dosya.size > 100 * 1024 * 1024) { msg.textContent = 'Dosya 100 MB sınırını aşıyor.'; return; }

  btn.disabled = true;
  pw.style.display = 'block';
  pb.style.width = '0%';
  msg.textContent = 'Yükleniyor (' + (dosya.size / 1048576).toFixed(1) + ' MB)...';

  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/video-yukle');
  xhr.setRequestHeader('Content-Type', 'application/octet-stream');
  xhr.setRequestHeader('X-Filename', encodeURIComponent(dosya.name));
  xhr.upload.onprogress = e => {
    if (e.lengthComputable) {
      const p = Math.round((e.loaded / e.total) * 100);
      pb.style.width = p + '%';
      msg.textContent = 'Yükleniyor... %' + p;
    }
  };
  xhr.onload = () => {
    btn.disabled = false;
    try {
      const j = JSON.parse(xhr.responseText);
      if (xhr.status === 200 && j.ok) {
        pb.style.width = '100%';
        msg.textContent = 'Aktif edildi: ' + j.dosya;
        vidInput.value = '';
        dosyaSec(null);
      } else {
        msg.textContent = 'Hata: ' + (j.hata || xhr.status);
      }
    } catch (_) {
      msg.textContent = 'Sunucu yanıtı okunamadı (HTTP ' + xhr.status + ')';
    }
    setTimeout(() => { pw.style.display = 'none'; pb.style.width = '0%'; }, 1500);
  };
  xhr.onerror = () => {
    btn.disabled = false;
    pw.style.display = 'none';
    msg.textContent = 'Yükleme başarısız (ağ hatası).';
  };
  xhr.send(dosya);
});

setInterval(guncelle, 250);
guncelle();
</script>
</body>
</html>
"""


class SistemIzleyici:
    """Sifir bagimlilikli Linux (/proc + /sys) kart donanim telemetrisi (CPU, RAM, GPU/C7x, Sicaklik)."""

    _SURUCU_AD = {
        "pvrsrvkm": "PowerVR GPU",
        "i915": "Intel i915",
        "xe": "Intel Xe",
        "amdgpu": "AMD GPU",
        "radeon": "AMD Radeon",
        "nvidia": "NVIDIA GPU",
        "nouveau": "Nouveau GPU",
    }

    def __init__(self, onbellek_sn: float = 1.0) -> None:
        self._onbellek_sn = float(onbellek_sn)
        self._kilit = threading.Lock()
        self._son_t: float = 0.0
        self._son_veri: Dict[str, Any] = {}
        self._son_cpu = self._cpu_ham()
        self._kart_model = self._model_oku()
        self._cekirdek = os.cpu_count() or 1

    @staticmethod
    def _model_oku() -> str:
        for yol in (
            Path("/proc/device-tree/model"),
            Path("/sys/devices/virtual/dmi/id/product_name"),
        ):
            try:
                metin = yol.read_text(encoding="utf-8", errors="ignore").replace("\x00", "").strip()
                if metin:
                    return metin[:48]
            except OSError:
                continue
        return f"{platform.system()} {platform.machine()}"

    @staticmethod
    def _cpu_ham() -> Optional[Tuple[int, int]]:
        try:
            satir = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0].split()
            if satir[0] != "cpu":
                return None
            sayilar = [int(x) for x in satir[1:]]
            bos = sayilar[3] + (sayilar[4] if len(sayilar) > 4 else 0)
            return sum(sayilar), bos
        except (OSError, ValueError, IndexError):
            return None

    def _cpu_yuzde(self) -> Optional[float]:
        simdiki = self._cpu_ham()
        if simdiki is None:
            return None
        onceki = self._son_cpu
        self._son_cpu = simdiki
        if onceki is None:
            return None
        dt = simdiki[0] - onceki[0]
        db = simdiki[1] - onceki[1]
        if dt <= 0:
            return None
        return round(max(0.0, min(100.0, 100.0 * (1.0 - db / dt))), 1)

    @staticmethod
    def _ram_oku() -> Dict[str, Optional[float]]:
        toplam_kb = kullanilabilir_kb = bos_kb = None
        try:
            for satir in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if satir.startswith("MemTotal:"):
                    toplam_kb = int(satir.split()[1])
                elif satir.startswith("MemAvailable:"):
                    kullanilabilir_kb = int(satir.split()[1])
                elif satir.startswith("MemFree:"):
                    bos_kb = int(satir.split()[1])
        except (OSError, ValueError, IndexError):
            pass

        rss_mb: Optional[float] = None
        try:
            for satir in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if satir.startswith("VmRSS:"):
                    rss_mb = round(int(satir.split()[1]) / 1024.0, 1)
                    break
        except (OSError, ValueError, IndexError):
            pass

        if toplam_kb and toplam_kb > 0:
            serbest = kullanilabilir_kb if kullanilabilir_kb is not None else (bos_kb or 0)
            kullanilan = max(0, toplam_kb - serbest)
            return {
                "ram_toplam_mb": round(toplam_kb / 1024.0, 1),
                "ram_kullanilan_mb": round(kullanilan / 1024.0, 1),
                "ram_yuzde": round(100.0 * kullanilan / toplam_kb, 1),
                "surec_rss_mb": rss_mb,
            }
        return {"ram_toplam_mb": None, "ram_kullanilan_mb": None, "ram_yuzde": None, "surec_rss_mb": rss_mb}

    @staticmethod
    def _sicaklik_oku() -> Tuple[Optional[float], Optional[str], List[Dict[str, Any]]]:
        bolgeler: List[Dict[str, Any]] = []
        for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
            try:
                ad = (z / "type").read_text(encoding="utf-8").strip()
                ham = int((z / "temp").read_text(encoding="utf-8").strip())
                c = ham / 1000.0 if ham > 200 else float(ham)
                if 5.0 <= c <= 130.0:
                    kisa = ad.replace("-thermal", "").replace("_temp", "")[:14]
                    bolgeler.append({"ad": kisa, "c": round(c, 1)})
            except (OSError, ValueError):
                continue
        if not bolgeler:
            for h in sorted(Path("/sys/class/hwmon").glob("hwmon*/temp*_input")):
                try:
                    ham = int(h.read_text(encoding="utf-8").strip())
                    c = ham / 1000.0 if ham > 200 else float(ham)
                    if 5.0 <= c <= 130.0:
                        ad_yol = h.parent / "name"
                        ad = ad_yol.read_text(encoding="utf-8").strip()[:14] if ad_yol.is_file() else h.stem
                        bolgeler.append({"ad": ad, "c": round(c, 1)})
                except (OSError, ValueError):
                    continue
        if not bolgeler:
            return None, None, []
        sirali = sorted(bolgeler, key=lambda x: x["c"], reverse=True)
        return sirali[0]["c"], sirali[0]["ad"], sirali[:4]

    @classmethod
    def _gpu_c7x_oku(cls, saglayici: str) -> Dict[str, Any]:
        c7x_toplam = 0
        c7x_aktif = 0
        for r in sorted(Path("/sys/class/remoteproc").glob("remoteproc*")):
            try:
                ad = (r / "name").read_text(encoding="utf-8").strip().lower()
                fw = (r / "firmware").read_text(encoding="utf-8").strip().lower() if (r / "firmware").is_file() else ""
                if "dsp" in ad or "c7" in fw:
                    c7x_toplam += 1
                    if (r / "state").read_text(encoding="utf-8").strip().lower() == "running":
                        c7x_aktif += 1
            except OSError:
                continue

        gpu_yuzde: Optional[float] = None
        gpu_etiket: Optional[str] = None
        gpu_durum: Optional[str] = None
        for card in sorted(Path("/sys/class/drm").glob("card[0-9]*")):
            if "-" in card.name:
                continue
            dev = card / "device"
            if not dev.exists():
                continue
            busy = dev / "gpu_busy_percent"
            if busy.is_file():
                try:
                    gpu_yuzde = float(busy.read_text(encoding="utf-8").strip())
                except (OSError, ValueError):
                    pass
            drv = dev / "driver"
            if drv.is_symlink():
                surucu = drv.resolve().name
                etiket = cls._SURUCU_AD.get(surucu, surucu)
                # Gorsel ekran kontrolcusu (tidss) yerine gercek 3B GPU surucusunu tercih et
                if gpu_etiket is None or surucu in cls._SURUCU_AD:
                    gpu_etiket = etiket
                    rs = dev / "power" / "runtime_status"
                    if rs.is_file():
                        try:
                            gpu_durum = rs.read_text(encoding="utf-8").strip()
                        except OSError:
                            pass

        return {
            "c7x_toplam": c7x_toplam,
            "c7x_aktif_cekirdek": c7x_aktif,
            "c7x_tidl": "TIDL" in (saglayici or ""),
            "gpu_yuzde": gpu_yuzde,
            "gpu_etiket": gpu_etiket,
            "gpu_durum": gpu_durum,
        }

    def oku(self, saglayici: str = "") -> Dict[str, Any]:
        simdi = time.monotonic()
        with self._kilit:
            if self._son_veri and (simdi - self._son_t) < self._onbellek_sn:
                veri = dict(self._son_veri)
                veri["c7x_tidl"] = "TIDL" in (saglayici or "")
                return veri
            cpu = self._cpu_yuzde()
            ram = self._ram_oku()
            sic_c, sic_bolge, sic_liste = self._sicaklik_oku()
            gpu = self._gpu_c7x_oku(saglayici)
            try:
                yuk_1dk: Optional[float] = round(os.getloadavg()[0], 2)
            except (OSError, AttributeError):  # Windows'ta os.getloadavg yoktur
                yuk_1dk = None
            veri = {
                "kart_model": self._kart_model,
                "cpu_cekirdek": self._cekirdek,
                "cpu_yuzde": cpu,
                "yuk_1dk": yuk_1dk,
                **ram,
                "sicaklik_c": sic_c,
                "sicaklik_bolge": sic_bolge,
                "sicakliklar": sic_liste,
                **gpu,
            }
            self._son_veri = veri
            self._son_t = simdi
            return dict(veri)


class WebPanelSunucu:
    """Thread-safe cevrimdisi MJPEG, JSON telemetri ve opsiyonel video yukleme sunucusu."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        jpeg_kalite: int = 80,
        yukleme_dizini: Optional[Path] = None,
        kare_isleyici: Optional[Callable[[str, np.ndarray], Tuple[np.ndarray, Dict[str, Any]]]] = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.jpeg_kalite = int(jpeg_kalite)
        self.yukleme_dizini: Optional[Path] = Path(yukleme_dizini) if yukleme_dizini else None
        if self.yukleme_dizini is not None:
            self.yukleme_dizini.mkdir(parents=True, exist_ok=True)
        self._kare_isleyici = kare_isleyici
        self._sistem = SistemIzleyici(onbellek_sn=1.0)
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
            "kamera_aktif": self._kare_isleyici is not None,
        }
        self._kapaniyor = False
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def gercek_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    def kare_isleyici_ayarla(
        self, fn: Optional[Callable[[str, np.ndarray], Tuple[np.ndarray, Dict[str, Any]]]]
    ) -> None:
        with self._kilit:
            self._kare_isleyici = fn
            self._durum["kamera_aktif"] = fn is not None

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
                # Yalniz okuma telemetrisi: dizustundeki demo sahnesi (demo/sahne.html, localhost) okuyabilsin
                self.send_header("Access-Control-Allow-Origin", "*")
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
                    kopya["kamera_aktif"] = sunucu._kare_isleyici is not None
                    kopya["sistem"] = sunucu._sistem.oku(str(kopya.get("saglayici", "")))
                    self._json_gonder(HTTPStatus.OK, kopya)
                    return

                if yol == "/stream.mjpg":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                    # Demo sahnesi (localhost) akisi tuvale cizip tek parca kaydedebilsin
                    self.send_header("Access-Control-Allow-Origin", "*")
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
                if yol == "/api/kare-isle":
                    isleyici = sunucu._kare_isleyici
                    if isleyici is None:
                        self._json_gonder(HTTPStatus.FORBIDDEN, {"ok": False, "hata": "Canli kamera kapali"})
                        return
                    try:
                        uzunluk = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        self._json_gonder(HTTPStatus.BAD_REQUEST, {"ok": False, "hata": "Gecersiz Content-Length"})
                        return
                    if uzunluk <= 0 or uzunluk > MAKS_KARE_BAYT:
                        self._json_gonder(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"ok": False, "hata": "Kare boyutu 0..4 MB olmali"})
                        return
                    ham = self.rfile.read(uzunluk)
                    arr = np.frombuffer(ham, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is None:
                        self._json_gonder(HTTPStatus.BAD_REQUEST, {"ok": False, "hata": "JPEG okunamadi"})
                        return
                    istemci = (self.headers.get("X-Client-Id", "varsayilan") or "varsayilan")[:48]
                    try:
                        islenmis, durum = isleyici(istemci, bgr)
                    except Exception as exc:  # noqa: BLE001
                        self._json_gonder(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "hata": str(exc)})
                        return
                    ok, buf = cv2.imencode(
                        ".jpg",
                        islenmis,
                        [int(cv2.IMWRITE_JPEG_QUALITY), sunucu.jpeg_kalite],
                    )
                    if not ok:
                        self._json_gonder(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "hata": "JPEG kodlanamadi"})
                        return
                    jpeg = buf.tobytes()
                    from urllib.parse import quote
                    durum_ozet = dict(durum)
                    durum_ozet["yukleme_aktif"] = sunucu.yukleme_dizini is not None
                    durum_ozet["kamera_aktif"] = True
                    durum_ozet["sistem"] = sunucu._sistem.oku(str(durum_ozet.get("saglayici", "")))
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Durum", quote(json.dumps(durum_ozet, ensure_ascii=False)))
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return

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

        self._httpd = _HizliHTTPServer((self.host, self.port), _Handler)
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
            yeni_durum["kamera_aktif"] = self._kare_isleyici is not None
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
