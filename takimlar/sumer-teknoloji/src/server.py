#!/usr/bin/env python3
"""WireGuardia monitoring panel running on the T3-GEM-O1 (Python standard library only).

Usage (on the board, as root):
    sudo python3 server.py --iface eth0                 # live
    python3 server.py --pcap capture.pcap --loop        # replay a recording (no root needed)

By default the panel only listens on 127.0.0.1:8080; reach it from outside through an SSH tunnel:
    ssh -p <port> -L 8080:127.0.0.1:8080 <user>@<board-ip>   ->  http://localhost:8080
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import threading
import time
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from auth import SessionManager, read_cookie
from capture import SNAPLEN, pcap_replay, resilient_live_capture
from detector import Detector
from features import WindowAggregator
from pcapstream import PcapWriter
from thermal import Thermal

HERE = os.path.dirname(os.path.abspath(__file__))
REC_DIR = os.path.join(HERE, "recordings")
WEB_DIR = os.path.join(HERE, "web")
LABEL_RE = re.compile(r"^[a-z0-9_]{1,32}$")


class State:
    def __init__(self, source_desc: str, detector=None, window: float = 1.0):
        self.lock = threading.Lock()
        self.detector = detector
        self.window = window
        self.source = source_desc
        self.started = time.time()
        self.error = ""
        self.history = deque(maxlen=120)      # per-window summaries (charts)
        self.last_ips: list = []              # IP table of the last window
        self.alerts = deque(maxlen=300)
        self.alert_seq = 0
        self.packets = deque(maxlen=60)       # most recent packets
        self.proto_total = Counter()
        self.pkts_total = 0
        self.bytes_total = 0
        self.recorder: PcapWriter | None = None
        self.rec_label = ""
        self.rec_path = ""
        self.rec_started = 0.0
        self.thermal_now: dict = {"zones": [], "fan": None}
        self.thermal_hist = deque(maxlen=120)  # [t, [zone temperatures], fan %]

    def on_thermal(self, reading: dict):
        with self.lock:
            self.thermal_now = reading
            self.thermal_hist.append([round(time.time(), 1),
                                      [z["c"] for z in reading["zones"]], reading["fan"]])

    # --- called from the capture thread when a window closes ---
    def on_window(self, w: dict):
        try:
            hits = self.detector.classify(w, self.window)
        except Exception as e:  # noqa: BLE001
            hits = []
            self.error = f"Model inference error: {e!r}"[:300]
        alerts = [{"t": w["t"], "ip": r["ip"], "label": r["label"], "conf": round(r["conf"], 2),
                   "probs": r.get("probs"), "why": _why(r)} for r in hits]
        tot = w["total"]
        with self.lock:
            self.history.append({"t": w["t"], "pkts": tot["pkts"], "bytes": tot["bytes"],
                                 "alerts": len(alerts)})
            self.last_ips = w["ips"][:25]
            for a in alerts:
                self.alert_seq += 1
                a["id"] = self.alert_seq
                self.alerts.append(a)

    def on_packet(self, ts, orig, data, p):
        with self.lock:
            self.pkts_total += 1
            self.bytes_total += orig
            if p is not None:
                self.proto_total[p.proto] += 1
                self.packets.append([round(ts, 3), p.proto, p.src, p.sport, p.dst, p.dport,
                                     p.flags, orig])
            if self.recorder:
                self.recorder.write(ts, orig, data)

    def snapshot(self, since_alert: int) -> dict:
        with self.lock:
            rec = None
            if self.recorder:
                rec = {"label": self.rec_label, "file": os.path.basename(self.rec_path),
                       "count": self.recorder.count,
                       "secs": round(time.time() - self.rec_started)}
            return {
                "source": self.source,
                "uptime": round(time.time() - self.started),
                "error": self.error,
                "totals": {"pkts": self.pkts_total, "bytes": self.bytes_total,
                           "proto": dict(self.proto_total)},
                "history": list(self.history),
                "ips": self.last_ips,
                "alerts": [a for a in self.alerts if a["id"] > since_alert][-100:],
                "packets": list(self.packets)[-40:],
                "recording": rec,
                "model": self.detector.status(),
                "thermal": {"now": self.thermal_now, "history": list(self.thermal_hist)},
            }

    def start_recording(self, label: str) -> dict:
        if not LABEL_RE.match(label):
            raise ValueError("Label may only contain lowercase letters, digits and _")
        os.makedirs(REC_DIR, exist_ok=True)
        path = os.path.join(REC_DIR, f"{time.strftime('%Y%m%d_%H%M%S')}__{label}.pcap")
        with self.lock:
            if self.recorder:
                raise ValueError("A recording is already running")
            self.recorder = PcapWriter(path, SNAPLEN)
            self.rec_label, self.rec_path, self.rec_started = label, path, time.time()
        return {"file": os.path.basename(path)}

    def stop_recording(self) -> dict:
        with self.lock:
            if not self.recorder:
                raise ValueError("No active recording")
            n = self.recorder.count
            self.recorder.close()
            self.recorder = None
            return {"file": os.path.basename(self.rec_path), "count": n}

    def recordings(self) -> list:
        if not os.path.isdir(REC_DIR):
            return []
        out = []
        for name in sorted(os.listdir(REC_DIR), reverse=True):
            if name.endswith(".pcap"):
                st = os.stat(os.path.join(REC_DIR, name))
                out.append({"file": name, "size": st.st_size,
                            "label": name.split("__", 1)[-1][:-5]})
        return out


def _why(r: dict) -> str:
    return (f"pkts={r['pkts']} syn={r['syn']} syn_ratio={r['syn_ratio']} "
            f"dst_ports={r['uniq_dst_ports']} max_syn_same_dport={r['max_syn_same_dport']} "
            f"udp={r['udp_ratio']} icmp={r['icmp_ratio']}")


def capture_loop(state: State, source_iter, agg: WindowAggregator):
    try:
        for item in source_iter:
            now = time.time()
            if item is None:
                agg.tick(now)
                continue
            ts, orig, data, p = item
            state.on_packet(ts, orig, data, p)
            if p is not None:
                agg.add(p, now)
        agg.flush()
    except PermissionError:
        state.error = "Packet capture needs root: sudo python3 server.py ..."
    except Exception as e:  # noqa: BLE001
        state.error = f"Capture error: {e!r}"


def thermal_loop(state: State, interval: float = 1.0):
    th = Thermal()
    if not th.available:
        return
    while True:
        state.on_thermal(th.read())
        time.sleep(interval)


MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
        ".ico": "image/x-icon", ".woff2": "font/woff2"}
# All scripts live in separate files: inline scripts never run (XSS hardening). Inline styles stay allowed
# for the table bars.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")


def make_handler(state: State, sessions: SessionManager):
    web = os.path.realpath(WEB_DIR)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", CSP)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200, extra=None):
            self._send(code, json.dumps(obj).encode(), "application/json; charset=utf-8", extra)

        def _redirect(self, location: str):
            self._send(302, b"", "text/plain", {"Location": location})

        def _file(self, rel: str):
            path = os.path.realpath(os.path.join(web, rel))
            ext = os.path.splitext(path)[1]
            if not path.startswith(web + os.sep) or ext not in MIME or not os.path.isfile(path):
                self._json({"error": "not found"}, 404)
                return
            with open(path, "rb") as f:
                self._send(200, f.read(), MIME[ext])

        def _user(self) -> str | None:
            return sessions.authenticate(self.headers.get("Cookie"), self.headers.get("Authorization"))

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path.startswith("/assets/"):                # css/js/images: also used by the login page
                self._file(path[len("/assets/"):])
                return
            user = self._user()
            if path == "/login":
                if user and sessions.enabled:
                    self._redirect("/")
                else:
                    self._file("login.html")
                return
            if not user:
                if path in ("/", "/index.html"):
                    self._redirect("/login")
                else:
                    self._json({"error": "login required"}, 401)
                return
            if path in ("/", "/index.html"):
                self._file("index.html")
            elif path == "/events":
                self._events()
            elif path == "/api/recordings":
                self._json(state.recordings())
            elif path == "/api/me":
                self._json({"user": user, "login_required": sessions.enabled})
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            # Only JSON bodies are accepted: a cross-site form post (CSRF) cannot produce this content type,
            # and the SameSite=Strict cookie is not attached to requests coming from other sites.
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json({"error": "JSON expected"}, 415)
                return
            n = min(int(self.headers.get("Content-Length") or 0), 64 * 1024)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                self._json({"error": "invalid JSON"}, 400)
                return
            client = self.client_address[0]
            if self.path == "/api/login":
                remaining = sessions.locked_for(client)
                if remaining:
                    print(f"[login] {client} locked ({remaining} s)", flush=True)
                    self._json({"error": f"Too many failed attempts. Try again in {remaining} s."}, 429)
                    return
                token = sessions.login(client, str(body.get("user", "")), str(body.get("password", "")))
                if not token:
                    print(f"[login] {client} FAILED", flush=True)
                    self._json({"error": "Invalid username or password."}, 401)
                    return
                print(f"[login] {client} ok", flush=True)
                self._json({"ok": True}, extra={"Set-Cookie": sessions.cookie(token)})
                return
            if self.path == "/api/logout":
                sessions.logout(read_cookie(self.headers.get("Cookie")))
                self._json({"ok": True}, extra={"Set-Cookie": sessions.clear_cookie()})
                return
            if not self._user():
                self._json({"error": "login required"}, 401)
                return
            try:
                if self.path == "/api/record/start":
                    self._json(state.start_recording(str(body.get("label", "")).strip()))
                elif self.path == "/api/record/stop":
                    self._json(state.stop_recording())
                else:
                    self._json({"error": "not found"}, 404)
            except ValueError as e:
                self._json({"error": str(e)}, 400)

        def _events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            last_alert = 0
            try:
                while True:
                    snap = state.snapshot(last_alert)
                    if snap["alerts"]:
                        last_alert = snap["alerts"][-1]["id"]
                    self.wfile.write(b"data: " + json.dumps(snap).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(1.0)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

    return Handler


def main():
    ap = argparse.ArgumentParser(description="WireGuardia network monitoring panel")
    ap.add_argument("--iface", default="eth0", help="interface to capture on (live mode)")
    ap.add_argument("--pcap", help="replay this pcap file instead of live capture")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed (0 = as fast as possible)")
    ap.add_argument("--loop", action="store_true", help="replay the pcap in a loop")
    ap.add_argument("--host", default="127.0.0.1", help="listen address (default: local only)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--window", type=float, default=1.0, help="window length (s)")
    ap.add_argument("--auth-file", help="file containing 'user:password' (enables the login page)")
    ap.add_argument("--model", default=os.path.join(HERE, "..", "model"),
                    help="folder with ids_cnn.onnx + preprocessing.json (+ tidl_artifacts/)")
    ap.add_argument("--threshold", type=float, default=0.6, help="minimum class probability for an alert")
    ap.add_argument("--cpu", action="store_true", help="run the model on the CPU instead of TIDL")
    args = ap.parse_args()

    credentials = None
    if args.auth_file:
        with open(args.auth_file, "rb") as f:
            credentials = f.read().strip()
    elif args.host not in ("127.0.0.1", "localhost", "::1"):
        ap.error("--auth-file is required when the panel listens on a non-local address")

    stop = threading.Event()
    if args.pcap:
        desc = f"pcap: {os.path.basename(args.pcap)}"
        src = pcap_replay(args.pcap, stop, args.speed, args.loop)
    else:
        desc = f"live: {args.iface}"
        src = None   # created below, once the state that receives its status exists

    # systemd and docker stop the panel with SIGTERM. The default action kills the process immediately; if
    # that lands in the middle of a TIDL call (model load included), TIOVX's inter-process lock is never
    # released and every later process that uses the accelerator hangs (only a reboot recovers). We turn the
    # signal into KeyboardInterrupt before the accelerator is opened: Python runs the handler between
    # bytecodes, so a running TIDL call completes first and the capture thread shuts down cleanly.
    def _sigterm(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _sigterm)

    det = Detector(args.model if os.path.isdir(args.model) else None, args.threshold, force_cpu=args.cpu)
    print(f"[panel] model: {det.backend} {det.error}", flush=True)
    state = State(desc, det, args.window)
    agg = WindowAggregator(args.window, state.on_window)
    if src is None:
        src = resilient_live_capture(args.iface, stop,
                                     on_status=lambda msg: setattr(state, "error", msg or ""))
    capture_thread = threading.Thread(target=capture_loop, args=(state, src, agg), daemon=True)
    capture_thread.start()
    threading.Thread(target=thermal_loop, args=(state,), daemon=True).start()

    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(state, SessionManager(credentials)))
    httpd.daemon_threads = True
    print(f"[panel] {desc} | http://{args.host}:{args.port} | login: {'on' if credentials else 'off'}",
          flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        capture_thread.join(timeout=5)   # let the running inference finish so the TIDL session closes cleanly
        if state.recorder:
            state.stop_recording()


if __name__ == "__main__":
    main()
