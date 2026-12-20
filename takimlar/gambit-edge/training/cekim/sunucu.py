#!/usr/bin/env python3
"""Telefonla otomatik çekim sunucusu: https://<bilgisayarın adresi>:8766 (Tailscale varsa onun adresi de açılır)

Sertifika bir kez üretilir:
  openssl req -x509 -newkey rsa:2048 -nodes -days 30 -subj /CN=cekim -keyout anahtar.pem -out sertifika.pem

Telefon tarayıcısı kameraya yalnızca HTTPS sayfada erişebildiği için kendinden imzalı sertifika
kullanılır (ilk açılışta tarayıcı uyarısı: "Gelişmiş > yine de devam et").
Sayfa rehberli diziyi (telefon_dizisi.json) gösterir, belirli aralıkla kare yakalar ve buraya yollar.
Fotoğraflar ~/veri/telefon/ham/adim-NNN.jpg olarak kaydedilir (aynı adım yeniden çekilirse üzerine yazar).
"""
import http.server, json, os, ssl, subprocess, threading, time, urllib.parse
from pathlib import Path

DIZIN = Path(__file__).resolve().parent
DIZI = DIZIN.parent / "telefon_dizisi.json"
HEDEF = Path(os.environ.get("CEKIM_HEDEF", Path.home() / "veri/telefon/ham"))
PORT = 8766


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        if "POST" in (a[0] if a else ""):
            print(time.strftime("%H:%M:%S"), fmt % a, flush=True)

    def yanit(self, kod, govde, tip="application/json"):
        b = govde.encode() if isinstance(govde, str) else govde
        self.send_response(kod)
        self.send_header("Content-Type", tip + ("; charset=utf-8" if tip.startswith(("text", "application/json")) else ""))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/":
            self.yanit(200, (DIZIN / "sayfa.html").read_text(encoding="utf-8"), "text/html")
        elif u.path == "/dizi.json":
            self.yanit(200, DIZI.read_text(encoding="utf-8"))
        elif u.path == "/durum":
            HEDEF.mkdir(parents=True, exist_ok=True)
            cekilen = sorted(int(p.stem.split("-")[1]) for p in HEDEF.glob("adim-*.jpg"))
            self.yanit(200, json.dumps({"cekilen": cekilen}))
        else:
            self.yanit(404, "{}")

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path != "/yukle" or self.headers.get("X-Cekim") != "1":
            return self.yanit(403, "{}")
        try:
            no = int(q["adim"][0])
            assert 0 <= no < 1000
        except Exception:
            return self.yanit(400, "{}")
        n = int(self.headers.get("Content-Length", 0))
        if not 1000 < n < 20_000_000:
            return self.yanit(413, "{}")
        veri = self.rfile.read(n)
        if veri[:2] != b"\xff\xd8":
            return self.yanit(415, "{}")
        HEDEF.mkdir(parents=True, exist_ok=True)
        (HEDEF / f"adim-{no:03d}.jpg").write_bytes(veri)
        self.yanit(200, json.dumps({"ok": True, "adim": no, "bayt": n}))


def sunucu(adres):
    srv = http.server.ThreadingHTTPServer((adres, PORT), H)
    bag = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    bag.load_cert_chain(DIZIN / "sertifika.pem", DIZIN / "anahtar.pem")
    srv.socket = bag.wrap_socket(srv.socket, server_side=True)
    return srv


if __name__ == "__main__":
    adresler = ["127.0.0.1"]
    try:
        adresler += subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=5).stdout.split()[:1]
    except Exception:
        pass
    for a in adresler[1:]:
        threading.Thread(target=sunucu(a).serve_forever, daemon=True).start()
        print(f"çekim: https://{a}:{PORT}", flush=True)
    print(f"çekim: https://127.0.0.1:{PORT}  → fotoğraflar {HEDEF}", flush=True)
    sunucu("127.0.0.1").serve_forever()
