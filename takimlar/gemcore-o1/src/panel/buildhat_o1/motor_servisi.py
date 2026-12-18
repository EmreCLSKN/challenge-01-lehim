#!/usr/bin/env python3
"""Build HAT motor servisi: ayri surec, kendi GIL'i (2026-12-05).

Neden: panel (surus_o1.py) surecinde kamera/TIDL/cizim yuku enkoder paketlerini
18-81 ms geciktirdi, PI dongusu 43 Hz'e dustu -> eski veriyle kontrol.

Protokol (satir basina bir JSON):
  stdin  <- {"rpm": {"sol_on":..,"sol_arka":..,"sag_on":..,"sag_arka":..}} | {"kill":1} | {"kapat":1}
  stdout -> ilk satir {"hazir": true, "rpm_sinir": 150}, sonra 0,25 s'de bir durum
stdin kapanirsa (panel oldu) motorlar frenlenir ve cikilir. Komut gelmezse
surus_katmani'nin 0,3 s bekcisi zaten durdurur.
"""
import json
import os
import select
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surus_katmani as sk  # noqa: E402


def yaz(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()


def main():
    s = sk.Surus(jiro_kullan=True)
    s.baslat()                                   # jiro 2 s kalibrasyon
    yaz({"hazir": True, "rpm_sinir": sk.RPM_SINIR})
    son_durum = 0.0
    tampon = ""
    olcum = None                                 # (t_komut, hedef sozluk) tepki suresi icin
    onceki_hedef = {}
    try:
        while True:
            hazir, _, _ = select.select([sys.stdin], [], [], 0.01)
            if hazir:
                parca = os.read(sys.stdin.fileno(), 65536).decode()
                if not parca:                    # EOF: panel kapandi
                    break
                tampon += parca
                *satirlar, tampon = tampon.split("\n")
                for satir in satirlar:
                    if not satir.strip():
                        continue
                    k = json.loads(satir)
                    if "rpm" in k:
                        s.teker_rpm(k["rpm"])
                        h = {a: round(v) for a, v in k["rpm"].items()}
                        if h != onceki_hedef and any(abs(h[a] - onceki_hedef.get(a, 0)) > 20 for a in h):
                            olcum = (time.monotonic(), h, {a: s.durum()[a] for a in h}, k.get("t_http"))
                        onceki_hedef = h
                    elif "kill" in k:
                        s.kill()
                    elif "kapat" in k:
                        return
            t = time.monotonic()
            if olcum:
                t0, h, bas, t_http = olcum[:4]
                d = s.durum()
                oran = min(((d[a] - bas[a]) / (h[a] - bas[a]) for a in h if abs(h[a] - bas[a]) > 20), default=1.0)
                if len(olcum) == 4 and oran >= 0.5:
                    olcum = olcum + ((t - t0) * 1000,)
                if len(olcum) == 5 and oran >= 0.9 or t - t0 > 2.0:
                    y50 = f"{olcum[4]:.0f}" if len(olcum) == 5 else "-"
                    gec = f"{(t0 - t_http) * 1000:.0f}" if t_http else "?"
                    print(f"tepki: hedef {h} | http->servis {gec} ms | %50 {y50} ms | %90 {(t - t0) * 1000:.0f} ms",
                          file=sys.stderr, flush=True)
                    olcum = None
            if t - son_durum >= 0.25:
                son_durum = t
                yaz(s.durum())
    finally:
        s.kapat()                                # 4x pwm(0) fren


if __name__ == "__main__":
    main()
