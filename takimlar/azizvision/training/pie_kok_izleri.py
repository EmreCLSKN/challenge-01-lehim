"""PIE (Rasouli ve dig., ICCV 2019; anotasyonlar MIT) yaya kutu izlerinden kok hareket pencereleri.

Video indirmeden yalniz anotasyonlari kullanir. Ego arac durgunken (OBD hizi < esik) kaydedilen,
tikanmasiz ve kesintisiz kutu izleri 30 -> 20 FPS'e ornekleniyor; kok = kutu alt-orta noktasindan
govde boyuna denk yukseklige kayik nokta (kalca ortasi yaklasimi), olcek = kutu yuksekligi * GOVDE_ORAN.

Cikti (npz): kok (P, T+N, 2) piksel, olcek (P,), set (P,), video (P,), iz (P,).
Video-ayrik bolme: set01-03 egitim, set04 dogrulama, set05 test (yalniz rapor).

    python3 training/pie_kok_izleri.py --pie-dir ~/azv_veri/pie --cikti ~/azv_veri/pie_kok.npz
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

# JAAD sozde etiketlerinde olculen: omuz-kalca (govde) ~ kutu yuksekligi x 0.30; kalca ~ ustten %55
GOVDE_ORAN = 0.30
KALCA_YUKSEKLIK = 0.55


def obd_hiz(yol: Path) -> np.ndarray:
    r = ET.parse(yol).getroot()
    return np.array([float(f.get("OBD_speed", "0")) for f in r.iter("frame")], dtype=np.float32)


def izler(annt: Path):
    r = ET.parse(annt).getroot()
    for t in r.iter("track"):
        if t.get("label") != "pedestrian":
            continue
        kareler = {}
        for b in t.iter("box"):
            if b.get("outside") == "1" or b.get("occluded") == "1":
                continue
            att = {a.get("name"): a.text for a in b.iter("attribute")}
            if att.get("occlusion", "none") != "none":
                continue
            kareler[int(b.get("frame"))] = (float(b.get("xtl")), float(b.get("ytl")),
                                           float(b.get("xbr")), float(b.get("ybr")))
        if kareler:
            yield att.get("id", "?"), kareler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pie-dir", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--N", type=int, default=40)
    ap.add_argument("--adim", type=int, default=5)
    ap.add_argument("--ego-esik", type=float, default=1.0, help="km/sa; ego bu hizin altindaysa durgun")
    ap.add_argument("--min-boy", type=float, default=60.0, help="piksel; kucuk kutular gurultulu")
    args = ap.parse_args()
    L = args.T + args.N
    kok_l, olc_l, set_l, vid_l, iz_l = [], [], [], [], []
    for annt in sorted((args.pie_dir / "annotations").glob("set0*/*_annt.xml")):
        st, vid = annt.parent.name, annt.name.split("_annt")[0]
        hiz = obd_hiz(args.pie_dir / "annotations_vehicle" / st / f"{vid}_obd.xml")
        for iid, kareler in izler(annt):
            sk = sorted(kareler)
            # 30 FPS -> 20 FPS: 1.5 kare adimiyla ara degerleme, yalniz kesintisiz bloklarda
            bloklar, bas = [], 0
            for i in range(1, len(sk) + 1):
                if i == len(sk) or sk[i] != sk[i - 1] + 1:
                    bloklar.append(sk[bas:i]); bas = i
            for blok in bloklar:
                if len(blok) < int(L * 1.5) + 2:
                    continue
                f0 = blok[0]
                kutu = np.array([kareler[f] for f in blok], dtype=np.float64)
                ego = hiz[np.clip(np.array(blok), 0, len(hiz) - 1)]
                t30 = np.arange(len(blok), dtype=np.float64)
                t20 = np.arange(0, len(blok) - 1, 1.5)
                k20 = np.stack([np.interp(t20, t30, kutu[:, j]) for j in range(4)], axis=1)
                e20 = np.interp(t20, t30, ego)
                cx = 0.5 * (k20[:, 0] + k20[:, 2])
                h = k20[:, 3] - k20[:, 1]
                cy = k20[:, 1] + KALCA_YUKSEKLIK * h
                for s in range(0, len(t20) - L + 1, args.adim):
                    e = slice(s, s + L)
                    if e20[e].max() >= args.ego_esik or np.median(h[e][: args.T]) < args.min_boy:
                        continue
                    kok_l.append(np.stack([cx[e], cy[e]], axis=1).astype(np.float32))
                    olc_l.append(float(np.median(h[e][: args.T])) * GOVDE_ORAN)
                    set_l.append(st); vid_l.append(f"{st}/{vid}"); iz_l.append(f"{st}/{vid}/{iid}")
    np.savez_compressed(args.cikti, kok=np.stack(kok_l), olcek=np.array(olc_l, np.float32),
                        set=np.array(set_l), video=np.array(vid_l), iz=np.array(iz_l))
    s = np.array(set_l)
    print(f"{len(kok_l)} pencere, {len(set(iz_l))} iz;", {k: int((s == k).sum()) for k in sorted(set(set_l))})


if __name__ == "__main__":
    main()
