"""AzizVision canli kamera / video uygulamasi: yesil hayalet iskelet + TTC HUD.

Kullanim:
    python3 src/canli.py --kaynak 0 --model-dir model
    python3 src/canli.py --kaynak sokak.mp4 --model-dir model --cikti demo_out.mp4 --headless
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from arac_motoru import AracMotoru
from guvenlik import GuvenlikMotoru
from ongoru import COCO_KEMIKLER, PozOngorucu
from poz_motoru import PozMotoru
from takipci import CokluTakipci


def iskelet_ciz(
    kare: np.ndarray,
    eklemler: np.ndarray,
    renk: Tuple[int, int, int],
    kalinlik: int = 2,
    yari_saydam: float = 1.0,
) -> np.ndarray:
    katman = kare.copy() if yari_saydam < 1.0 else kare
    pts = np.asarray(eklemler, dtype=np.float32)
    for a, b in COCO_KEMIKLER:
        pa = (int(round(pts[a, 0])), int(round(pts[a, 1])))
        pb = (int(round(pts[b, 0])), int(round(pts[b, 1])))
        cv2.line(katman, pa, pb, renk, kalinlik, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(katman, (int(round(x)), int(round(y))), kalinlik + 1, renk, -1, cv2.LINE_AA)
    if yari_saydam < 1.0:
        cv2.addWeighted(katman, yari_saydam, kare, 1.0 - yari_saydam, 0.0, kare)
    return kare


def main() -> None:
    ap = argparse.ArgumentParser(description="AzizVision canli sokak TTC uyari sistemi")
    ap.add_argument("--kaynak", default="0", help="Kamera indeksi (0) veya video yolu")
    ap.add_argument("--model-dir", type=Path, default=Path("model"))
    ap.add_argument("--cikti", type=Path, default=None, help="Opsiyonel kayit video yolu")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    poz_motor = PozMotoru(
        onnx_yolu=args.model_dir / "yolox_s_pose_640.onnx",
        tidl_dizin=args.model_dir / "yolox_pose_tidl",
        cpu_only=args.cpu,
    )
    arac_motor = AracMotoru(
        onnx_yolu=args.model_dir / "yolox_nano_veh_416.onnx",
        tidl_dizin=args.model_dir / "yolox_veh_tidl",
        cpu_only=args.cpu,
    )
    ongorucu = PozOngorucu(
        onnx_yolu=args.model_dir / "simlpe_2d.onnx",
        tidl_dizin=args.model_dir / "simlpe_2d_tidl",
        kalibrasyon_yolu=args.model_dir / "kalibrasyon.json",
        cpu_only=args.cpu,
        fps=args.fps,
    )
    takipci = CokluTakipci(pencere=20)
    guvenlik = GuvenlikMotoru(fps=args.fps)

    kaynak: object = int(args.kaynak) if args.kaynak.isdigit() else args.kaynak
    cap = cv2.VideoCapture(kaynak)
    if not cap.isOpened():
        raise RuntimeError(f"Video kaynagi acilamadi: {args.kaynak}")

    yazici: Optional[cv2.VideoWriter] = None
    kare_no = 0
    while True:
        ok, kare = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        t_sn = kare_no / args.fps

        pozlar = poz_motor.tespit_et(kare)
        araclar = arac_motor.tespit_et(kare)
        y_izler, a_izler = takipci.guncelle(
            t_sn,
            kare_no,
            [(p.bbox, p.eklemler, p.eklem_guven) for p in pozlar],
            [(a.bbox, a.sinif_adi) for a in araclar],
        )

        # Mevcut iskeletleri ve arac kutularini ciz
        yaya_ong = {}
        for yid, iz in y_izler.items():
            iskelet_ciz(kare, iz.poz_tampon[-1], (255, 220, 120), kalinlik=2)
            if iz.hazir_mi:
                gel_poz, bel = ongorucu.ongor(iz.gecmis_dizi(), mod="hibrit", fps=args.fps)
                yaya_ong[yid] = (gel_poz, bel)
                # +1.0s yesil hayalet iskelet
                iskelet_ciz(kare, gel_poz[19], (60, 235, 80), kalinlik=2, yari_saydam=0.75)

        arac_fn = {}
        for aid, aiz in a_izler.items():
            x1, y1, x2, y2 = [int(round(v)) for v in aiz.son_bbox]
            cv2.rectangle(kare, (x1, y1), (x2, y2), (255, 160, 40), 2)
            arac_fn[aid] = aiz.gelecek_kutu
            (gx1, gy1, gx2, gy2), _ = aiz.gelecek_kutu(1.0)
            cv2.arrowedLine(
                kare,
                (int(0.5 * (x1 + x2)), y2),
                (int(0.5 * (gx1 + gx2)), int(gy2)),
                (0, 180, 255),
                2,
            )

        uyarilar = guvenlik.degerlendir(yaya_ong, arac_fn)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        hud_renk = (60, 235, 80)
        hud_metin = f"AzizVision | {1000.0 / max(dt_ms, 0.1):.1f} FPS | {ongorucu.aktif_saglayici} | GUVENLI"
        if uyarilar:
            u = uyarilar[0]
            hud_renk = (40, 40, 240) if u.seviye == "TEHLIKE" else (0, 180, 255)
            hud_metin = f"UYARI [{u.seviye}] TTC: {u.ttc_s:.2f}s (Yaya #{u.yaya_id} - Arac #{u.arac_id})"

        cv2.rectangle(kare, (0, 0), (kare.shape[1], 36), (18, 20, 26), -1)
        cv2.putText(kare, hud_metin, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_renk, 2, cv2.LINE_AA)

        if args.cikti is not None:
            if yazici is None:
                h, w = kare.shape[:2]
                yazici = cv2.VideoWriter(str(args.cikti), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
            yazici.write(kare)

        if not args.headless:
            cv2.imshow("AzizVision — Proaktif TTC", kare)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        kare_no += 1

    cap.release()
    if yazici is not None:
        yazici.release()
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
