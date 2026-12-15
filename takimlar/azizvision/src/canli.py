"""AzizVision canli kamera / video / test-seti uygulamasi: yesil hayalet iskelet + TTC HUD + web panel.

Kullanim:
    python3 src/canli.py --kaynak 0 --model-dir model --web-port 8080
    python3 src/canli.py --kaynak sokak.mp4 --model-dir model --cikti demo_out.mp4 --headless
    python3 src/canli.py --test-seti test-seti --model-dir model --web-port 8080 --dongu
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from arac_motoru import AracMotoru
from guvenlik import GuvenlikMotoru
from ongoru import COCO_KEMIKLER, PozOngorucu
from poz_motoru import PozMotoru
from takipci import CokluTakipci
from web_panel import WebPanelSunucu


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


def _kutu_eklemlerden(eklemler: np.ndarray) -> np.ndarray:
    xs = eklemler[:, 0]
    ys = eklemler[:, 1]
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def _test_seti_akisi(
    test_seti: Path,
    dongu: bool = False,
) -> Iterator[Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray, np.ndarray]], List[Tuple[np.ndarray, str]], str, bool]]:
    """test-seti/diziler/dizi_* karelerini ve etiketlerini sirali olarak uretir."""
    dizi_klasorleri = sorted((test_seti / "diziler").glob("dizi_*"))
    if not dizi_klasorleri:
        raise FileNotFoundError(f"{test_seti}/diziler altinda dizi_* klasoru bulunamadi")

    while True:
        for d_dir in dizi_klasorleri:
            veri = json.loads((d_dir / "etiketler.json").read_text(encoding="utf-8"))
            senaryo = str(veri.get("senaryo", d_dir.name))
            for idx, k in enumerate(veri.get("kareler", [])):
                img_path = d_dir / str(k["dosya"])
                kare = cv2.imread(str(img_path))
                if kare is None:
                    continue
                poz_list = []
                for y in k.get("yayalar", []):
                    ek = np.asarray(y["eklemler"], dtype=np.float32)
                    guven = np.ones((ek.shape[0],), dtype=np.float32)
                    poz_list.append((_kutu_eklemlerden(ek), ek, guven))
                arac_list = []
                for a in k.get("araclar", []):
                    arac_list.append((np.asarray(a["bbox"], dtype=np.float32), str(a.get("sinif", "car"))))
                yield kare, poz_list, arac_list, f"{d_dir.name} ({senaryo})", idx == 0
        if not dongu:
            break


def _hud_ve_panel_isle(
    kare: np.ndarray,
    kare_no: int,
    t_sn: float,
    poz_list: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    arac_list: List[Tuple[np.ndarray, str]],
    takipci: CokluTakipci,
    ongorucu: PozOngorucu,
    guvenlik: GuvenlikMotoru,
    fps: float,
    kaynak_etiketi: str,
    t0: float,
) -> Tuple[np.ndarray, Dict[str, object]]:
    y_izler, a_izler = takipci.guncelle(t_sn, kare_no, poz_list, arac_list)

    yaya_ong = {}
    aktif_yaya = 0
    dt_kare = 1.0 / max(fps, 1.0)
    ufuk_1s_idx = min(max(int(round(fps)) - 1, 1), ongorucu.N - 1)
    for yid, iz in y_izler.items():
        if iz.son_gorulme != kare_no:
            continue
        aktif_yaya += 1
        mevcut_poz = iz.poz_tampon[-1]
        # Mevcut iskelet (ince, yari saydam — goruntuyu bogmasin)
        iskelet_ciz(kare, mevcut_poz, (220, 210, 160), kalinlik=1, yari_saydam=0.55)
        if len(iz.poz_tampon) >= 5:
            gecmis = iz.gecmis_dizi() if iz.hazir_mi else iz.gecmis_dizi_doldur()
            gel_poz, bel = ongorucu.ongor(gecmis, mod="hibrit", fps=fps)
            # Kisa gecmiste (5..19 kare) canli Singer Kalman hizini koru
            if not iz.hazir_mi:
                kok_son = 0.5 * (mevcut_poz[11] + mevcut_poz[12])
                for j in range(ongorucu.N):
                    (rx, ry), _ = iz.kok_filtre.ongor((j + 1) * dt_kare)
                    gel_kok = 0.5 * (gel_poz[j, 11] + gel_poz[j, 12])
                    gel_poz[j] = gel_poz[j] + (np.array([rx, ry], dtype=np.float32) - gel_kok)
            yaya_ong[yid] = (gel_poz, bel)

            # Yesil gelecek yorunge cizgisi + ok (bulunacagi yere dogru)
            ayak_mevcut = 0.5 * (mevcut_poz[15] + mevcut_poz[16])
            yorunge_noktalar = [ayak_mevcut]
            for j in range(0, ufuk_1s_idx + 1, max(1, ufuk_1s_idx // 5)):
                yorunge_noktalar.append(0.5 * (gel_poz[j, 15] + gel_poz[j, 16]))
            yorunge_noktalar.append(0.5 * (gel_poz[ufuk_1s_idx, 15] + gel_poz[ufuk_1s_idx, 16]))
            pts_poly = np.round(np.asarray(yorunge_noktalar, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(kare, [pts_poly], False, (50, 255, 80), 3, cv2.LINE_AA)
            p_bas = tuple(pts_poly[-2, 0].tolist())
            p_son = tuple(pts_poly[-1, 0].tolist())
            cv2.arrowedLine(kare, p_bas, p_son, (50, 255, 80), 3, cv2.LINE_AA, tipLength=0.35)
            cv2.circle(kare, p_son, 6, (50, 255, 80), -1, cv2.LINE_AA)

            # +1.0s yesil hayalet iskelet (bulunacagi yerde)
            iskelet_ciz(kare, gel_poz[ufuk_1s_idx], (50, 255, 80), kalinlik=2, yari_saydam=0.9)

    arac_fn = {}
    aktif_arac = 0
    for aid, aiz in a_izler.items():
        if aiz.son_gorulme != kare_no:
            continue
        aktif_arac += 1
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
    anlik_fps = 1000.0 / max(dt_ms, 0.1)
    durum_etiket = "GUVENLI"
    hud_renk = (60, 235, 80)
    hud_metin = f"AzizVision | {anlik_fps:.1f} FPS | {ongorucu.aktif_saglayici} | GUVENLI"
    ttc_en_yakin: Optional[float] = None

    if uyarilar:
        u = uyarilar[0]
        durum_etiket = u.seviye
        ttc_en_yakin = float(u.ttc_s)
        hud_renk = (40, 40, 240) if u.seviye == "TEHLIKE" else (0, 180, 255)
        hud_metin = f"UYARI [{u.seviye}] TTC: {u.ttc_s:.2f}s (Yaya #{u.yaya_id} - Arac #{u.arac_id})"

    cv2.rectangle(kare, (0, 0), (kare.shape[1], 36), (18, 20, 26), -1)
    cv2.putText(kare, hud_metin, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_renk, 2, cv2.LINE_AA)

    durum = {
        "durum": durum_etiket,
        "fps": round(anlik_fps, 2),
        "gecikme_ms": round(dt_ms, 2),
        "saglayici": ongorucu.aktif_saglayici,
        "kare_no": kare_no,
        "yaya_sayisi": aktif_yaya,
        "arac_sayisi": aktif_arac,
        "ttc_s": round(ttc_en_yakin, 3) if ttc_en_yakin is not None else None,
        "uyarilar": [
            {
                "seviye": u.seviye,
                "ttc_s": round(float(u.ttc_s), 3),
                "yaya_id": int(u.yaya_id),
                "arac_id": int(u.arac_id),
            }
            for u in uyarilar[:5]
        ],
        "kaynak": kaynak_etiketi,
    }
    return kare, durum


def main() -> None:
    ap = argparse.ArgumentParser(description="AzizVision canli sokak TTC uyari sistemi")
    ap.add_argument("--kaynak", default="0", help="Kamera indeksi (0) veya video yolu")
    ap.add_argument("--test-seti", type=Path, default=None, help="Opsiyonel test-seti/ dizini (kamerasiz demo)")
    ap.add_argument("--dongu", action="store_true", help="--test-seti modunda surekli basa sar")
    ap.add_argument("--model-dir", type=Path, default=Path("model"))
    ap.add_argument("--cikti", type=Path, default=None, help="Opsiyonel kayit video yolu")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--web-port", type=int, default=0, help="Canli MJPEG web panel portu (orn. 8080; 0=kapali)")
    ap.add_argument("--web-host", default="0.0.0.0", help="Web panel dinleme adresi (varsayilan: 0.0.0.0)")
    ap.add_argument("--yukleme-dir", type=Path, default=None, help="Opsiyonel web panelinden video yukleme dizini")
    args = ap.parse_args()

    headless = args.headless or args.web_port > 0

    ongorucu = PozOngorucu(
        onnx_yolu=args.model_dir / "simlpe_2d.onnx",
        tidl_dizin=args.model_dir / "simlpe_2d_tidl",
        kalibrasyon_yolu=args.model_dir / "kalibrasyon.json",
        cpu_only=args.cpu,
        fps=args.fps,
    )
    takipci = CokluTakipci(pencere=20)
    guvenlik = GuvenlikMotoru(fps=args.fps)

    panel: Optional[WebPanelSunucu] = None
    if args.web_port > 0:
        panel = WebPanelSunucu(host=args.web_host, port=args.web_port, yukleme_dizini=args.yukleme_dir)
        panel.baslat()
        print(
            f"[AzizVision] Web paneli acik: http://{args.web_host}:{panel.gercek_port}/ "
            f"(akış: /stream.mjpg, telemetri: /api/durum)",
            flush=True,
        )

    yazici: Optional[cv2.VideoWriter] = None
    kare_no = 0
    hedef_sure = 1.0 / max(args.fps, 1.0)

    try:
        if args.test_seti is not None:
            for kare, poz_list, arac_list, kaynak_etiketi, yeni_dizi in _test_seti_akisi(
                args.test_seti, dongu=args.dongu
            ):
                if yeni_dizi:
                    takipci = CokluTakipci(pencere=20)
                    kare_no = 0
                t0 = time.perf_counter()
                kare, durum = _hud_ve_panel_isle(
                    kare,
                    kare_no,
                    kare_no / args.fps,
                    poz_list,
                    arac_list,
                    takipci,
                    ongorucu,
                    guvenlik,
                    args.fps,
                    kaynak_etiketi,
                    t0,
                )
                if panel is not None:
                    panel.guncelle(kare, durum)
                if args.cikti is not None:
                    if yazici is None:
                        h, w = kare.shape[:2]
                        yazici = cv2.VideoWriter(str(args.cikti), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                    yazici.write(kare)
                if not headless:
                    cv2.imshow("AzizVision — Proaktif TTC", kare)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
                if panel is not None:
                    kalan = hedef_sure - (time.perf_counter() - t0)
                    if kalan > 0:
                        time.sleep(kalan)
                kare_no += 1
        else:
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
            kaynak: object = int(args.kaynak) if args.kaynak.isdigit() else args.kaynak
            aktif_kaynak_adi = Path(args.kaynak).name if not isinstance(kaynak, int) else f"kamera:{kaynak}"
            cap = cv2.VideoCapture(kaynak)
            if not cap.isOpened():
                raise RuntimeError(f"Video kaynagi acilamadi: {args.kaynak}")
            try:
                while True:
                    if panel is not None:
                        yeni_vid = panel.bekleyen_video_al()
                        if yeni_vid is not None:
                            yeni_cap = cv2.VideoCapture(str(yeni_vid))
                            if yeni_cap.isOpened():
                                cap.release()
                                cap = yeni_cap
                                kaynak = str(yeni_vid)
                                aktif_kaynak_adi = yeni_vid.name
                                takipci = CokluTakipci(pencere=20)
                                kare_no = 0
                    ok, kare = cap.read()
                    if not ok:
                        if args.dongu and not isinstance(kaynak, int):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            takipci = CokluTakipci(pencere=20)
                            kare_no = 0
                            continue
                        break
                    t0 = time.perf_counter()
                    pozlar = poz_motor.tespit_et(kare)
                    araclar = arac_motor.tespit_et(kare)
                    kare, durum = _hud_ve_panel_isle(
                        kare,
                        kare_no,
                        kare_no / args.fps,
                        [(p.bbox, p.eklemler, p.eklem_guven) for p in pozlar],
                        [(a.bbox, a.sinif_adi) for a in araclar],
                        takipci,
                        ongorucu,
                        guvenlik,
                        args.fps,
                        aktif_kaynak_adi,
                        t0,
                    )
                    if panel is not None:
                        panel.guncelle(kare, durum)
                    if args.cikti is not None:
                        if yazici is None:
                            h, w = kare.shape[:2]
                            yazici = cv2.VideoWriter(str(args.cikti), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                        yazici.write(kare)
                    if not headless:
                        cv2.imshow("AzizVision — Proaktif TTC", kare)
                        if cv2.waitKey(1) & 0xFF == 27:
                            break
                    kare_no += 1
            finally:
                cap.release()
    except KeyboardInterrupt:
        pass
    finally:
        if panel is not None:
            panel.durdur()
        if yazici is not None:
            yazici.release()
        if not headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
