"""Sifir kisisel veri iceren, fiziksel olarak tutarli 5 sahneli baslangic test-seti uretici.

Sartname md. 8 uyumlu (gercek kisi/plaka yok) 5 senaryo x 80 kare = 400 kare (640x360 JPG)
ve birebir AGENTS.md semasina uygun meta.json + diziler/dizi_001..005/etiketler.json uretir.
Gercek yetiskin gonullu saha cekimi yapildiginda ayni semayla yerine konulabilir.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


KEMIKLER = (
    (11, 12), (5, 6), (11, 5), (12, 6),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
)

# Serit poligonu: y in [210, 325], x in [40, 600]
SERIT_POLIGON = [(40.0, 210.0), (600.0, 210.0), (600.0, 325.0), (40.0, 325.0)]


def _yuruyus_iskeleti(
    kok_x: float, kok_y: float, faz: float, olcek: float = 34.0, yon_x: float = 1.0
) -> np.ndarray:
    """Anatomik olarak sabit kemik uzunluklu 17-eklem COCO 2B yaya iskeleti uretir."""
    p = np.zeros((17, 2), dtype=np.float32)
    # Kalca (11, 12)
    p[11] = [kok_x - 0.18 * olcek, kok_y]
    p[12] = [kok_x + 0.18 * olcek, kok_y]
    # Omuz (5, 6)
    p[5] = [kok_x - 0.24 * olcek, kok_y - 1.00 * olcek]
    p[6] = [kok_x + 0.24 * olcek, kok_y - 1.00 * olcek]
    # Bas (0..4)
    p[0] = [kok_x + 0.06 * yon_x * olcek, kok_y - 1.38 * olcek]
    p[1] = [p[0, 0] - 0.06 * olcek, p[0, 1] - 0.04 * olcek]
    p[2] = [p[0, 0] + 0.06 * olcek, p[0, 1] - 0.04 * olcek]
    p[3] = [p[0, 0] - 0.11 * olcek, p[0, 1]]
    p[4] = [p[0, 0] + 0.11 * olcek, p[0, 1]]

    # Kol salinimi (sabit kemik uzunlugu: ust kol 0.50, on kol 0.46)
    kol_a = 0.45 * math.sin(faz)
    for omuz_i, dirsek_i, bilek_i, isaret in ((5, 7, 9, 1.0), (6, 8, 10, -1.0)):
        aci = isaret * kol_a
        p[dirsek_i] = p[omuz_i] + np.array([math.sin(aci), math.cos(aci)]) * (0.50 * olcek)
        aci2 = aci + 0.22 * yon_x
        p[bilek_i] = p[dirsek_i] + np.array([math.sin(aci2), math.cos(aci2)]) * (0.46 * olcek)

    # Bacak salinimi (sabit kemik uzunlugu: uyluk 0.62, kaval 0.60)
    bacak_a = 0.50 * math.sin(faz)
    for kalca_i, diz_i, ayak_i, isaret in ((11, 13, 15, -1.0), (12, 14, 16, 1.0)):
        aci = isaret * bacak_a
        p[diz_i] = p[kalca_i] + np.array([math.sin(aci), math.cos(aci)]) * (0.62 * olcek)
        aci2 = aci - 0.18 * max(0.0, isaret * math.sin(faz))
        p[ayak_i] = p[diz_i] + np.array([math.sin(aci2), math.cos(aci2)]) * (0.60 * olcek)

    return p


def _sahne_ciz(yayalar: List[Dict[str, object]], araclar: List[Dict[str, object]], baslik: str) -> np.ndarray:
    img = np.full((360, 640, 3), (34, 38, 46), dtype=np.uint8)
    # Kaldirim ve yol
    cv2.rectangle(img, (0, 0), (640, 210), (54, 58, 66), -1)
    cv2.rectangle(img, (0, 210), (640, 325), (28, 30, 36), -1)
    cv2.line(img, (0, 210), (640, 210), (180, 185, 195), 2)
    # Yaya gecidi cizgileri
    for yy in range(220, 320, 18):
        cv2.rectangle(img, (265, yy), (375, yy + 9), (210, 215, 220), -1)
    # Araclar
    for a in araclar:
        x1, y1, x2, y2 = [int(round(v)) for v in a["bbox"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), (55, 135, 235), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (160, 210, 255), 2)
    # Yayalar
    for y in yayalar:
        pts = np.asarray(y["eklemler"], dtype=np.float32)
        for u, v in KEMIKLER:
            cv2.line(
                img,
                (int(round(pts[u, 0])), int(round(pts[u, 1]))),
                (int(round(pts[v, 0])), int(round(pts[v, 1]))),
                (235, 240, 250),
                2,
                cv2.LINE_AA,
            )
        for px, py in pts:
            cv2.circle(img, (int(round(px)), int(round(py))), 3, (90, 220, 250), -1)
    cv2.putText(img, baslik, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 200, 215), 1, cv2.LINE_AA)
    return img


def _senaryo_uret(senaryo_id: int, F: int = 80, fps: float = 20.0) -> Tuple[str, List[Dict[str, object]]]:
    kareler: List[Dict[str, object]] = []
    adlar = {
        1: "dizi_001_kaldirim_durma",
        2: "dizi_002_yola_adim_ttc",
        3: "dizi_003_ani_donus_ttc",
        4: "dizi_004_hizli_gecis",
        5: "dizi_005_coklu_yaya",
    }
    for k in range(F):
        t = k / fps
        yayalar = []
        araclar = []
        ttc_olayi = False
        gercek_ttc = 0.0

        if senaryo_id == 1:
            # Guvenli: kaldirimda yuruyup duruyor, arac asagida geciyor (seride inmiyor)
            x = 180.0 + min(t, 2.0) * 45.0
            y = 148.0
            faz = min(t, 2.0) * 5.0
            yayalar.append({"id": 1, "eklemler": _yuruyus_iskeleti(x, y, faz).tolist()})
            ax = 540.0 - t * 110.0
            araclar.append({"id": 1, "sinif": "car", "bbox": [ax - 45.0, 235.0, ax + 45.0, 295.0]})

        elif senaryo_id == 2:
            # Tehlike: yaya kaldirimdan seride iniyor, arac sagdan yaklasiyor (t=2.5s civari kesisim)
            x = 315.0 + t * 5.0
            y = 152.0 + t * 34.0  # ayaklar y+42 -> t=1.5'te seritte, t=2.5'te aracla kesisir
            yayalar.append({"id": 1, "eklemler": _yuruyus_iskeleti(x, y, t * 6.0).tolist()})
            ax = 590.0 - t * 105.0
            araclar.append({"id": 1, "sinif": "car", "bbox": [ax - 45.0, 240.0, ax + 45.0, 300.0]})
            if 0.9 <= t <= 2.7:
                ttc_olayi = True
                gercek_ttc = max(0.2, 2.7 - t)

        elif senaryo_id == 3:
            # Ani yon degisimi: once paralel yurur, t=1.2s sonra seride doner
            if t < 1.2:
                x = 240.0 + t * 48.0
                y = 158.0
            else:
                dt2 = t - 1.2
                x = 297.6 + dt2 * 10.0
                y = 158.0 + dt2 * 40.0
            yayalar.append({"id": 1, "eklemler": _yuruyus_iskeleti(x, y, t * 6.2).tolist()})
            ax = 580.0 - t * 95.0
            araclar.append({"id": 1, "sinif": "car", "bbox": [ax - 44.0, 240.0, ax + 44.0, 298.0]})
            if 1.4 <= t <= 3.0:
                ttc_olayi = True
                gercek_ttc = max(0.2, 3.0 - t)

        elif senaryo_id == 4:
            # Hizlanan yaya gecidi gecisi
            x = 320.0
            y = 148.0 + 18.0 * t + 7.5 * (t ** 2)
            yayalar.append({"id": 1, "eklemler": _yuruyus_iskeleti(x, y, t * 7.2).tolist()})
            ax = 570.0 - t * 100.0
            araclar.append({"id": 1, "sinif": "car", "bbox": [ax - 46.0, 245.0, ax + 46.0, 305.0]})
            if 1.0 <= t <= 2.6:
                ttc_olayi = True
                gercek_ttc = max(0.2, 2.6 - t)

        else:
            # Coklu yaya: yaya 1 kaldirimda guvenli, yaya 2 seride adim atiyor
            yayalar.append({"id": 1, "eklemler": _yuruyus_iskeleti(140.0 + t * 25.0, 145.0, t * 4.5).tolist()})
            yayalar.append({"id": 2, "eklemler": _yuruyus_iskeleti(335.0, 155.0 + t * 32.0, t * 6.0).tolist()})
            ax = 595.0 - t * 100.0
            araclar.append({"id": 1, "sinif": "car", "bbox": [ax - 45.0, 240.0, ax + 45.0, 300.0]})
            if 1.0 <= t <= 2.7:
                ttc_olayi = True
                gercek_ttc = max(0.2, 2.7 - t)

        kareler.append(
            {
                "kare": k + 1,
                "dosya": f"{k + 1:04d}.jpg",
                "t": round(t, 4),
                "yayalar": yayalar,
                "araclar": araclar,
                "ttc_olayi": ttc_olayi,
                "gercek_ttc_s": round(gercek_ttc, 3),
            }
        )
    return adlar[senaryo_id], kareler


def uret(hedef_dir: Path, kare_sayisi: int = 80) -> None:
    hedef_dir.mkdir(parents=True, exist_ok=True)
    diziler_dir = hedef_dir / "diziler"
    diziler_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "ad": "AzizVision Kontrollu Sokak/Yaya Gecidi Test Seti (Sentetik Baslangic)",
        "fps": 20.0,
        "ufuklar_s": [0.5, 1.0, 2.0],
        "serit_poligonlari": [SERIT_POLIGON],
        "dizi_sayisi": 5,
        "toplam_kare": 5 * kare_sayisi,
        "gizlilik": "Sifir kisisel veri — tamamen sentetik geometrik sahneler; gercek yetiskin gonullu saha cekimi ile ayni semada degistirilebilir.",
    }
    (hedef_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    for sid in range(1, 6):
        ad, kareler = _senaryo_uret(sid, F=kare_sayisi)
        d_dir = diziler_dir / f"dizi_{sid:03d}"
        d_dir.mkdir(parents=True, exist_ok=True)
        for k in kareler:
            img = _sahne_ciz(k["yayalar"], k["araclar"], f"{ad} | k={k['kare']:04d}")
            cv2.imwrite(str(d_dir / k["dosya"]), img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        (d_dir / "etiketler.json").write_text(
            json.dumps({"senaryo": ad, "serit_poligonlari": [SERIT_POLIGON], "kareler": kareler}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    uret(Path("takimlar/azizvision/test-seti"))
    print("test-seti/ uretildi (5 dizi x 80 kare = 400 JPG)")
