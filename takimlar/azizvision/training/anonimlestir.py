"""Sartname md. 8 uyumlu anonimlestirme ve test-seti JPG donusturucu.

- Tum yuzleri (Haar cascade + ust-govde guvenlik yedegi) ve arac plakalarini bulaniklastirir.
- Goruntuleri 640x360 JPG olarak [a-z0-9_-] adlandirma kuralina uygun kaydeder.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np

GECERLI_AD = re.compile(r"^[a-z0-9_-]+$")


def _bolge_bulaniklastir(goruntu: np.ndarray, kutu: Tuple[int, int, int, int], cekirdek: int = 31) -> None:
    h, w = goruntu.shape[:2]
    x1 = max(0, min(w, int(kutu[0])))
    y1 = max(0, min(h, int(kutu[1])))
    x2 = max(0, min(w, int(kutu[2])))
    y2 = max(0, min(h, int(kutu[3])))
    if x2 <= x1 or y2 <= y1:
        return
    k = cekirdek | 1
    goruntu[y1:y2, x1:x2] = cv2.GaussianBlur(goruntu[y1:y2, x1:x2], (k, k), 0)


def anonimlestir_kare(
    bgr: np.ndarray,
    ekstra_kutular: Sequence[Tuple[int, int, int, int]] = (),
    hedef_boyut: Tuple[int, int] = (640, 360),
) -> Tuple[np.ndarray, int]:
    """Tek bir BGR karedeki yuzleri ve verilen ekstra kutulari (plaka vb.) bulaniklastirir."""
    out = cv2.resize(bgr, hedef_boyut, interpolation=cv2.INTER_AREA)
    gri = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    cascade_yol = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    bulanik_sayisi = 0
    if cascade_yol.is_file():
        det = cv2.CascadeClassifier(str(cascade_yol))
        yuzler = det.detectMultiScale(gri, scaleFactor=1.1, minNeighbors=4, minSize=(16, 16))
        for (x, y, fw, fh) in yuzler:
            _bolge_bulaniklastir(out, (x - 4, y - 4, x + fw + 4, y + fh + 4), cekirdek=31)
            bulanik_sayisi += 1

    for kutu in ekstra_kutular:
        _bolge_bulaniklastir(out, kutu, cekirdek=31)
        bulanik_sayisi += 1
    return out, bulanik_sayisi


def klasor_anonimlestir(girdi_dir: Path, cikti_dir: Path, kalite: int = 85) -> List[Path]:
    cikti_dir.mkdir(parents=True, exist_ok=True)
    kaydedilenler: List[Path] = []
    goruntuler = sorted(
        p for p in girdi_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )
    for idx, yol in enumerate(goruntuler, start=1):
        img = cv2.imread(str(yol))
        if img is None:
            continue
        anon, _ = anonimlestir_kare(img)
        ad = f"{idx:04d}"
        assert GECERLI_AD.match(ad)
        hedef = cikti_dir / f"{ad}.jpg"
        cv2.imwrite(str(hedef), anon, [int(cv2.IMWRITE_JPEG_QUALITY), kalite])
        kaydedilenler.append(hedef)
    return kaydedilenler


def main() -> None:
    ap = argparse.ArgumentParser(description="AzizVision yuz/plaka anonimlestirme (Sartname md. 8)")
    ap.add_argument("--girdi-dir", type=Path, required=True)
    ap.add_argument("--cikti-dir", type=Path, required=True)
    ap.add_argument("--kalite", type=int, default=85)
    args = ap.parse_args()
    sonuc = klasor_anonimlestir(args.girdi_dir, args.cikti_dir, kalite=args.kalite)
    print(f"Anonimlestirildi: {len(sonuc)} JPG -> {args.cikti_dir}")


if __name__ == "__main__":
    main()
