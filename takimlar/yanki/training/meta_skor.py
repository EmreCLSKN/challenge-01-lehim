"""Modelin skor ayarlarını yedek alarak günceller; ONNX çalıştırmaz."""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def guncelle(model, yontem, esik, esik_hassas=0.809):
    if yontem not in ("max", "toplam"):
        raise ValueError("yöntem max veya toplam olmalı")
    if not all(math.isfinite(e) and 0 <= e <= 1 for e in (esik, esik_hassas)):
        raise ValueError("eşikler [0, 1] aralığında ve sonlu olmalı")
    if yontem == "toplam" and esik_hassas > esik:
        raise ValueError("hassas eşik normal eşikten büyük olamaz")
    yol = Path(model) / "meta.json"
    ham = yol.read_bytes()
    meta = json.loads(ham)
    if yontem == "toplam" and meta.get("tur", "sinif") != "sinif":
        raise ValueError("toplam skoru yalnız softmax sınıflandırıcı içindir")
    meta["skor_yontemi"] = yontem
    if yontem == "toplam":
        meta.update(esik_toplam=esik, esik_toplam_hassas=esik_hassas)
    else:
        meta["esik"] = esik
    yedek = yol.with_name("meta.json." + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".bak")
    with yedek.open("xb") as f:
        f.write(ham)
    gecici = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=yol.parent,
                                         prefix=".meta-", suffix=".tmp", delete=False) as f:
            gecici = Path(f.name)
            json.dump(meta, f, ensure_ascii=False, indent=1, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        gecici.replace(yol)
    finally:
        if gecici is not None and gecici.exists():
            gecici.unlink()
    return yedek


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--yontem", required=True, choices=["max", "toplam"])
    ap.add_argument("--esik", required=True, type=float)
    ap.add_argument("--esik-hassas", type=float, default=0.809)
    a = ap.parse_args()
    try:
        yedek = guncelle(a.model, a.yontem, a.esik, a.esik_hassas)
    except (ValueError, OSError) as hata:
        ap.error(str(hata))
    print(f"Güncellendi: {a.model / 'meta.json'}; yedek: {yedek}")


if __name__ == "__main__":
    main()
