"""Hibrit ongorucuyu JAAD gercek-video ham pencerelerinde (kok dahil, piksel uzayi) degerlendirir.

Kalibrasyon ve model secimi yalniz `val` bolumunde yapilir; `test` bolumu yalniz son rapor icindir.

Kullanim:
    python training/gercek_dogrula.py --ham jaad_val_ham.npz --model-dir model [--yalniz-sabit]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ongoru import PozOngorucu  # noqa: E402

UFUK = {"0.5s": 9, "1.0s": 19, "2.0s": 39}
MODLAR = ("zero_vel", "kalman", "ml_only", "hibrit")


def degerlendir(ongorucu: PozOngorucu, poz: np.ndarray, T: int = 20, modlar=MODLAR) -> dict:
    sonuc = {m: {u: [] for u in UFUK} for m in modlar}
    for w in poz:
        gecmis, gelecek = w[:T], w[T:]
        kok = 0.5 * (gecmis[:, 11] + gecmis[:, 12])
        omuz = 0.5 * (gecmis[:, 5] + gecmis[:, 6])
        olcek = float(max(np.median(np.linalg.norm(omuz - kok, axis=-1)), 1e-6))
        for m in modlar:
            pred, _ = ongorucu.ongor(gecmis, mod=m, fps=20.0)
            for u, i in UFUK.items():
                sonuc[m][u].append(float(np.linalg.norm(pred[i] - gelecek[i], axis=-1).mean() / olcek))
    return {m: {u: round(float(np.mean(v)), 5) for u, v in d.items()} for m, d in sonuc.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ham", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, default=Path("model"))
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--kalibrasyon", type=Path, default=None)
    ap.add_argument("--yalniz-sabit", action="store_true")
    ap.add_argument("--max-pencere", type=int, default=0)
    args = ap.parse_args()

    d = np.load(args.ham)
    poz = d["poz"]
    if args.yalniz_sabit:
        poz = poz[d["sabit_kamera"] == 1]
    if args.max_pencere:
        poz = poz[np.random.default_rng(0).permutation(len(poz))[: args.max_pencere]]
    ong = PozOngorucu(
        onnx_yolu=args.onnx or args.model_dir / "simlpe_2d.onnx",
        kalibrasyon_yolu=args.kalibrasyon or args.model_dir / "kalibrasyon.json",
        cpu_only=True,
    )
    s = degerlendir(ong, poz)
    print(json.dumps({"pencere": int(len(poz)), **s}))


if __name__ == "__main__":
    main()
