"""Gercek video (JAAD val) uzerinde Singer Kalman parametre secimi + split-conformal q90 kalibrasyonu.

1) Singer parametreleri (alpha, sigma olcegi, R carpani) yalniz JAAD *val* hibrit N-MPJPE@1.0s'e gore
   kucuk bir izgarada secilir.
2) Secilen parametrelerle tam hibrit tahminin (kok dahil) govde-olcekli hatasinin ufuk basina
   conformal q90'i hesaplanir (alfa=0.10).
3) JAAD *test* uzerinde yalniz raporlama: kapsama orani (hata <= q90) ve hata.

Cikti: mevcut kalibrasyon.json'un guncellenmis kopyasi (diger anahtarlar korunur).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ongoru import PozOngorucu  # noqa: E402

UFUK = {"0.5": 9, "1.0": 19, "2.0": 39}


def hatalar(ong: PozOngorucu, poz: np.ndarray, T: int = 20) -> dict:
    out = {u: [] for u in UFUK}
    for w in poz:
        g, f = w[:T], w[T:]
        kok = 0.5 * (g[:, 11] + g[:, 12]); omuz = 0.5 * (g[:, 5] + g[:, 6])
        olcek = float(max(np.median(np.linalg.norm(omuz - kok, axis=-1)), 1e-6))
        pred, _ = ong.ongor(g, mod="hibrit", fps=20.0)
        for u, i in UFUK.items():
            out[u].append(float(np.linalg.norm(pred[i] - f[i], axis=-1).mean() / olcek))
    return {u: np.asarray(v) for u, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--val-ham", type=Path, required=True)
    ap.add_argument("--test-ham", type=Path, default=None)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--kalibrasyon", type=Path, required=True, help="Baslangic kalibrasyon.json")
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--izgara-pencere", type=int, default=1500)
    ap.add_argument("--alfa", type=float, default=0.10)
    args = ap.parse_args()

    val = np.load(args.val_ham)["poz"]
    rng = np.random.default_rng(0)
    alt = val[rng.permutation(len(val))[: args.izgara_pencere]]
    ong = PozOngorucu(onnx_yolu=args.onnx, kalibrasyon_yolu=args.kalibrasyon, cpu_only=True)
    taban = dict(ong.kalibrasyon)

    izgara = []
    for a, s, r in itertools.product([0.5, 1.0, 2.0, 4.0], [0.2, 0.4, 0.8], [1.0, 2.0, 4.0]):
        ong.kalibrasyon = {**taban, "singer_alpha_s_inv": a, "singer_sigma_olcek": s, "singer_r_carpan": r}
        e = float(hatalar(ong, alt)["1.0"].mean())
        izgara.append({"alpha": a, "sigma_olcek": s, "r_carpan": r, "val_1.0s": round(e, 5)})
        print(izgara[-1], flush=True)
    en_iyi = min(izgara, key=lambda d: d["val_1.0s"])
    varsayilan = next(d for d in izgara if (d["alpha"], d["sigma_olcek"], d["r_carpan"]) ==
                      (taban.get("singer_alpha_s_inv", 2.0), taban.get("singer_sigma_olcek", 0.4),
                       taban.get("singer_r_carpan", 2.0)))

    yeni = {**taban, "singer_alpha_s_inv": en_iyi["alpha"], "singer_sigma_olcek": en_iyi["sigma_olcek"],
            "singer_r_carpan": en_iyi["r_carpan"]}
    ong.kalibrasyon = yeni
    hv = hatalar(ong, val)
    q, med = {}, {}
    for u, arr in hv.items():
        n = len(arr)
        q[u] = round(float(np.quantile(arr, min(1.0, np.ceil((n + 1) * (1 - args.alfa)) / n))), 5)
        med[u] = round(float(np.median(arr)), 5)
    # Not: guvenlik motorunun catisma yaricapi `q90_govde_olcek` (lokal poz, CMU val) ile kalir;
    # kok dahil gercek-video q90'i yaricapa konursa sentetik TTC F1 0.916 -> 0.898 dusuyor (fazla FP).
    # Gercek-video kapsamasi bu yuzden ayri anahtarda raporlanir.
    yeni.update({
        "gercek_video_kalibrasyonu": {
            "yontem": "split_conformal_q90",
            "alfa": args.alfa,
            "val_kaynak": "JAAD val (gercek video, YOLOX-s-pose sozde etiket, kok dahil tam hibrit hata)",
            "val_ornek_sayisi": int(len(val)),
            "q90_govde_olcek": q,
            "medyan_hata_govde_olcek": med,
        },
        "singer_izgara": {"secilen": en_iyi, "onceki_varsayilan": varsayilan, "aday_sayisi": len(izgara)},
    })
    if args.test_ham and args.test_ham.is_file():
        ht = hatalar(ong, np.load(args.test_ham)["poz"])
        yeni["test_raporu"] = {
            "kaynak": "JAAD test (yalniz raporlama, secimde kullanilmadi)",
            "pencere": int(len(ht["1.0"])),
            "ortalama": {u: round(float(v.mean()), 5) for u, v in ht.items()},
            "q90_kapsama": {u: round(float((ht[u] <= q[u]).mean()), 4) for u in UFUK},
        }
    args.cikti.write_text(json.dumps(yeni, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: yeni[k] for k in ("q90_govde_olcek", "singer_izgara", "test_raporu") if k in yeni},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
