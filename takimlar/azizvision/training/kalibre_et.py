"""Dogrulama seti uzerinde conformal q90(h) belirsizlik kalibrasyonu.

Cikti: takimlar/azizvision/model/kalibrasyon.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import numpy as np
import onnxruntime as ort

from egit_ongorucu import parcalari_yukle
from veri_hazirla import dct_matrisi


def kalibre_et(
    onnx_yolu: Path,
    veri_dir: Path,
    cikti_yolu: Path,
    alfa: float = 0.10,
    max_val: int = 0,
) -> Dict[str, object]:
    X_va, Y_va = parcalari_yukle(veri_dir, "val", max_ornek=max_val)
    sess = ort.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    C_gel = dct_matrisi(M=60, K=24)[:, 20:]  # (24, 40)
    indeksler = {"0.5": 9, "1.0": 19, "2.0": 39}
    hatalar = {k: [] for k in indeksler}

    # ONNX statik batch=1 icin tek tek veya dilimli cikarim
    n_ornek = len(X_va)
    for i in range(n_ornek):
        x_i = X_va[i : i + 1]
        y_i = Y_va[i : i + 1]
        y_hat = sess.run(None, {in_name: x_i})[0]

        pred_poz = ((x_i[0, :, 0, :] + y_hat[0, :, 0, :]) @ C_gel).T.reshape(40, 17, 2)
        gt_poz = ((x_i[0, :, 0, :] + y_i[0, :, 0, :]) @ C_gel).T.reshape(40, 17, 2)

        for ufuk, idx in indeksler.items():
            # Her karede ortalama eklem hatasi (govde-olcekli N-MPJPE)
            e = float(np.linalg.norm(pred_poz[idx] - gt_poz[idx], axis=-1).mean())
            hatalar[ufuk].append(e)

    q_degerler = {}
    medyan_degerler = {}
    for ufuk, liste in hatalar.items():
        arr = np.asarray(liste, dtype=np.float64)
        n = len(arr)
        q_seviye = min(1.0, np.ceil((n + 1) * (1.0 - alfa)) / max(n, 1))
        q_degerler[ufuk] = round(float(np.quantile(arr, q_seviye)), 5)
        medyan_degerler[ufuk] = round(float(np.median(arr)), 5)

    sonuc = {
        "yontem": "split_conformal_q90",
        "alfa": alfa,
        "val_ornek_sayisi": int(n_ornek),
        "q90_govde_olcek": q_degerler,
        "medyan_hata_govde_olcek": medyan_degerler,
        "kp_guven_esigi": 0.30,
        "singer_alpha_s_inv": 2.0,
        "ttc_uyari_esigi_s": 2.0,
        "ttc_kritik_esigi_s": 1.0,
    }
    cikti_yolu.parent.mkdir(parents=True, exist_ok=True)
    cikti_yolu.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False), encoding="utf-8")
    return sonuc


def main() -> None:
    ap = argparse.ArgumentParser(description="Conformal q90 belirsizlik kalibrasyonu")
    ap.add_argument("--onnx", type=Path, default=Path("takimlar/azizvision/model/simlpe_2d.onnx"))
    ap.add_argument("--veri-dir", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, default=Path("takimlar/azizvision/model/kalibrasyon.json"))
    ap.add_argument("--max-val", type=int, default=5000)
    args = ap.parse_args()

    sonuc = kalibre_et(args.onnx, args.veri_dir, args.cikti, max_val=args.max_val)
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
