#!/usr/bin/env python3
"""Eğitilmiş ağırlıkları TIDL dostu ONNX'e çevirir (opset 11, sabit 1x3x288x512, 0-255 RGB girdi).

    python onnx_aktar.py --agirlik en_iyi.pt --cikti ../model
Çıktı: model/wasteye_seg.onnx + model/model_bilgisi.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from model_tanimi import GIRIS_G, GIRIS_Y, SINIFLAR, WasteyeSeg, normalizasyonu_katla


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agirlik", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--ad", default="wasteye_seg.onnx")
    a = ap.parse_args()
    a.cikti.mkdir(parents=True, exist_ok=True)
    model = WasteyeSeg(onegitimli=False)
    model.load_state_dict(torch.load(a.agirlik, map_location="cpu"))
    model.eval()
    ornek = torch.rand(1, 3, GIRIS_Y, GIRIS_G) * 255
    with torch.no_grad():
        ref = model(ornek).numpy()
    model = normalizasyonu_katla(model).eval()
    yol = a.cikti / a.ad
    torch.onnx.export(model, ornek, str(yol), opset_version=11, input_names=["girdi"], output_names=["logit"],
                      do_constant_folding=True, dynamo=False)
    m = onnx.load(str(yol))
    try:
        from onnxsim import simplify
        m, ok = simplify(m)
        assert ok
    except ImportError:
        pass
    onnx.checker.check_model(m)
    onnx.save(m, str(yol))
    out = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"]).run(None, {"girdi": ornek.numpy()})[0]
    fark = float(np.abs(out - ref).max())
    ayni = float((out.argmax(1) == ref.argmax(1)).mean())
    print(f"ONNX: {yol} | en büyük logit farkı {fark:.4f} | argmax uyumu {ayni:.4f}")
    print("düğüm türleri:", sorted({n.op_type for n in m.graph.node}))
    bilgi = {
        "onnx": a.ad,
        "girdi": {"ad": "girdi", "genislik": GIRIS_G, "yukseklik": GIRIS_Y, "renk": "RGB", "aralik": "0-255",
                  "yerlesim": "NCHW", "on_isleme": "oran korunmadan yeniden boyutlandırma"},
        "cikti": {"ad": "logit", "boyut": [1, len(SINIFLAR), GIRIS_Y // 4, GIRIS_G // 4]},
        "siniflar": SINIFLAR,
    }
    (a.cikti / "model_bilgisi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")


if __name__ == "__main__":
    main()
