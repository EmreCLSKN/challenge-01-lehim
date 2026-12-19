"""simlpe_2d.onnx'ten batch boyutu sembolik (B) kopya uretir: model/simlpe_2d_toplu.onnx.

Ayni grafik ve agirliklar; yalniz girdi/cikti tensorlerinin 0. boyutu 1 yerine "B". Canli hatta DCT-MLP CPU'da
calisirken (--ongoru-cpu) kalabalikta kisi basina ayri ``run`` yerine tek ``run`` yapilir (TIDL derlemesi
sabit batch=1 oldugundan orijinal dosya ve TIDL artefaktlari degismez). Model yalniz 1x1 / 1x3 (W ekseni)
Conv, BatchNorm, ReLU ve Add icerir: ornekler birbirinden bagimsizdir; ONNX Runtime CPU'da toplu sonuc
tekli calistirmayla bit bit ayni olmalidir (src/ongoru.py acilista bunu dogrular, degilse kullanmaz).

Kullanim (onnx paketi gerekir; GPU venv): python training/toplu_onnx.py [--girdi model/simlpe_2d.onnx]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import onnx


def main() -> None:
    kok = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", default=str(kok / "model" / "simlpe_2d.onnx"))
    ap.add_argument("--cikti", default=str(kok / "model" / "simlpe_2d_toplu.onnx"))
    args = ap.parse_args()

    m = onnx.load(args.girdi)
    for vi in list(m.graph.input) + list(m.graph.output):
        d0 = vi.type.tensor_type.shape.dim[0]
        d0.ClearField("dim_value")
        d0.dim_param = "B"
    del m.graph.value_info[:]  # ara tensor sekilleri batch=1 sabitli olabilir; ONNX Runtime yeniden cikarir
    onnx.checker.check_model(m)
    onnx.save(m, args.cikti)
    print(f"{args.cikti}: girdi {[d.dim_param or d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]}"
          f", dugum {len(m.graph.node)}")


if __name__ == "__main__":
    main()
