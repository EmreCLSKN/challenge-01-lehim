"""TIDL'in derleyemediği ilk düğümü ikili aramayla bulur: grafı k. düğümde keser, derler, PASS/FAIL yazar.
Kullanım (py3.10 + TIDL ortamı): python tidl_bisect.py --model m.onnx --kalibrasyon-klasor /content/kalib"""
import argparse
import os
import subprocess
import sys

import onnx
from onnx import helper, shape_inference, utils


def derle_dene(model, kalib, ad):
    kod = subprocess.run(
        [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tidl_derle.py"),
         "--model", model, "--kalibrasyon-klasor", kalib, "--artifacts", f"/content/art_bs_{ad}"],
        capture_output=True, text=True)
    return "Derlenmiş dosyalar" in kod.stdout + kod.stderr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--kalibrasyon-klasor", required=True)
    a = p.parse_args()
    m = shape_inference.infer_shapes(onnx.load(a.model))
    giris = m.graph.input[0].name
    adaylar = [n for n in m.graph.node if n.op_type != "Constant"]
    boyut = {vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim]
             for vi in list(m.graph.value_info) + list(m.graph.output)}

    def dene(k):
        yol = f"/content/bs_{k}.onnx"
        utils.extract_model(a.model, yol, [giris], [adaylar[k].output[0]])
        ok = derle_dene(yol, a.kalibrasyon_klasor, k)
        print(f"  kes @ düğüm {k:3d} ({adaylar[k].op_type}): {'PASS' if ok else 'FAIL'}", flush=True)
        return ok

    lo, hi = 0, len(adaylar) - 1
    if not dene(lo):
        print("İlk düğüm bile derlenmiyor; sorun grafın başında/ortamda.")
        return
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if dene(mid):
            lo = mid
        else:
            hi = mid
    n = adaylar[hi]
    print("\n>>> İLK BAŞARISIZ DÜĞÜM:", n.op_type, n.name)
    print("    girdiler:", [(i, boyut.get(i)) for i in n.input if not i.startswith("onnx::")])
    print("    çıktılar:", [(o, boyut.get(o)) for o in n.output])
    print("    öznitelikler:", {x.name: helper.get_attribute_value(x) for x in n.attribute})
    print("    önceki düğüm:", adaylar[lo].op_type, adaylar[lo].name)


if __name__ == "__main__":
    main()
