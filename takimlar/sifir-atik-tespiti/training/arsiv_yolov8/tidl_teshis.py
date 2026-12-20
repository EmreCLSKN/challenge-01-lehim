"""TIDL derleme hatasını bulmak için modeli kademeli keser ve her parçayı ayrı derler (PASS/FAIL).
Kullanım (py3.10 ortamında, TIDL ortam değişkenleri ayarlıyken):
    python tidl_teshis.py --model sifir_atik_320_tidl.onnx --kalibrasyon-klasor /content/kalib
"""
import argparse
import os
import subprocess
import sys

import onnx
from onnx import utils

KESIMLER = [
    ("sppf_cikisi", ["/model.9/cv2/act/Mul_output_0"]),
    ("neck_p3", ["/model.15/cv2/act/Mul_output_0"]),
    ("neck_p4", ["/model.18/cv2/act/Mul_output_0"]),
    ("neck_p5", ["/model.21/cv2/act/Mul_output_0"]),
    ("tam_6cikti", None),
]


def dene(model, kalib, ad, ekstra):
    art = f"/content/art_{ad}"
    kod = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tidl_derle.py"),
                          "--model", model, "--kalibrasyon-klasor", kalib, "--artifacts", art] + ekstra,
                         capture_output=True, text=True)
    cikti = kod.stdout + kod.stderr
    ok = "Derlenmiş dosyalar" in cikti
    ipucu = [s for s in cikti.splitlines() if "LayerIndex" in s or "not supported" in s or "Unknown" in s][:3]
    print(f"{'PASS' if ok else 'FAIL'}  {ad} {' '.join(ekstra)}  {' | '.join(ipucu)}", flush=True)
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--kalibrasyon-klasor", required=True)
    a = p.parse_args()
    m = onnx.load(a.model)
    giris = m.graph.input[0].name
    mevcut = {o for n in m.graph.node for o in n.output}
    for ad, cikislar in KESIMLER:
        if cikislar is None:
            yol = a.model
        else:
            if any(c not in mevcut for c in cikislar):
                print(f"ATLA {ad}: tensör adı yok")
                continue
            yol = f"/content/kes_{ad}.onnx"
            utils.extract_model(a.model, yol, [giris], cikislar)
        dene(yol, a.kalibrasyon_klasor, ad, [])
    dene(a.model, a.kalibrasyon_klasor, "tam_acc0", ["--accuracy-level", "0"])
    dene(a.model, a.kalibrasyon_klasor, "tam_16bit", ["--tensor-bits", "16"])


if __name__ == "__main__":
    main()
