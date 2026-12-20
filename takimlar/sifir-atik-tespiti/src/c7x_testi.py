"""C7x oturumu tanı aracı: core_number seçeneklerini ayrı süreçlerde dener.
Kullanım (kartta, takım klasöründe):  sudo bash -c 'source /opt/t3-edgeai-env; python3 src/c7x_testi.py'"""
import subprocess
import sys

KOD = r'''
import os, sys, numpy as np, onnxruntime as ort
art = os.path.abspath("model/artifacts")
op = {"artifacts_folder": art, "debug_level": 0}
if sys.argv[1] != "yok": op["core_number"] = int(sys.argv[1])
s = ort.InferenceSession("model/model.onnx", providers=["TIDLExecutionProvider", "CPUExecutionProvider"], provider_options=[op, {}])
print("saglayici:", s.get_providers()[0])
s.run(None, {s.get_inputs()[0].name: np.zeros((1, 3, 416, 416), np.float32)})
print("CALISTI")
'''

for secenek in ("1", "2", "yok"):
    p = subprocess.run([sys.executable, "-c", KOD, secenek], capture_output=True, text=True, timeout=180)
    son = [l for l in (p.stdout + p.stderr).splitlines() if l.strip()][-3:]
    print(f"core_number={secenek}: çıkış={p.returncode} | " + " / ".join(son)[-300:], flush=True)
