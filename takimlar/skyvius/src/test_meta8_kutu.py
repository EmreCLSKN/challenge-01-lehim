"""Meta-arch 8 (NMS hizlandiricida) kutularini dogru sonucla karsilastirir.

Ayni ONNX'i iki sekilde calistirir:
  1) TIDL (hizlandirici, NMS dahil)  -> [100, 6] satirlar
  2) Sadece CPU (Ultralytics'in kendi cozmesi, kesin dogru) -> [84, 8400] + CPU NMS
Ikisini de 640'lik (letterbox'li) girdi pikselinde yazdirir ve eslestirip farki gosterir.
Resim: karsilastir_meta8.jpg (yesil = CPU dogru, kirmizi = TIDL)

Kullanim (kartta, root): python3 test_meta8_kutu.py ../model/meta8_n ../test-seti/goruntuler/2071.jpg
"""
import glob, os, sys
import cv2
import numpy as np
import onnxruntime as ort

KL = sys.argv[1]
KAYNAK = sys.argv[2] if len(sys.argv) > 2 else "../test-seti/goruntuler/2071.jpg"
CONF = 0.3

model = sorted(glob.glob(os.path.join(KL, "model", "*.onnx")))[0]
cpu = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
G = cpu.get_inputs()[0]
S = G.shape[2]

img0 = cv2.imread(KAYNAK)
h, w = img0.shape[:2]
r = min(S / h, S / w)
nh, nw = int(round(h * r)), int(round(w * r)); top, left = (S - nh) // 2, (S - nw) // 2
pad = np.full((S, S, 3), 114, np.uint8)
pad[top:top + nh, left:left + nw] = cv2.resize(img0, (nw, nh))
x = np.ascontiguousarray(pad[:, :, ::-1].transpose(2, 0, 1)[None]).astype(np.float32) / 255.0
print(f"Girdi {S}x{S} | olcek {r:.4f} | sol bosluk {left} | ust bosluk {top}")

# 1) CPU: dogru sonuc
o = cpu.run(None, {G.name: x})[0][0]          # [84, 8400]
cx, cy, bw, bh = o[0], o[1], o[2], o[3]
sk = o[4:].max(0); sn = o[4:].argmax(0)
k = sk >= CONF
kutu = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)[k]
skor, sinif = sk[k], sn[k]
ix = cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in kutu],
                      skor.tolist(), CONF, 0.45)
ix = np.array(ix).flatten()
cpu_list = sorted([(kutu[i], float(skor[i]), int(sinif[i])) for i in ix], key=lambda t: -t[1])
print(f"\nCPU (dogru) {len(cpu_list)} tespit  [x1, y1, x2, y2, skor, sinif]:")
for b, s, c in cpu_list:
    print("   ", [round(float(v), 1) for v in b], round(s, 3), c)

# 2) TIDL
tidl = ort.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                            provider_options=[{"artifacts_folder": os.path.join(KL, "artifacts")}, {}])
d = np.asarray(tidl.run(None, {G.name: x})[0]).reshape(-1, 6)
d = d[d[:, 4] >= CONF]
d = d[np.argsort(-d[:, 4])]
print(f"\nTIDL {len(d)} tespit  [ham 6 deger]:")
for row in d:
    print("   ", [round(float(v), 1) for v in row[:4]], round(float(row[4]), 3), int(row[5]))

# 3) Eslestir (skor sirasi + ayni sinif) ve farklari goster
print("\nEslestirme (skora gore yakin olan):")
for row in d:
    aday = [t for t in cpu_list if t[2] == int(row[5])]
    if not aday:
        continue
    b, s, c = min(aday, key=lambda t: abs(t[1] - row[4]))
    tb = row[:4]
    gc = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]]
    tc = [(tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2, tb[2] - tb[0], tb[3] - tb[1]]
    print(f"   skor TIDL {row[4]:.3f} / CPU {s:.3f}")
    print(f"      CPU  merkez ({gc[0]:.0f},{gc[1]:.0f}) gen {gc[2]:.0f} yuk {gc[3]:.0f}")
    print(f"      TIDL merkez ({tc[0]:.0f},{tc[1]:.0f}) gen {tc[2]:.0f} yuk {tc[3]:.0f}")

img = pad.copy()
for b, s, c in cpu_list:
    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
for row in d:
    cv2.rectangle(img, (int(row[0]), int(row[1])), (int(row[2]), int(row[3])), (0, 0, 255), 2)
cv2.imwrite("karsilastir_meta8.jpg", img)
print("\nResim: karsilastir_meta8.jpg (yesil = CPU dogru, kirmizi = TIDL)")
