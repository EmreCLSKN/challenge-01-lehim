"""Hizlandiricida calisan iki model turunun FPS'ini AYNI yontemle olcer (kartta, root).

  meta8 : YOLOv8 (DFL + NMS hizlandiricida, cikis [100,6]); girdi RGB, ortalanmis letterbox, /255
  yolox : TI YOLOX-lite (NMS dahil, cikis dets + labels); girdi BGR, sol-ust letterbox, 0-255

Uc sayi verir:
  MODEL     : sadece hizlandirici (sess.run) suresi
  SIRALI    : tek is parcacigi, kare kare: hazirlik + model + cozme  (= uctan uca gecikme)
  PARALEL   : hazirlik / model+cozme ayri is parcaciklarinda (kamera akisinda alinan FPS)

Kullanim:
  python3 fps_olc.py meta8 ../model/meta8_n ../test-seti/goruntuler/2071.jpg 300
  Kaynak video da olabilir (video.mp4): kareler sirayla okunur, bitince basa doner.
"""
import glob, os, sys, time, threading, queue
import cv2
import numpy as np
import onnxruntime as ort

TUR, KL = sys.argv[1], sys.argv[2]
KAYNAK = sys.argv[3] if len(sys.argv) > 3 else "../test-seti/goruntuler/2071.jpg"
N = int(sys.argv[4]) if len(sys.argv) > 4 else 300
ESIK = 0.3
assert TUR in ("meta8", "yolox"), TUR

model = sorted(glob.glob(os.path.join(KL, "model", "*.onnx")))[0]
sess = ort.InferenceSession(model, providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                            provider_options=[{"artifacts_folder": os.path.join(KL, "artifacts")}, {}])
G = sess.get_inputs()[0]
S = G.shape[2]
U8 = "uint8" in G.type
CIK = [o.name for o in sess.get_outputs()]

# Kareler: resim ise ayni kare, video ise ilk 300 kare hafizaya alinir (disk okuma olcume girmesin)
if KAYNAK.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
    KARELER = [cv2.imread(KAYNAK)]
else:
    cap = cv2.VideoCapture(KAYNAK); KARELER = []
    while len(KARELER) < 300:
        ok, f = cap.read()
        if not ok:
            break
        KARELER.append(f)
assert KARELER and KARELER[0] is not None, f"kaynak okunamadi: {KAYNAK}"
print(f"{TUR}: {os.path.basename(model)} | girdi {S} {G.type} | {len(KARELER)} farkli kare | {N} tekrar", flush=True)


def hazirla(img):
    h, w = img.shape[:2]
    r = min(S / h, S / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    top, left = ((S - nh) // 2, (S - nw) // 2) if TUR == "meta8" else (0, 0)
    pad = np.full((S, S, 3), 114, np.uint8)
    pad[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    if TUR == "meta8":
        x = np.ascontiguousarray(pad[:, :, ::-1].transpose(2, 0, 1)[None])        # RGB
        x = x if U8 else x.astype(np.float32) / 255.0
    else:
        x = np.ascontiguousarray(pad.transpose(2, 0, 1)[None])                    # BGR
        x = x if U8 else x.astype(np.float32)
    return x, r, left, top


def coz(outs, r, left, top):
    if TUR == "meta8":
        d = np.asarray(outs[0]).reshape(-1, 6)
        d = d[d[:, 4] >= ESIK]
        b = d[:, :4].copy()
    else:
        o = dict(zip(CIK, outs))
        d = np.asarray(o["dets"]).reshape(-1, 5)
        d = d[d[:, 4] >= ESIK]
        b = d[:, :4].copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - left) / r
    b[:, [1, 3]] = (b[:, [1, 3]] - top) / r
    return len(b)


# Isinma
x0 = hazirla(KARELER[0])[0]
for _ in range(10):
    sess.run(None, {G.name: x0})

# 1) Sadece model
t = time.perf_counter()
for _ in range(N):
    sess.run(None, {G.name: x0})
model_ms = (time.perf_counter() - t) / N * 1000

# 2) Sirali (uctan uca, tek is parcacigi)
sh, sm, sc = [], [], []
t0 = time.perf_counter()
for i in range(N):
    img = KARELER[i % len(KARELER)]
    t = time.perf_counter(); x, r, l, tp = hazirla(img); sh.append(time.perf_counter() - t)
    t = time.perf_counter(); o = sess.run(None, {G.name: x}); sm.append(time.perf_counter() - t)
    t = time.perf_counter(); coz(o, r, l, tp); sc.append(time.perf_counter() - t)
sirali_fps = N / (time.perf_counter() - t0)

# 3) Paralel (hazirlik ayri is parcaciginda)
q = queue.Queue(maxsize=4)
def t_h():
    for i in range(N):
        q.put(hazirla(KARELER[i % len(KARELER)]))
    q.put(None)
def t_m():
    while True:
        it = q.get()
        if it is None:
            break
        x, r, l, tp = it
        coz(sess.run(None, {G.name: x}), r, l, tp)
t0 = time.perf_counter()
th = [threading.Thread(target=f) for f in (t_h, t_m)]
for t in th: t.start()
for t in th: t.join()
paralel_fps = N / (time.perf_counter() - t0)

m = lambda a: 1000 * float(np.mean(a))
print("", flush=True)
print(f"=== {TUR} {os.path.basename(os.path.normpath(KL))} ({S}x{S}) ===", flush=True)
print(f"MODEL (sadece hizlandirici): {model_ms:.1f} ms  -> {1000 / model_ms:.1f} FPS", flush=True)
print(f"SIRALI (uctan uca)        : {sirali_fps:.1f} FPS | gecikme {1000 / sirali_fps:.1f} ms "
      f"(hazirlik {m(sh):.1f} + model {m(sm):.1f} + cozme {m(sc):.2f})", flush=True)
print(f"PARALEL (akis)            : {paralel_fps:.1f} FPS", flush=True)
