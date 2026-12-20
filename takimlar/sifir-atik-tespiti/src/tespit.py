"""YOLOX-nano-lite cop tespiti: C7x (TIDL) uzerinde cikarim, CPU islemleri yalnizca 0. ve 1. cekirdekte."""
import os
CEKIRDEK = {0, 1}
os.sched_setaffinity(0, CEKIRDEK)          # numpy/onnxruntime yuklenmeden once: tum is parcaciklari bunu devralir
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(_k, '2')
import numpy as np, onnxruntime as ort
try: import cv2
except ImportError: cv2 = None
N = 416
class Tespit:
    def __init__(s, model_dizini, cihaz='c7x', c7x_no=1):
        s.siniflar = [l.strip() for l in open(os.path.join(model_dizini, 'siniflar.txt'), encoding='utf-8') if l.strip()]
        so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1; so.log_severity_level = 3
        art = os.path.abspath(os.path.join(model_dizini, 'artifacts')); pr, op = ['CPUExecutionProvider'], [{}]
        if cihaz == 'c7x':
            if 'TIDLExecutionProvider' not in ort.get_available_providers(): raise RuntimeError("TIDLExecutionProvider yok. 'sudo su' ile root olup 'source /opt/t3-edgeai-env' calistirin.")
            if not os.path.exists(art + '/subgraph_0_tidl_net.bin'): raise RuntimeError('Derlenmis model yok: ' + art)
            o = {'artifacts_folder': art, 'core_number': c7x_no, 'debug_level': 0}
            if os.environ.get('TIDL_TOOLS_PATH'): o['tidl_tools_path'] = os.environ['TIDL_TOOLS_PATH']
            pr, op = ['TIDLExecutionProvider'] + pr, [o] + op
        s.o = ort.InferenceSession(os.path.join(model_dizini, 'model.onnx'), providers=pr, provider_options=op, sess_options=so)
        if cihaz == 'c7x' and 'TIDLExecutionProvider' not in s.o.get_providers(): raise RuntimeError('Oturum C7x yerine CPU ile acildi')
        s.g = s.o.get_inputs()[0].name
    @staticmethod
    def hazirla(bgr):
        h, w = bgr.shape[:2]; r = min(N / w, N / h); a, b = int(w * r + .5), int(h * r + .5)
        if cv2 is not None: k = cv2.resize(bgr, (a, b), interpolation=cv2.INTER_LINEAR)
        else:
            from PIL import Image
            k = np.asarray(Image.fromarray(bgr).resize((a, b), Image.BILINEAR))
        t = np.full((N, N, 3), 114, np.uint8); t[:b, :a] = k
        return np.ascontiguousarray(t.transpose(2, 0, 1)[None], dtype=np.float32), r
    def cikarim(s, x): return s.o.run(None, {s.g: x})
    @staticmethod
    def coz(c, r, boyut, esik):
        """-> [x1, y1, x2, y2, skor, sinif] (kaynak goruntu pikseli)"""
        d = np.asarray(c[0], np.float32).reshape(-1, 5); l = np.asarray(c[1]).reshape(-1).astype(np.float32); n = min(len(d), len(l)); d, l = d[:n], l[:n]
        m = (d[:, 4] >= esik) & (l >= 0); d, l = d[m].copy(), l[m]; d[:, :4] /= r; h, w = boyut; d[:, 0:4:2] = d[:, 0:4:2].clip(0, w); d[:, 1:4:2] = d[:, 1:4:2].clip(0, h)
        m = (d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1]); return np.c_[d, l][m]
    def __call__(s, bgr, esik=0.3):
        x, r = s.hazirla(bgr); return s.coz(s.cikarim(x), r, bgr.shape[:2], esik)
def oku(yol):
    if cv2 is not None: return cv2.imread(yol, cv2.IMREAD_COLOR)
    from PIL import Image
    return np.asarray(Image.open(yol).convert('RGB'))[:, :, ::-1]
