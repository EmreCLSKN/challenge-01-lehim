"""Egitilmis agirligi TI'in resmi YOLOX-nano-lite ONNX grafigine aktarir (ayni katmanlar, 5 sinif) ve prototxt yazar.
Kullanim: 04_disa_aktar.py <config> <agirlik.pth> <TI coco model.onnx> <TI coco model.prototxt> <cikti.onnx>
Yontem: PyTorch'tan ham cikisli ONNX alinir; sonrasina TI'in bekledigi kutu cozme + NMS kuyrugu eklenir (dets, labels)."""
import sys, re, numpy as np, torch, onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from mmengine.config import Config
from mmdet.registry import MODELS
from mmdet.utils import register_all_modules, get_replacement_dict
from edgeai_torchmodelopt import xmodelopt
from mmengine.runner import load_checkpoint
from onnxsim import simplify
cfgy, ck, tio, tip, cik = sys.argv[1:6]; N = 416
register_all_modules(); cfg = Config.fromfile(cfgy); nc = cfg.model.bbox_head.num_classes
m = MODELS.build(cfg.model); m = xmodelopt.surgery.v1.convert_to_lite_model(m, replacement_dict=get_replacement_dict(1, cfg)); load_checkpoint(m, ck, map_location='cpu', strict=True); m.eval()
class Ham(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        c, r, o = s.m.bbox_head(s.m.neck(s.m.backbone(x))); return tuple(torch.cat([r[i], o[i], c[i]], 1) for i in range(3))
w = Ham(m); x = torch.rand(1, 3, N, N) * 255; ad = ['cikis8', 'cikis16', 'cikis32']
import glob, cv2     # ONNX'i PyTorch ile karsilastirmak icin gercek goruntulerle referans ciktilar
def _hz(f): g = cv2.imread(f); r = min(N / g.shape[1], N / g.shape[0]); k = cv2.resize(g, (int(g.shape[1] * r + .5), int(g.shape[0] * r + .5))); t = np.full((N, N, 3), 114, np.uint8); t[:k.shape[0], :k.shape[1]] = k; return t.transpose(2, 0, 1)[None].astype(np.float32)
_f = sorted(glob.glob(cfg.VERI + 'gorsel/*.jpg')); _f = _f[::max(1, len(_f) // 8)][:8]; X = np.concatenate([_hz(f) for f in _f])
with torch.no_grad(): Y = [[v.numpy() for v in w(torch.from_numpy(X[i:i + 1]))] for i in range(len(X))]
np.savez(cik[:-5] + '.ref.npz', x=X, **{n: np.concatenate([y[i] for y in Y]) for i, n in enumerate(ad)})
torch.onnx.export(w, x, cik, input_names=['input'], output_names=ad, opset_version=11, do_constant_folding=True)
o = onnx.load(cik); o, ok = simplify(o); assert ok; g = o.graph
# mmdet basi reg/nesne/sinif evrisimlerini birlestirip hemen boluyor; Concat->Split->Concat'i TI grafigindeki tek Concat'e indir
ur = {t: n for n in g.node for t in n.output}; sil = []
for c in ad:
    son = ur[c]; b = ur[son.input[0]]
    if son.op_type == 'Concat' and b.op_type == 'Split' and list(son.input) == list(b.output):
        ic = ur[b.input[0]]; assert ic.op_type == 'Concat' and len(ic.input) == 3; ic.output[0] = c; sil += [son, b]
    sirali = ur[b.input[0]] if sil and sil[-1] is b else son; assert [ur[i].op_type for i in sirali.input] == ['Conv'] * 3, [ur[i].op_type for i in sirali.input]
for n in sil: g.node.remove(n)
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from kuyruk import kuyruk_ekle
o, A = kuyruk_ekle(o, ad, nc, tip, cik); g = o.graph
bas = [n for n in g.node if n.op_type == 'Concat' and n.output[0] in ad]; assert len(bas) == 3
open(cik[:-5] + '.16bit.txt', 'w').write(', '.join(i for n in bas for i in n.input)); print('tamam', cik, 'sinif', nc, 'aday', A, [list(n.input) for n in bas])
TI = [n.op_type for n in onnx.load(tio).graph.node if n.op_type in ('Conv', 'Relu', 'MaxPool', 'Resize')]; BZ = [n.op_type for n in g.node if n.op_type in ('Conv', 'Relu', 'MaxPool', 'Resize')]
from collections import Counter; print('TI  ', Counter(TI)); print('bizim', Counter(BZ))
