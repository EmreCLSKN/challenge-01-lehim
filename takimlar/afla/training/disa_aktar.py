# Ultralytics (AGPL-3.0) kullandığı için bu dosya AGPL-3.0 koşullarına tabidir.
"""model/afla_yolo26n.pt -> model/afla_yolo26n.onnx: 3 ham çıktı (kutu 4 + sınıf 2 kanal); çözümleme
src/afla_t3/siniflandirici.py içinde numpy ile. Takım klasöründe: python3 training/disa_aktar.py"""
import torch,torch.nn as nn
from ultralytics import YOLO
W,H=640,480
class Ham(nn.Module):
    def __init__(s,m): super().__init__(); s.m=m; s.h=m.model[-1]; s.bas=m.model[:-1]
    def forward(s,x):
        kutu,sinif=(s.h.one2one_cv2,s.h.one2one_cv3) if s.h.one2one_cv2 is not None else (s.h.cv2,s.h.cv3)  # fuse() kullanılmayan başı siler
        y=[]
        for k in s.bas:
            if k.f!=-1: x=y[k.f] if isinstance(k.f,int) else [x if j==-1 else y[j] for j in k.f]
            x=k(x); y.append(x if k.i in s.m.save else None)
        f=[y[j] if y[j] is not None else x for j in s.h.f]
        return tuple(torch.cat([kutu[i](f[i]),sinif[i](f[i])],1) for i in range(3))
m=YOLO('model/afla_yolo26n.pt').model.cpu().float().eval().fuse()
# TIDL 5x5 MaxPool'u (adım 1) desteklemiyor; arka arkaya iki 3x3 birebir aynı sonucu verir
p=m.model[9]; assert p.m.kernel_size==5
uc=nn.MaxPool2d(3,1,1)
def ileri(x):
    y=[p.cv1(x)]
    for _ in range(getattr(p,'n',3)): y.append(uc(uc(y[-1])))
    z=p.cv2(torch.cat(y,1))
    return z+x if getattr(p,'add',False) else z
p.forward=ileri
assert m.model[-1].reg_max==1
h=Ham(m).eval(); x=torch.zeros(1,3,H,W)
print([tuple(t.shape) for t in h(x)])
torch.onnx.export(h,x,'model/afla_yolo26n.onnx',opset_version=11,input_names=['girdi'],output_names=['p3','p4','p5'],dynamo=False)
import onnx,onnxslim; s=onnxslim.slim('model/afla_yolo26n.onnx'); onnx.save(s,'model/afla_yolo26n.onnx')
from collections import Counter; print(Counter(n.op_type for n in s.graph.node),len(s.graph.node))
