#!/usr/bin/env python3
"""degerlendir.py'deki mAP hesabinin dogrulugu icin kucuk testler (model gerekmez)."""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# cikarim.py onnxruntime gerektirir; metrik testi icin sahte modul yeterli
sys.modules.setdefault("cikarim", types.SimpleNamespace(Algilayici=None, SINIFLAR=list("abcdef")))
from degerlendir import ap_hesapla, iou  # noqa: E402


def yakin(a, b):
    return abs(a - b) < 1e-6


g = {"r1": [(0, 0, 10, 10), (20, 20, 30, 30)], "r2": [(5, 5, 15, 15)]}
# 1) tahmin = yer gercegi -> AP 1
t = [(k, 0.9, b) for k, v in g.items() for b in v]
assert yakin(ap_hesapla(t, g, 0), 1.0), ap_hesapla(t, g, 0)
# 2) hic tahmin yok -> AP 0
assert yakin(ap_hesapla([], g, 0), 0.0)
# 3) ayni kutuya iki tahmin: ikincisi yanlis pozitif; en yuksek skorlu dogrular once -> AP 1
t2 = t + [("r1", 0.1, (0, 0, 10, 10))]
assert yakin(ap_hesapla(t2, g, 0), 1.0)
# 4) yanlis pozitif en yuksek skorda: kesinlik egrisi dusmeli
t3 = [("r2", 0.99, (100, 100, 110, 110))] + t
v = ap_hesapla(t3, g, 0)
assert 0.7 < v < 0.8, v  # 101 nokta: tum duyarlilik seviyelerinde kesinlik 0.75
# 5) 3 kutudan yalniz biri bulundu -> ~1/3
v = ap_hesapla([("r1", 0.9, (0, 0, 10, 10))], g, 0)
assert 0.33 < v < 0.35, v
# 6) IoU
assert yakin(iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)
print("metrik testleri gecti")
