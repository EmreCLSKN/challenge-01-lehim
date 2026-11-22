"""TIDL çıktısının FP32'ye sadakati: aynı görüntülerde TIDL ile CPU (FP32 ONNX) haritalarını karşılaştırır.

Az örnekte AUROC gürültülüdür (20+20 örnekte standart hata ~0.05-0.08); referansa göre ölçüm ise
etikete ihtiyaç duymadığından birkaç görüntüde bile ayırt edicidir.

Kullanım: python sadakat.py --onnx model.onnx --veri ~/t3/data/hazir/pcb1 --tidl <artifact klasörü>
(<artifact klasörü>/haritalar.npz, tidl_derle.py ölçümünün kaydettiği ham haritalar)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as rt

from tidl_derle import girdi


def sira(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind='mergesort')] = np.arange(len(x))
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx', required=True, type=Path)
    p.add_argument('--veri', required=True, type=Path)
    p.add_argument('--tidl', required=True, type=Path)
    a = p.parse_args()

    k = np.load(a.tidl / 'haritalar.npz')
    tidl, adlar = k['ham'], k['adlar']
    s = rt.InferenceSession(str(a.onnx), providers=['CPUExecutionProvider'])
    ad = s.get_inputs()[0].name
    fp32 = np.stack([s.run(None, {ad: girdi(a.veri / 'test' / 'goruntuler' / str(n))})[0][0, 0] for n in adlar])

    t_max, f_max = tidl.reshape(len(tidl), -1).max(1), fp32.reshape(len(fp32), -1).max(1)
    tavan = tidl.max()
    sonuc = {
        'ornek': len(adlar),
        'harita_korelasyonu_ort': float(np.mean([np.corrcoef(t.ravel(), f.ravel())[0, 1] for t, f in zip(tidl, fp32)])),
        'goruntu_skoru_spearman': float(np.corrcoef(sira(t_max), sira(f_max))[0, 1]),
        'tidl_en_buyuk': float(tavan),
        'fp32_en_buyuk': float(f_max.max()),
        'tavandaki_piksel_orani': float(np.mean(tidl >= tavan - 1e-6)),
        'tavana_dayanan_goruntu': int(np.sum(t_max >= tavan - 1e-6)),
        'ort_mutlak_hata': float(np.abs(tidl - fp32).mean()),
    }
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    (a.tidl / 'sadakat.json').write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
