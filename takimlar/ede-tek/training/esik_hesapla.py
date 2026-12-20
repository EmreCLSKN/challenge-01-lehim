"""Karar eşiği: yalnızca sağlam doğrulama görüntülerinin skorlarından (test verisi kullanılmaz).

Denetimsiz modelde hatalı örnek görmeden eşik seçilir: sağlam doğrulama görüntülerinin en büyük skoru
eşik alınır (doğrulama kümesinde yanlış alarm yok). Skorlar kartta kullanılan yolla, yani derlenmiş
TIDL dosyalarıyla (PC öykünmesi, paralel süreçler) hesaplanır; --cpu ile FP32.

Kullanım (venv-tidl, TIDL ortam değişkenleri yüklü):
  python esik_hesapla.py --model ../model --veri ~/t3/data/hazir/pcb1 [--paralel 6]
Çıktı: <model>/esik.json
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from cikarim import AnomaliModeli  # noqa: E402


def _skorlar(is_):
    model_dizini, bit, cpu, yollar = is_
    m = AnomaliModeli(model_dizini, bit=bit, hizlandirici=not cpu)
    return [m(Image.open(y))[1] for y in yollar]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, type=Path)
    p.add_argument('--veri', required=True, type=Path, help='hazır veri klasörü (dogrulama/ içerir)')
    p.add_argument('--bit', type=int, default=8)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--paralel', type=int, default=6)
    a = p.parse_args()

    yollar = sorted((a.veri / 'dogrulama').glob('*.png'))
    n = max(1, min(a.paralel, len(yollar)))
    with Pool(n) as havuz:
        parcalar = havuz.map(_skorlar, [(a.model, a.bit, a.cpu, yollar[i::n]) for i in range(n)])
    skor = np.empty(len(yollar))
    for i, s in enumerate(parcalar):
        skor[i::n] = s
    sonuc = {
        'esik': float(skor.max()),
        'kural': 'sağlam doğrulama görüntülerinin en büyük skoru',
        'dogrulama_ornek': len(yollar),
        'skor_ort': float(skor.mean()), 'skor_std': float(skor.std()),
        'skor_p95': float(np.percentile(skor, 95)), 'skor_p99': float(np.percentile(skor, 99)),
        'yol': 'cpu_fp32' if a.cpu else f'tidl_{a.bit}bit',
    }
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    (a.model / 'esik.json').write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
