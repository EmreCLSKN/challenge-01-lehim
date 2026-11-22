"""VisA veri setinden bir kategoriyi eğitim/doğrulama/test klasörlerine ayırır.

VisA'nın resmî tek-sınıf bölünmesi (split_csv/1cls.csv) kullanılır. Görüntüler 256x256'ya,
maskeler en yakın komşu ile aynı boyuta indirilir (ağ zaten 256x256 ile çalışır).

Çıktı yapısı:
  <cikti>/<kategori>/egitim/       normal eğitim görüntüleri (%90)
  <cikti>/<kategori>/dogrulama/    normal doğrulama görüntüleri (%10, harita normalizasyonu için)
  <cikti>/<kategori>/test/goruntuler/*.png
  <cikti>/<kategori>/test/maskeler/*.png   (0 = sağlam, 1 = hata; yarışmanın segmentasyon biçimi)

Kullanım: python visa_hazirla.py --visa ~/t3/data/visa --kategori pcb1 --cikti ~/t3/data/hazir
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image

BOYUT = 256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--visa', required=True, type=Path)
    p.add_argument('--kategori', default='pcb1')
    p.add_argument('--cikti', required=True, type=Path)
    p.add_argument('--tohum', type=int, default=42)
    a = p.parse_args()

    hedef = a.cikti / a.kategori
    for alt in ('egitim', 'dogrulama', 'test/goruntuler', 'test/maskeler'):
        (hedef / alt).mkdir(parents=True, exist_ok=True)

    with open(a.visa / 'split_csv' / '1cls.csv', newline='') as f:
        satirlar = [s for s in csv.DictReader(f) if s['object'] == a.kategori]

    egitim = [s for s in satirlar if s['split'] == 'train']
    test = [s for s in satirlar if s['split'] == 'test']
    assert all(s['label'] == 'normal' for s in egitim), 'eğitimde anomali olmamalı'

    random.Random(a.tohum).shuffle(egitim)
    n_dog = max(1, len(egitim) // 10)
    bolumler = {'dogrulama': egitim[:n_dog], 'egitim': egitim[n_dog:]}

    for ad, liste in bolumler.items():
        for s in liste:
            _kaydet_goruntu(a.visa / s['image'], hedef / ad / (Path(s['image']).stem.lower() + '.png'))

    n_anom = 0
    for s in test:
        stem = ('hata_' if s['label'] == 'anomaly' else 'saglam_') + Path(s['image']).stem.lower()
        _kaydet_goruntu(a.visa / s['image'], hedef / 'test/goruntuler' / f'{stem}.png')
        if s['label'] == 'anomaly' and s.get('mask'):
            m = np.array(Image.open(a.visa / s['mask']).convert('L')) > 0
            n_anom += 1
        else:
            m = np.zeros((BOYUT, BOYUT), bool)
        m = Image.fromarray(m.astype(np.uint8)).resize((BOYUT, BOYUT), Image.NEAREST)
        m.save(hedef / 'test/maskeler' / f'{stem}.png')

    print(f'{a.kategori}: egitim={len(bolumler["egitim"])} dogrulama={n_dog} '
          f'test={len(test)} (anomali={n_anom})')


def _kaydet_goruntu(kaynak, hedef):
    Image.open(kaynak).convert('RGB').resize((BOYUT, BOYUT), Image.BILINEAR).save(hedef)


if __name__ == '__main__':
    main()
