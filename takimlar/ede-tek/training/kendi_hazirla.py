"""veri_topla.py ile toplanan görüntüleri eğitim/doğrulama/test klasörlerine ayırır (visa_hazirla.py ile aynı biçim).

Ayrım kart numarasıyla yapılır: --test-kartlari'ndaki kartların HİÇBİR görüntüsü eğitime ya da doğrulamaya
girmez (model test kartlarının sağlam görünüşünü öğrenmemiş olur). Diğer kartların sağlam görüntüleri
%90 eğitim / %10 doğrulama; hatalı görüntüleri kullanılmaz (denetimsiz eğitim) ve rapora yazılır.
Her görüntünün kayıttaki bölgesi kırpılıp 256x256'ya (bilinear), maskesi en yakın komşu ile küçültülür.
Maskesi çizilmemiş hatalı test görüntüleri atlanır ve listelenir (sonra işaretlenebilir).

Çıktı:
  <cikti>/<ad>/egitim/*.png, dogrulama/*.png
  <cikti>/<ad>/test/goruntuler/{saglam,hata}_<kayit_adi>.png
  <cikti>/<ad>/test/maskeler/... (0 = sağlam, 1 = hata)

--dogrulama-kartlari verilirse doğrulama rastgele %10 yerine bu kartların sağlam görüntüleridir (eşik ve
yok sayılan bölge, modelin hiç görmediği bir kartta seçilir). --yumusatma: src/on_isleme.py; aynı değer
çıktıdaki on_isleme.json'a yazılır ve model klasörüne kopyalanmalıdır (kartta aynı küçültme için).

Kullanım: python kendi_hazirla.py --veri ~/t3/kamera_veri --ad hcsr04 --test-kartlari 9,10 --cikti ~/t3/data/hazir
          [--dogrulama-kartlari 7] [--yumusatma 0.8]
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from on_isleme import BOYUT, kucult  # noqa: E402

YUMUSATMA = 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--veri', required=True, type=Path, help='veri_topla.py çıktısı (kayit.csv, ham/, maske/)')
    p.add_argument('--ad', required=True, help='hazır veri klasörünün adı (ör. hcsr04)')
    p.add_argument('--test-kartlari', required=True, help='virgülle kart numaraları (ör. 9,10)')
    p.add_argument('--cikti', required=True, type=Path)
    p.add_argument('--tohum', type=int, default=42)
    p.add_argument('--dogrulama-kartlari', default='', help='virgülle kart numaraları (boşsa rastgele %%10)')
    p.add_argument('--yumusatma', type=float, default=0.0, help='küçültme öncesi yumuşatma (src/on_isleme.py)')
    a = p.parse_args()

    global YUMUSATMA
    YUMUSATMA = a.yumusatma
    test_kartlari = {int(k) for k in a.test_kartlari.split(',')}
    dogrulama_kartlari = {int(k) for k in a.dogrulama_kartlari.split(',') if k}
    assert not dogrulama_kartlari & test_kartlari, 'bir kart hem test hem doğrulama olamaz'
    with open(a.veri / 'kayit.csv', encoding='utf-8', newline='') as f:
        kayitlar = list(csv.DictReader(f))
    hedef = a.cikti / a.ad
    for alt in ('egitim', 'dogrulama', 'test/goruntuler', 'test/maskeler'):
        (hedef / alt).mkdir(parents=True, exist_ok=True)

    egitim_adaylari, test, kullanilmayan, maskesiz = [], [], [], []
    for k in kayitlar:
        if int(k['kart']) in test_kartlari:
            if k['sinif'] == 'hata' and k['maske'] != '1':
                maskesiz.append(k['dosya'])
            else:
                test.append(k)
        elif k['sinif'] == 'saglam':
            egitim_adaylari.append(k)
        else:
            kullanilmayan.append(k['dosya'])

    if dogrulama_kartlari:
        dogrulama = [k for k in egitim_adaylari if int(k['kart']) in dogrulama_kartlari]
        egitim = [k for k in egitim_adaylari if int(k['kart']) not in dogrulama_kartlari]
    else:
        random.Random(a.tohum).shuffle(egitim_adaylari)
        n = max(1, len(egitim_adaylari) // 10)
        dogrulama, egitim = egitim_adaylari[:n], egitim_adaylari[n:]
    for k in dogrulama:
        kirp(a.veri, k).save(hedef / 'dogrulama' / f"{k['dosya']}.png")
    for k in egitim:
        kirp(a.veri, k).save(hedef / 'egitim' / f"{k['dosya']}.png")
    for k in test:
        ad = f"{k['sinif']}_{k['dosya']}"
        kirp(a.veri, k).save(hedef / 'test/goruntuler' / f'{ad}.png')
        maske_kirp(a.veri, k).save(hedef / 'test/maskeler' / f'{ad}.png')

    (hedef / 'on_isleme.json').write_text(json.dumps({'yumusatma': a.yumusatma}, indent=2))
    n_hata = sum(k['sinif'] == 'hata' for k in test)
    print(f'{a.ad}: egitim={len(egitim)} dogrulama={len(dogrulama)} '
          f'(doğrulama kartları: {sorted(dogrulama_kartlari) or "rastgele"}) yumusatma={a.yumusatma} '
          f'test={len(test)} (saglam={len(test) - n_hata}, hata={n_hata})')
    print(f'eğitim kartlarındaki hatalı görüntüler (kullanılmadı): {len(kullanilmayan)}')
    if maskesiz:
        print(f'UYARI: maskesi olmayan {len(maskesiz)} hatalı test görüntüsü atlandı: {maskesiz[:5]} ...')


def kirp(veri, k):
    x, y, g, h = (int(k[a]) for a in 'xygh')
    im = Image.open(veri / 'ham' / f"{k['dosya']}.png").convert('RGB').crop((x, y, x + g, y + h))
    return kucult(im, BOYUT, YUMUSATMA)


def maske_kirp(veri, k):
    g, h = int(k['g']), int(k['h'])
    if k['sinif'] == 'hata':
        m = np.array(Image.open(veri / 'maske' / f"{k['dosya']}.png").convert('L')) > 0
    else:
        m = np.zeros((h, g), bool)
    return Image.fromarray(m.astype(np.uint8)).resize((BOYUT, BOYUT), Image.NEAREST)


if __name__ == '__main__':
    main()
