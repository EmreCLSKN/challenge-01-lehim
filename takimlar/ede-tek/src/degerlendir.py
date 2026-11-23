"""test-seti/ üzerinde değerlendirme: AUROC, FPS ve gecikmeyi ölçüp sonuc.json yazar.

Test seti biçimi (anomali / segmentasyon): goruntuler/<ad>.png ve maskeler/<ad>.png
(maske 0 = sağlam, 1 = hatalı piksel; maskesinde hatalı piksel olan görüntü hatalı sayılır).

Kullanım (degerlendir.sh bunu çağırır):
  python3 src/degerlendir.py --test-seti test-seti --model model --sonuc cikti/sonuc.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cikarim import AnomaliModeli, on_isle, haritayi_buyut  # noqa: E402
from metrik import auroc  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test-seti', required=True, type=Path)
    p.add_argument('--model', required=True, type=Path, help='model.onnx ve tidl_<bit>bit/ klasörü')
    p.add_argument('--sonuc', required=True, type=Path)
    p.add_argument('--bit', type=int, default=8, choices=[8, 16])
    p.add_argument('--cpu', action='store_true', help='hızlandırıcıyı kullanma (karşılaştırma için)')
    p.add_argument('--isinma', type=int, default=5, help='ölçüme katılmayan ilk çalıştırma sayısı')
    p.add_argument('--sinir', type=int, default=0, help='en fazla bu kadar örnek (0 = hepsi; yerel deneme için)')
    a = p.parse_args()

    yollar = sorted((a.test_seti / 'goruntuler').glob('*.png'))
    if a.sinir:   # sağlam ve hatalı örneklerden dengeli alt küme
        yollar = ([y for y in yollar if y.name.startswith('saglam_')][: a.sinir // 2]
                  + [y for y in yollar if not y.name.startswith('saglam_')][: a.sinir - a.sinir // 2])
    if not yollar:
        sys.exit(f'{a.test_seti}/goruntuler altında görüntü yok')

    t0 = time.perf_counter()
    model = AnomaliModeli(a.model, bit=a.bit, hizlandirici=not a.cpu)
    yukleme_sn = time.perf_counter() - t0
    print(f'model yüklendi ({yukleme_sn:.1f} sn), hızlandırıcı: {model.hizlandirici}', flush=True)

    # Isınma: ilk çalıştırmalardaki tek seferlik hazırlık süresi ölçüme girmesin
    x = on_isle(Image.open(yollar[0]))
    for _ in range(a.isinma):
        model.ham_harita(x)

    etiket, skor, piksel_skor, piksel_etiket = [], [], [], []
    toplam_ms, model_ms = [], []
    satirlar = ['goruntu,etiket,skor']
    for i, yol in enumerate(yollar):
        goruntu = Image.open(yol)
        goruntu.load()                                   # disk okuma ölçüme girmez
        maske = np.array(Image.open(a.test_seti / 'maskeler' / yol.name)) > 0

        t_bas = time.perf_counter()
        x = on_isle(goruntu)                             # ön işleme (Arm)
        t_model = time.perf_counter()
        ham = model.ham_harita(x)                        # ağ (C7x) + skor katmanları (Arm)
        t_model_son = time.perf_counter()
        harita = haritayi_buyut(ham)                     # 256x256 harita ve görüntü skoru (Arm)
        s = float(harita.max())
        t_son = time.perf_counter()

        toplam_ms.append((t_son - t_bas) * 1000)
        model_ms.append((t_model_son - t_model) * 1000)
        etiket.append(bool(maske.any()))
        skor.append(s)
        piksel_skor.append(harita)
        piksel_etiket.append(maske)
        satirlar.append(f'{yol.stem},{int(etiket[-1])},{s:.6f}')
        if (i + 1) % 50 == 0:
            print(f'{i + 1}/{len(yollar)} görüntü', flush=True)

    toplam_ms, model_ms = np.array(toplam_ms), np.array(model_ms)
    sonuc = {
        'metrik_adi': 'Görüntü AUROC',
        'metrik_degeri': round(auroc(etiket, skor), 4),
        'fps': round(1000.0 / toplam_ms.mean(), 2),
        'gecikme_ort_ms': round(float(toplam_ms.mean()), 2),
        'gecikme_p95_ms': round(float(np.percentile(toplam_ms, 95)), 2),
        'ornek_sayisi': len(yollar),
        'ek_metrikler': {
            'piksel_auroc': round(auroc(np.stack(piksel_etiket), np.stack(piksel_skor)), 4),
            'model_gecikme_ort_ms': round(float(model_ms.mean()), 2),
            'model_gecikme_p95_ms': round(float(np.percentile(model_ms, 95)), 2),
            'saglam_ornek': int(len(etiket) - sum(etiket)),
            'hatali_ornek': int(sum(etiket)),
            'hizlandirici': int(model.hizlandirici),
            'tensor_bit': a.bit,
            'model_yukleme_sn': round(yukleme_sn, 2),
        },
    }
    # Eşikli karar (eşik yalnızca sağlam doğrulama görüntülerinden: training/esik_hesapla.py)
    esik_yolu = a.model / 'esik.json'
    if esik_yolu.exists():
        esik = json.loads(esik_yolu.read_text())['esik']
        tahmin, gercek = np.array(skor) > esik, np.array(etiket)
        dp, yp, yn = int((tahmin & gercek).sum()), int((tahmin & ~gercek).sum()), int((~tahmin & gercek).sum())
        hassasiyet = dp / max(dp + yp, 1)
        duyarlilik = dp / max(dp + yn, 1)
        sonuc['ek_metrikler'].update({
            'esik': round(esik, 4),
            'dogruluk': round(float((tahmin == gercek).mean()), 4),
            'hassasiyet': round(hassasiyet, 4),
            'duyarlilik': round(duyarlilik, 4),
            'f1': round(2 * hassasiyet * duyarlilik / max(hassasiyet + duyarlilik, 1e-9), 4),
            'yanlis_alarm': yp,
            'kacan_hata': yn,
        })
    a.sonuc.parent.mkdir(parents=True, exist_ok=True)
    a.sonuc.write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))
    (a.sonuc.parent / 'tahminler.csv').write_text('\n'.join(satirlar) + '\n')
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
