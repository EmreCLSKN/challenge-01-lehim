"""ONNX modelini TIDL (C7x/MMA hızlandırıcısı) için derler ve PC'deki TIDL öykünmesiyle doğruluğunu ölçer.

TI edgeai-tidl-tools (11_00_06_00, AM67A) ortamında çalışır:
  source ~/t3/venv-tidl/bin/activate
  export TIDL_TOOLS_PATH=~/t3/edgeai-tidl-tools/tools/AM67A/tidl_tools
  export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH

Örnekler:
  python tidl_derle.py --onnx model.onnx --veri ~/t3/data/hazir/pcb1 --bit 8  --cikti art_8bit
  python tidl_derle.py --onnx model.onnx --veri ~/t3/data/hazir/pcb1 --bit 16 --cikti art_16bit
  python tidl_derle.py ... --bit 8 --karma "ad1,ad2"   (seçili katman çıktıları 16 bit: karma hassasiyet)
  python tidl_derle.py ... --yalniz-test               (derlemeden, var olan artifact ile ölç)
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as rt
from PIL import Image

from metrik import degerlendir, haritayi_buyut

ORT = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def girdi(yol):
    x = np.asarray(Image.open(yol).convert('RGB').resize((256, 256)), np.float32) / 255.0
    return ((x - ORT) / STD).transpose(2, 0, 1)[None]


def derle(a, araclar):
    if a.cikti.exists():
        shutil.rmtree(a.cikti)
    a.cikti.mkdir(parents=True)
    kalibrasyon = sorted((a.veri / 'egitim').glob('*.png'))[: a.kalibrasyon]
    secenek = {
        'tidl_tools_path': araclar,
        'artifacts_folder': str(a.cikti),
        'platform': 'J7',
        'version': '7.2',
        'tensor_bits': a.bit,
        'debug_level': 1,
        'max_num_subgraphs': 16,
        'accuracy_level': 1,
        'advanced_options:calibration_frames': len(kalibrasyon),
        'advanced_options:calibration_iterations': a.iterasyon,
        'advanced_options:output_feature_16bit_names_list': a.karma,
        'advanced_options:params_16bit_names_list': a.karma_param,
        'advanced_options:add_data_convert_ops': 3,
        # Kartın C7x yazılımı 11_00_00_00; araçlar 11_00_06_00 (destek ekibinin önerisi)
        'advanced_options:c7x_firmware_version': a.c7x_surum,
    }
    if a.cpu_katman:
        secenek['deny_list:layer_name'] = a.cpu_katman
    so = rt.SessionOptions()
    t0 = time.time()
    s = rt.InferenceSession(str(a.onnx), providers=['TIDLCompilationProvider', 'CPUExecutionProvider'],
                            provider_options=[secenek, {}], sess_options=so)
    ad = s.get_inputs()[0].name
    for y in kalibrasyon:
        s.run(None, {ad: girdi(y)})
    del s
    print(f'derleme bitti: {time.time() - t0:.0f} sn, kalibrasyon={len(kalibrasyon)} kare')


def test_yollari(a):
    yollar = sorted((a.veri / 'test' / 'goruntuler').glob('*.png'))
    if a.sinir:
        # sağlam ve hatalı örneklerden dengeli alt küme
        saglam = [y for y in yollar if y.name.startswith('saglam_')][: a.sinir // 2]
        hatali = [y for y in yollar if y.name.startswith('hata_')][: a.sinir // 2]
        yollar = saglam + hatali
    return yollar


def ham_haritalar(a, araclar, yollar):
    """TIDL öykünmesi/kart üzerinde 56x56 ham anomali haritaları."""
    s = rt.InferenceSession(str(a.onnx), providers=['TIDLExecutionProvider', 'CPUExecutionProvider'],
                            provider_options=[{'artifacts_folder': str(a.cikti), 'tidl_tools_path': araclar,
                                               'debug_level': 0}, {}],
                            sess_options=rt.SessionOptions())
    ad = s.get_inputs()[0].name
    return np.stack([s.run(None, {ad: girdi(y)})[0][0, 0] for y in yollar])


def olc(a, araclar):
    import subprocess
    import sys
    yollar = test_yollari(a)
    if a.parca:
        # paralel ölçümün bir parçası: yalnızca ham haritaları kaydet
        i, n = (int(v) for v in a.parca.split('/'))
        np.save(a.cikti / f'parca_{i}.npy', ham_haritalar(a, araclar, yollar[i::n]))
        return None
    t0 = time.time()
    n = max(1, min(a.paralel, len(yollar)))
    if n == 1:
        ham = ham_haritalar(a, araclar, yollar)
    else:
        # PC öykünmesi tek çekirdek kullanıyor: görüntüler n ayrı sürece bölünür (her süreç kendi TIDL oturumu)
        argv = [x for x in sys.argv if x != '--yalniz-test']
        surecler = [subprocess.Popen([sys.executable, *argv, '--yalniz-test', '--parca', f'{i}/{n}'])
                    for i in range(n)]
        assert all(p.wait() == 0 for p in surecler), 'paralel ölçüm sürecinden biri başarısız'
        parcalar = [np.load(a.cikti / f'parca_{i}.npy') for i in range(n)]
        ham = np.empty((len(yollar), *parcalar[0].shape[1:]), np.float32)
        for i, p in enumerate(parcalar):
            ham[i::n] = p
            (a.cikti / f'parca_{i}.npy').unlink()
    np.savez_compressed(a.cikti / 'haritalar.npz', ham=ham, adlar=np.array([y.name for y in yollar]))
    maskeler = np.stack([np.array(Image.open(a.veri / 'test' / 'maskeler' / y.name)) for y in yollar])
    sonuc = degerlendir(np.stack([haritayi_buyut(h) for h in ham]), maskeler)
    sonuc.update(bit=a.bit, karma=a.karma, cpu_katman=a.cpu_katman, ornek=len(yollar),
                 kalibrasyon=a.kalibrasyon, iterasyon=a.iterasyon, paralel=n,
                 olcum_suresi_dk=round((time.time() - t0) / 60, 1))
    return sonuc


def alt_grafik_ozeti(klasor, onnx_yolu):
    """Hangi düğümlerin hızlandırıcıya gittiğini özetler (README'deki 'hızlandırıcı / CPU' bölümü için)."""
    izinli = klasor / 'allowedNode.txt'
    if not izinli.exists():
        return {}
    # Biçim: alt grafik sayısı, ardından her alt grafik için düğüm sayısı + düğüm indisleri
    t = [int(v) for v in izinli.read_text().split()]
    if not t:
        return {}
    sayilar, i = [], 1
    for _ in range(t[0]):
        sayilar.append(t[i])
        i += 1 + t[i]
    import onnx
    toplam = len(onnx.load(str(onnx_yolu)).graph.node)
    return {'alt_grafik_sayisi': t[0], 'hizlandiricidaki_dugum_sayisi': sum(sayilar),
            'cpu_dugum_sayisi': toplam - sum(sayilar)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx', required=True, type=Path)
    p.add_argument('--veri', required=True, type=Path)
    p.add_argument('--cikti', required=True, type=Path)
    p.add_argument('--bit', type=int, default=8, choices=[8, 16])
    p.add_argument('--karma', default='', help='16 bit tutulacak katman çıktı adları (virgülle)')
    p.add_argument('--karma-param', default='', help='16 bit tutulacak parametreli katman adları')
    p.add_argument('--cpu-katman', default='', help='hızlandırıcıya verilmeyecek düğüm adları (virgülle; deny_list)')
    p.add_argument('--kalibrasyon', type=int, default=20,
                   help='kart_uyumlu.py çıktısında 1 olmalı (fazlasında 11_00_06_00 derleyicisi çöküyor)')
    p.add_argument('--iterasyon', type=int, default=5)
    p.add_argument('--c7x-surum', default='11_00_00_00', help='kartın C7x yazılım sürümü')
    p.add_argument('--sinir', type=int, default=0, help='testte en fazla bu kadar örnek (0 = hepsi)')
    p.add_argument('--yalniz-test', action='store_true')
    p.add_argument('--paralel', type=int, default=6, help='ölçümde paralel süreç sayısı (PC öykünmesi)')
    p.add_argument('--parca', default='', help=argparse.SUPPRESS)   # iç kullanım: "i/n"
    a = p.parse_args()

    araclar = os.environ['TIDL_TOOLS_PATH']
    if not a.yalniz_test:
        derle(a, araclar)
        # TIDL derleme ve çıkarım aynı süreçte çalışınca (TIOVX yeniden başlatma) çöküyor:
        # ölçüm ayrı bir süreçte yapılır.
        import subprocess
        import sys
        sys.exit(subprocess.call([sys.executable, *sys.argv, '--yalniz-test']))
    sonuc = olc(a, araclar)
    if sonuc is None:   # paralel parça
        return
    sonuc.update(alt_grafik_ozeti(a.cikti, a.onnx))
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    (a.cikti / 'metrikler.json').write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
