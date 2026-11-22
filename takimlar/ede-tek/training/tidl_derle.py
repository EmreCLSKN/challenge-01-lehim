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


def olc(a, araclar):
    s = rt.InferenceSession(str(a.onnx), providers=['TIDLExecutionProvider', 'CPUExecutionProvider'],
                            provider_options=[{'artifacts_folder': str(a.cikti), 'tidl_tools_path': araclar,
                                               'debug_level': 0}, {}],
                            sess_options=rt.SessionOptions())
    ad = s.get_inputs()[0].name
    test = a.veri / 'test'
    yollar = sorted((test / 'goruntuler').glob('*.png'))
    if a.sinir:
        # sağlam ve hatalı örneklerden dengeli alt küme
        saglam = [y for y in yollar if y.name.startswith('saglam_')][: a.sinir // 2]
        hatali = [y for y in yollar if y.name.startswith('hata_')][: a.sinir // 2]
        yollar = saglam + hatali
    haritalar, maskeler = [], []
    for y in yollar:
        h = s.run(None, {ad: girdi(y)})[0][0, 0]
        haritalar.append(haritayi_buyut(h))
        maskeler.append(np.array(Image.open(test / 'maskeler' / y.name)))
    sonuc = degerlendir(np.stack(haritalar), np.stack(maskeler))
    sonuc.update(bit=a.bit, karma=a.karma, ornek=len(yollar))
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
    p.add_argument('--kalibrasyon', type=int, default=20)
    p.add_argument('--iterasyon', type=int, default=5)
    p.add_argument('--sinir', type=int, default=0, help='testte en fazla bu kadar örnek (0 = hepsi)')
    p.add_argument('--yalniz-test', action='store_true')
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
    sonuc.update(alt_grafik_ozeti(a.cikti, a.onnx))
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))
    (a.cikti / 'metrikler.json').write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
