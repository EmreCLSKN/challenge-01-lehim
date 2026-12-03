"""ONNX modelindeki, kartın TIDL çalışma zamanında yanlış hesaplanan evrişimleri birebir eşdeğer biçimlere çevirir.

Kartta (T3-GEM-O1, C7x yazılımı 11_00_00_00) adım 1 evrişimler yalnızca TEK boyutlu çekirdekte ve dolgu
0 ya da (k-1)/2 iken doğru hesaplanıyor. 4x4, 8x8 gibi çift çekirdekler ve 5x5 p1 gibi ara dolgular
yanlış sonuç veriyor. PC'deki TIDL öykünmesi bu hatayı göstermiyor; mikro testler ve katman katman
karşılaştırma için bkz. README "Kartta doğrulama". Adım 2 çift çekirdekler (2x2 s2, 4x4 s2 p1) doğru.

Dönüşüm (ağırlıklar değişmez, sayısal sonuç birebir aynı):
  1. Girişin sol-üst kırpması (ortak.KIRP, Slice zinciri) kaldırılır, evrişim tam görüntüyü alır.
     Dolgusuz evrişim ve AvgPool zinciri sol-üste dayalıdır; fazla son satır ve sütunlar öndekileri
     değiştirmez.
  2. Dolgusuz, adım 1, çift k'li her evrişim (k+1)x(k+1) olur: ağırlık sol-üst köşeye konur, kalan
     satır/sütun sıfırdır, dolgu 0 kalır. Çıktı bir satır/sütun kısalır.
  3. Bu kısalma yüzünden çıktısı özgün boyutun altına düşen evrişim (dalın sonuncusu) yerine
     dolgu k/2 ile hesaplanır ve ardından [k/2, k/2+özgün boyut) aralığında kırpılır (iki tek eksenli
     Slice; TIDL Slice'ı tek eksen ister).
  4. Dönüştürülemeyen ve kartta yanlış hesaplanan evrişimler (ör. otokodlayıcının 8x8 darboğazı) ve
     eklenen Slice'lar CPU'ya bırakılır (deny_list).
Son olarak özgün ve dönüştürülmüş model CPU'da rastgele girdilerle karşılaştırılır; fark varsa betik
durur.

Kullanım (venv-tidl ya da onnx + onnxruntime olan herhangi bir ortam):
  python kart_uyumlu.py --onnx model.onnx --cikti kart/model.onnx \
      --cpu-katman "/Concat,/Add,/Add_1,/Mul,/toplayici/Conv"
Çıktı: kart/model.onnx ve kart/cpu_katman.txt (tidl_derle.py --cpu-katman için birleşik liste).
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt
from onnx import helper, numpy_helper, shape_inference


def ozellik(n, ad, varsayilan=None):
    for a in n.attribute:
        if a.name == ad:
            return list(a.ints) if a.ints else a.i
    return varsayilan


def ozellik_yaz(n, ad, degerler):
    for a in n.attribute:
        if a.name == ad:
            a.ints[:] = degerler
            return
    n.attribute.append(helper.make_attribute(ad, degerler))


def boyutlar(model):
    m = shape_inference.infer_shapes(model)
    b = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
         for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    return b


# Kartta mikro testlerle doğru bulunan adım 1 evrişimleri: (çekirdek, dolgu). Kural "tek k, dolgu 0 ya da
# (k-1)/2" gibi görünse de yalnız denenmiş boyutlara güvenilir (ör. 9x9 denenmedi).
KARTTA_DENENMIS = {(1, 0), (3, 0), (3, 1), (5, 0), (5, 2), (7, 3)}


def kartta_dogru(n):
    """Adım 2 evrişimler kartta doğru; adım 1'de yalnız KARTTA_DENENMIS biçimler."""
    k = ozellik(n, 'kernel_shape')
    s = ozellik(n, 'strides', [1, 1])
    p = ozellik(n, 'pads', [0, 0, 0, 0])
    d = ozellik(n, 'dilations', [1, 1])
    if any(v != 1 for v in s):
        return True
    return len(set(k)) == 1 and len(set(p)) == 1 and d == [1, 1] and (k[0], p[0]) in KARTTA_DENENMIS


def girdi_kirpmasini_kaldir(g):
    """Grafik girdisinin sol-üst kırpmasını (başlangıcı 0 olan Slice zinciri) atlayıp evrişime tam girdiyi verir."""
    giris = g.input[0].name
    init = {i.name: i for i in g.initializer}
    ureten = {o: n for n in g.node for o in n.output}

    def kaynak(t):
        """t, grafik girdisinin yalnız sol-üst kırpması ise girdinin adını döndürür."""
        while t != giris:
            n = ureten.get(t)
            if n is None or n.op_type not in ('Slice', 'Identity'):
                return None
            if n.op_type == 'Slice':
                bas = numpy_helper.to_array(init[n.input[1]]).ravel()
                adim = numpy_helper.to_array(init[n.input[4]]).ravel() if len(n.input) > 4 else [1]
                if any(int(v) != 0 for v in bas) or any(int(v) != 1 for v in adim):
                    return None
            t = n.input[0]
        return t

    degisen = []
    for n in g.node:
        if n.op_type == 'Conv' and n.input[0] != giris and kaynak(n.input[0]) == giris:
            n.input[0] = giris
            degisen.append(n.name)
    return degisen


def olu_dugumleri_sil(g):
    while True:
        kullanilan = {i for n in g.node for i in n.input} | {o.name for o in g.output}
        kalan = [n for n in g.node if any(o in kullanilan for o in n.output)]
        if len(kalan) == len(g.node):
            kullanilan = {i for n in g.node for i in n.input}
            ilk = [i for i in g.initializer if i.name in kullanilan]
            del g.initializer[:]
            g.initializer.extend(ilk)
            return
        del g.node[:]
        g.node.extend(kalan)


def donustur(model):
    g = model.graph
    ozgun = boyutlar(model)
    del g.value_info[:]   # eski boyut kayıtları yeni boyut çıkarımıyla çakışmasın
    rapor =[f'girdi kırpması kaldırıldı: {ad}' for ad in girdi_kirpmasini_kaldir(g)]
    olu_dugumleri_sil(g)
    init = {i.name: i for i in g.initializer}
    eklenen_slice = []
    for n in list(g.node):
        if n.op_type != 'Conv':
            continue
        k = ozellik(n, 'kernel_shape')
        if (any(v != 1 for v in ozellik(n, 'strides', [1, 1])) or any(ozellik(n, 'pads', [0, 0, 0, 0]))
                or len(set(k)) != 1 or k[0] % 2):
            continue
        k = k[0]
        if (k + 1, 0) not in KARTTA_DENENMIS:
            continue   # karşılığı kartta denenmemiş: CPU'ya kalır
        W = numpy_helper.to_array(init[n.input[1]])
        W2 = np.zeros((*W.shape[:2], k + 1, k + 1), W.dtype)
        W2[:, :, :k, :k] = W
        init[n.input[1]].CopyFrom(numpy_helper.from_array(W2, n.input[1]))
        ozellik_yaz(n, 'kernel_shape', [k + 1, k + 1])
        ozellik_yaz(n, 'pads', [0, 0, 0, 0])
        hedef = ozgun[n.output[0]]
        yeni = boyutlar(model)[n.output[0]]
        if yeni[2] >= hedef[2] and yeni[3] >= hedef[3]:
            rapor.append(f'{n.name}: {k}x{k} -> {k + 1}x{k + 1} p0 (çıktı {yeni[2]}x{yeni[3]})')
            continue
        # Çıktı kısa kaldı: dolgu k/2 ile tam boy hesapla, [k/2, k/2 + özgün) aralığını kırp
        d = k // 2
        ozellik_yaz(n, 'pads', [d] * 4)
        cikis = n.output[0]
        n.output[0] = cikis + '_tam'
        onceki = n.output[0]
        dugumler = []
        for eksen in (2, 3):
            ad = f'{n.name}_kes{eksen}'
            for son, deger in (('_b', d), ('_s', d + hedef[eksen]), ('_e', eksen)):
                g.initializer.append(numpy_helper.from_array(np.array([deger], np.int64), f'{cikis}{son}{eksen}'))
            hedef_ad = cikis if eksen == 3 else f'{cikis}_y{eksen}'
            dugumler.append(helper.make_node('Slice', [onceki, f'{cikis}_b{eksen}', f'{cikis}_s{eksen}',
                                                       f'{cikis}_e{eksen}'], [hedef_ad], name=ad))
            onceki = hedef_ad
            eklenen_slice.append(ad)
        i = list(g.node).index(n)
        for j, yeni_dugum in enumerate(dugumler):
            g.node.insert(i + 1 + j, yeni_dugum)
        rapor.append(f'{n.name}: {k}x{k} -> {k + 1}x{k + 1} p{d} + kırpma [{d}:{d + hedef[2]}] (son evrişim)')
    del g.value_info[:]
    model = shape_inference.infer_shapes(model)
    cpu = [n.name for n in model.graph.node if n.op_type == 'Conv' and not kartta_dogru(n)]
    for ad in cpu:
        rapor.append(f'{ad}: kartta yanlış hesaplanır, dönüştürülemedi -> CPU')
    return model, cpu + eklenen_slice, rapor


def esdegerlik(ozgun, yeni, ornek=3):
    s0 = rt.InferenceSession(ozgun.SerializeToString(), providers=['CPUExecutionProvider'])
    s1 = rt.InferenceSession(yeni.SerializeToString(), providers=['CPUExecutionProvider'])
    giris = s0.get_inputs()[0]
    sekil = [d if isinstance(d, int) else 1 for d in giris.shape]
    rng = np.random.default_rng(0)
    en_buyuk = 0.0
    for _ in range(ornek):
        x = rng.normal(size=sekil).astype(np.float32)
        y0 = s0.run(None, {giris.name: x})[0]
        y1 = s1.run(None, {s1.get_inputs()[0].name: x})[0]
        assert y0.shape == y1.shape, f'çıktı boyutu değişti: {y0.shape} -> {y1.shape}'
        en_buyuk = max(en_buyuk, float(np.abs(y0 - y1).max() / (1.0 + np.abs(y0).max())))
    return en_buyuk


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--onnx', required=True, type=Path)
    p.add_argument('--cikti', required=True, type=Path, help='dönüştürülmüş model.onnx')
    p.add_argument('--cpu-katman', default='', help='ayrıca CPU\'ya bırakılacak düğümler (virgülle)')
    a = p.parse_args()

    ozgun = onnx.load(str(a.onnx))
    model, cpu, rapor = donustur(onnx.load(str(a.onnx)))
    print('\n'.join(rapor))
    fark = esdegerlik(ozgun, model)
    print(f'CPU eşdeğerliği: en büyük göreli fark {fark:.2e}')
    assert fark < 1e-5, 'dönüştürülmüş model özgünüyle aynı sonucu vermiyor'
    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(a.cikti))
    onnx.checker.check_model(str(a.cikti))
    liste = [x for x in a.cpu_katman.split(',') if x] + cpu
    (a.cikti.parent / 'cpu_katman.txt').write_text(','.join(liste) + '\n')
    print(f'kaydedildi: {a.cikti}\nCPU düğümleri ({len(liste)}): {",".join(liste)}')


if __name__ == '__main__':
    main()
