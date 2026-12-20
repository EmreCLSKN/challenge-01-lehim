"""Eğitilmiş paketi tek bir ONNX grafiğine (BirlesikModel) aktarır ve FP32 doğruluğunu korur.

Kullanım: python onnx_aktar.py --paket ~/t3/ciktilar/pcb1/paket.pt --cikti ~/t3/ciktilar/pcb1/model.onnx
          [--rastgele]   (eğitilmiş paket olmadan, rastgele ağırlıklarla yalnızca operatör denetimi)
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

import ortak


def paket_yukle(yol=None, ae_tur='ozgun'):
    p = None if yol is None else torch.load(yol, map_location='cpu')
    if p is not None:
        ae_tur = p.get('ae_tur', 'ozgun')   # eski paketlerde alan yok: özgün AE
    og = ortak.pdn_small(ortak.KANAL)
    st = ortak.pdn_small(2 * ortak.KANAL)
    ae = ortak.AE_TURLERI[ae_tur](ortak.KANAL)
    if p is None:
        ort = torch.zeros(1, ortak.KANAL, 1, 1)
        std = torch.ones(1, ortak.KANAL, 1, 1)
        q = [0.0, 1.0, 0.0, 1.0]
    else:
        og.load_state_dict(p['ogretmen'])
        st.load_state_dict(p['ogrenci'])
        ae.load_state_dict(p['ae'])
        ort, std, q = p['ogr_ort'], p['ogr_std'], p['q']
    for m in (og, st, ae):
        m.eval()
    return og, st, ae, ort, std, q


def slice_tidl_uyumlu(model):
    """TIDL Slice katmanı tam 4 girdi (veri, starts, ends, axes) ve TEK eksen ister.
    Adımlar (steps) hep 1 ise beşinci girdi kaldırılır (ONNX varsayılanı 1, anlam değişmez);
    çok eksenli Slice, tek eksenli Slice zincirine bölünür."""
    g = model.graph
    sabit = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    # Adsız Slice'lara girdiyi üreten düğümden kararlı ad (ör. "/ae/ae.16/conv/Conv_slice"):
    # deny_list (--cpu-katman) bu adlarla verilir.
    uretici = {o: n.name for n in g.node for o in n.output}
    yeni = []
    for n in g.node:
        if n.op_type != 'Slice':
            yeni.append(n)
            continue
        if len(n.input) == 5:
            assert n.input[4] in sabit and (sabit[n.input[4]] == 1).all(), f'{n.name}: 1 olmayan adım'
        bas, son, eks = (sabit[n.input[i]] for i in (1, 2, 3))
        giris = n.input[0]
        for j in range(len(eks)):
            ad = f'{n.name or uretici.get(n.input[0], n.input[0]) + "_slice"}_eksen{int(eks[j])}'
            cikis = n.output[0] if j == len(eks) - 1 else ad + '_cikti'
            for son_ek, deger in (('bas', bas[j]), ('son', son[j]), ('eksen', eks[j])):
                g.initializer.append(numpy_helper.from_array(np.array([deger], np.int64), f'{ad}_{son_ek}'))
            yeni.append(onnx.helper.make_node('Slice', [giris, f'{ad}_bas', f'{ad}_son', f'{ad}_eksen'],
                                              [cikis], name=ad))
            giris = cikis
    del g.node[:]
    g.node.extend(yeni)
    onnx.checker.check_model(model)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--paket', type=Path)
    a.add_argument('--cikti', required=True, type=Path)
    a.add_argument('--rastgele', action='store_true')
    a.add_argument('--opset', type=int, default=11)
    a.add_argument('--ae', default='ozgun', choices=sorted(ortak.AE_TURLERI),
                   help='--rastgele için otokodlayıcı türü (paketten yüklenirken paketteki tür kullanılır)')
    a = a.parse_args()

    og, st, ae, ort, std, q = paket_yukle(None if a.rastgele else a.paket, a.ae)
    model = ortak.BirlesikModel(og, st, ae, ort, std, q).eval()

    # Katlanmış grafik özgün hesapla aynı sonucu vermeli
    x = torch.randn(1, 3, ortak.GORUNTU, ortak.GORUNTU)
    with torch.no_grad():
        ref, _, _ = ortak.tahmin(x, og, st, ae, ort, std, q=q)
        out = model(x)
    fark = (ref - out).abs().max().item()
    print(f'katlama farkı (max |ref - birlesik|): {fark:.2e}')
    assert fark < 1e-3 * max(1.0, ref.abs().max().item()), 'katlama hatalı'

    a.cikti.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, x, str(a.cikti), opset_version=a.opset,
                      input_names=['goruntu'], output_names=['anomali_haritasi'],
                      do_constant_folding=True)
    # Sadeleştirme zorunlu: TIDL, Resize boyutlarını hesaplayan Shape/Slice/Concat zincirlerini
    # içeren grafiği içe aktaramıyor ("could not sort onnx graph in topological order").
    from onnxsim import simplify
    sade, ok = simplify(onnx.load(str(a.cikti)))
    assert ok, 'onnxsim sadeleştirmesi doğrulanamadı'
    slice_tidl_uyumlu(sade)
    sade = onnx.shape_inference.infer_shapes(sade)
    onnx.save(sade, str(a.cikti))

    g = onnx.load(str(a.cikti)).graph
    turler = {}
    for n in g.node:
        turler[n.op_type] = turler.get(n.op_type, 0) + 1
    print('ONNX operatörleri:', dict(sorted(turler.items())))
    dinamik = {'Shape', 'Gather', 'Constant'} & set(turler)
    assert not dinamik, f'grafikte dinamik şekil işlemleri kaldı: {dinamik}'
    # TIDL 11.00.06 içe aktarıcısı girdi listesi aynı olan düğümlerde topolojik sıralamada çöküyor
    # (yalnızca değişken tensörler; Resize'ın boş roi/scales sabitini iki kez kullanması zararsız)
    sabitler = {i.name for i in g.initializer}
    girdiler = [tuple(i for i in n.input if i not in sabitler) for n in g.node]
    cok = [i for i in girdiler if len(i) > 1]
    assert len(set(cok)) == len(cok), 'aynı girdili iki düğüm var (TIDL içe aktaramaz)'
    assert all(len(set(i)) == len(i) for i in girdiler), 'aynı tensörü iki kez alan düğüm var'
    assert 'Sub' not in turler, 'iki değişkenli Sub TIDL\'de CPU\'ya düşer'

    import onnxruntime as rt
    s = rt.InferenceSession(str(a.cikti), providers=['CPUExecutionProvider'])
    o = s.run(None, {'goruntu': x.numpy()})[0]
    print(f'onnxruntime farkı: {np.abs(o - out.numpy()).max():.2e}')
    print('kaydedildi:', a.cikti)


if __name__ == '__main__':
    main()
