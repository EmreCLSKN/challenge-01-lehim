"""Ultralytics YOLOv8 ONNX'ini TIDL (C7x) için hazırlar.

1. SPPF'teki 5x5 (stride 1) MaxPool'ları art arda iki 3x3 MaxPool'a çevirir (çıktı aynı).
2. Başlığın kodlama kısmını (DFL softmax/Transpose/Slice/Concat) atar; model altı ham çıktı verir:
   her ölçekte kutu (64 kanal) ve sınıf (nc kanal) konv çıktıları. Bu kısım TIDL'de derlenir;
   kodlama, sigmoid ve NMS CPU'da src/cikarim.py içinde yapılır.

Kullanım: python onnx_tidl_hazirla.py girdi.onnx cikti.onnx
"""
import re
import sys

import onnx
from onnx import helper, utils


def maxpool_bol(m):
    yeni, sayac = [], 0
    for n in m.graph.node:
        oz = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        if n.op_type == "MaxPool" and list(oz.get("kernel_shape", [])) == [5, 5] \
                and list(oz.get("strides", [1, 1])) == [1, 1]:
            ara = n.output[0] + "_3x3_ara"
            ortak = dict(kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1])
            yeni.append(helper.make_node("MaxPool", [n.input[0]], [ara], name=n.name + "_a", **ortak))
            yeni.append(helper.make_node("MaxPool", [ara], [n.output[0]], name=n.name + "_b", **ortak))
            sayac += 1
        else:
            yeni.append(n)
    del m.graph.node[:]
    m.graph.node.extend(yeni)
    return sayac


def ham_cikti_adlari(m):
    cikislar = {o for n in m.graph.node for o in n.output}
    kutu = [f"/model.22/cv2.{i}/cv2.{i}.2/Conv_output_0" for i in range(3)]
    sinif = [f"/model.22/cv3.{i}/cv3.{i}.2/Conv_output_0" for i in range(3)]
    eksik = [a for a in kutu + sinif if a not in cikislar]
    if eksik:
        adaylar = sorted(o for o in cikislar if re.match(r"/model\.\d+/cv[23]\.\d/.*Conv_output_0", o))
        sys.exit(f"Beklenen çıktı adları modelde yok: {eksik}\nAday konv çıktıları: {adaylar[-20:]}")
    return kutu + sinif


def main(girdi, cikti):
    m = onnx.load(girdi)
    print(f"{maxpool_bol(m)} MaxPool 5x5 -> 2x(3x3)")
    ara = cikti + ".ara.onnx"
    onnx.save(m, ara)
    adlar = ham_cikti_adlari(m)
    giris = m.graph.input[0].name
    utils.extract_model(ara, cikti, [giris], adlar)
    k = onnx.load(cikti)
    onnx.checker.check_model(k)
    print("Ham çıktılar:", [(o.name.split("/")[-2], [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in k.graph.output])
    print("Yazıldı:", cikti)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
