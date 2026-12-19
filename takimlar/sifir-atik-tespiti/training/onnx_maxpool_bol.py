"""5x5 (stride 1) MaxPool katmanlarını art arda iki 3x3 MaxPool'a çevirir.

TIDL (C7x) 5x5/stride-1 MaxPool'u desteklemez; YOLOv8'in SPPF bloğunda üç tane vardır.
Stride 1 için max(5x5) = max(3x3) ardışık iki kez, yani çıktı birebir aynıdır.
Kullanım: python onnx_maxpool_bol.py girdi.onnx cikti.onnx
"""
import sys

import onnx
from onnx import helper


def donustur(girdi, cikti):
    m = onnx.load(girdi)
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
    onnx.checker.check_model(m)
    onnx.save(m, cikti)
    print(f"{sayac} MaxPool 5x5 -> 2x(3x3) çevrildi: {cikti}")


if __name__ == "__main__":
    donustur(sys.argv[1], sys.argv[2])
