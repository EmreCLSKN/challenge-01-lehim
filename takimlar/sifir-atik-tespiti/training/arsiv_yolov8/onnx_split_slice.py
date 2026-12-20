"""ONNX'teki Split düğümlerini Slice'a çevirir (TIDL bazı Split biçimlerini optimize edemeyebilir).
Kullanım: python onnx_split_slice.py girdi.onnx cikti.onnx"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


def donustur(girdi, cikti):
    m = shape_inference.infer_shapes(onnx.load(girdi))
    boyut = {}
    for vi in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input):
        boyut[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    yeni, sayac = [], 0
    for n in m.graph.node:
        if n.op_type != "Split":
            yeni.append(n)
            continue
        oz = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        girdi_boyut = boyut[n.input[0]]
        eksen = oz.get("axis", 0)
        eksen = eksen % len(girdi_boyut)
        boyutlar = [boyut[o][eksen] for o in n.output]
        bas = 0
        for i, (o, b) in enumerate(zip(n.output, boyutlar)):
            ad = f"{n.name}_s{i}"
            tens = {
                k: numpy_helper.from_array(np.array(v, dtype=np.int64), f"{ad}_{k}")
                for k, v in dict(st=[bas], en=[bas + b], ax=[eksen]).items()
            }
            m.graph.initializer.extend(tens.values())
            yeni.append(helper.make_node(
                "Slice", [n.input[0], f"{ad}_st", f"{ad}_en", f"{ad}_ax"], [o], name=ad))
            bas += b
        sayac += 1
    del m.graph.node[:]
    m.graph.node.extend(yeni)
    onnx.checker.check_model(m)
    onnx.save(m, cikti)
    print(f"{sayac} Split -> Slice çevrildi: {cikti}")


if __name__ == "__main__":
    donustur(sys.argv[1], sys.argv[2])
