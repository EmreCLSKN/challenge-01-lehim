# dosya: giris_tamponu.py — v2 (giriş adları da 16 bit listesine): TIDL 11_00_00_00 için parçanın girişine etkisiz (x1) çarpım ekler
#
# Bu eski sürüm, grafik girişine doğrudan bağlı LayerNorm kalıbını tanımayıp 4 düğümü işlemciye atıyor. Araya bir işlem
# girince tanıyor. Hesap değişmez (1 ile çarpım).
# DİKKAT: tampon eklenince TIDL grafik girişini 8 bite çeviriyor (aralık 274 iken adım 4 -> 5 dB). Döndürülen listede
# girişin kendi adı da var; output_feature_16bit_names_list'e ikisi birlikte verilmeli.
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def add_buffer(source, target, names=("girdi", "sorgu")):
    model = onnx.load(source)
    graph = model.graph
    new_nodes = []
    for value in graph.input:
        if value.name not in names:
            continue
        shape = [d.dim_value for d in value.type.tensor_type.shape.dim]
        one, buffered = f"{value.name}_bir", f"{value.name}_tampon"
        graph.initializer.append(numpy_helper.from_array(np.ones((1, 1, shape[-1]), np.float32), one))
        for node in graph.node:
            for position, name in enumerate(node.input):
                if name == value.name:
                    node.input[position] = buffered
        new_nodes.append(helper.make_node("Mul", [value.name, one], [buffered], name=f"/{buffered}"))
        graph.value_info.append(helper.make_tensor_value_info(buffered, onnx.TensorProto.FLOAT, shape))
    old = list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes + old)
    onnx.checker.check_model(model)
    onnx.save(model, target)
    return [n.input[0] for n in new_nodes] + [n.output[0] for n in new_nodes]


if __name__ == "__main__":
    print(",".join(add_buffer(sys.argv[1], sys.argv[2])))
