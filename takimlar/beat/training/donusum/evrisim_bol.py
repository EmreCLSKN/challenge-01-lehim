# dosya: evrisim_bol.py — v1: büyük 1x1 evrişimleri çıkış kanalına göre böler (hesap birebir aynı), C7x'te hızlanır
#
# Neden: 1024x1024'lük evrişimin 1 MB'lık ağırlığı C7x'in 2 MB'lık hızlı belleğinde boş yere sığmayınca TIDL onu doğrudan DDR'dan okuyor:
# 1,0 ms yerine 4-5 ms. Yarım boy bloklar sığıyor. Çıktılar kanal ekseninde birleştirilir.
import numpy as np
from onnx import helper, numpy_helper


def split_convs(model, rule):
    """rule(giriş kanalı, çıkış kanalı) -> kaç parça. Parçalar Concat(axis=1) ile birleşir; sonuç adı korunur."""
    graph, nodes, changed = model.graph, [], 0
    weights = {item.name: item for item in graph.initializer}
    for node in graph.node:
        pieces = 1
        if node.op_type == "Conv":
            weight = numpy_helper.to_array(weights[node.input[1]])
            pieces = rule(weight.shape[1], weight.shape[0])
        if pieces == 1:
            nodes.append(node)
            continue
        bias = numpy_helper.to_array(weights[node.input[2]]) if len(node.input) > 2 else None
        outputs = []
        for number, part in enumerate(np.array_split(np.arange(weight.shape[0]), pieces)):
            # Ad düğümün çıktısından üretilir: aynı sabiti birden çok evrişim paylaşıyor olabilir
            names = [node.input[0], f"{node.output[0]}_w{number}"] + ([f"{node.output[0]}_s{number}"] if bias is not None else [])
            graph.initializer.append(numpy_helper.from_array(weight[part], names[1]))
            if bias is not None:
                graph.initializer.append(numpy_helper.from_array(bias[part], names[2]))
            outputs.append(f"{node.output[0]}_b{number}")
            copy = helper.make_node("Conv", names, [outputs[-1]], name=f"{node.name}_b{number}")
            copy.attribute.extend(node.attribute)
            nodes.append(copy)
            shape = next(item for item in graph.value_info if item.name == node.output[0]).type.tensor_type.shape.dim
            graph.value_info.append(helper.make_tensor_value_info(outputs[-1], 1, [shape[0].dim_value, len(part), shape[2].dim_value, shape[3].dim_value]))
        nodes.append(helper.make_node("Concat", outputs, [node.output[0]], name=node.name + "_birlesim", axis=1))
        changed += 1
    del graph.node[:]
    graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    kept = [item for item in graph.initializer if item.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    return changed


def split_branches(model, pieces):
    """İleri besleme: genişlet (Conv) -> HardSwish -> daralt (Conv) zincirini baştan sona bağımsız kollara ayırır; kolların toplamı aynı sonucu
    verir. Eklenen toplamların adlarını döndürür (16 bit listesine konmalı)."""
    graph, sums = model.graph, []
    weights, makers, users = {item.name: item for item in graph.initializer}, {name: node for node in graph.node for name in node.output}, {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    remove, insert = set(), {}
    for act in [node for node in graph.node if node.op_type == "HardSwish"]:
        up, down = makers[act.input[0]], users[act.output[0]][0]
        assert up.op_type == down.op_type == "Conv" and len(users[act.output[0]]) == len(users[up.output[0]]) == 1
        wide, narrow = (numpy_helper.to_array(weights[node.input[1]]) for node in (up, down))
        up_bias, down_bias = numpy_helper.to_array(weights[up.input[2]]), numpy_helper.to_array(weights[down.input[2]])
        nodes, previous, size = [], None, [dim.dim_value for dim in next(item for item in graph.value_info if item.name == down.output[0]).type.tensor_type.shape.dim]
        for number, part in enumerate(np.array_split(np.arange(wide.shape[0]), pieces)):
            tag = f"{down.output[0]}_k{number}"
            for name, value in ((tag + "_w1", wide[part]), (tag + "_b1", up_bias[part]), (tag + "_w2", narrow[:, part]), (tag + "_b2", down_bias / pieces)):
                graph.initializer.append(numpy_helper.from_array(np.ascontiguousarray(value), name))
            first, second = helper.make_node("Conv", [up.input[0], tag + "_w1", tag + "_b1"], [tag + "_g"], name=tag + "/up"), helper.make_node("Conv", [tag + "_h", tag + "_w2", tag + "_b2"], [tag], name=tag + "/down")
            first.attribute.extend(up.attribute), second.attribute.extend(down.attribute)
            nodes += [first, helper.make_node("HardSwish", [tag + "_g"], [tag + "_h"], name=tag + "/act"), second]
            graph.value_info.extend([helper.make_tensor_value_info(tag + end, 1, [size[0], len(part), *size[2:]]) for end in ("_g", "_h")] + [helper.make_tensor_value_info(tag, 1, size)])
            if previous is not None:
                total = down.output[0] if number == pieces - 1 else tag + "_toplam"
                nodes.append(helper.make_node("Add", [previous, tag], [total], name=tag + "/toplam"))
                sums.append(total)
                if total != down.output[0]:
                    graph.value_info.append(helper.make_tensor_value_info(total, 1, size))
                previous = total
            else:
                previous = tag
        remove.update(id(node) for node in (up, act, down))
        insert[id(down)] = nodes
    result = []
    for node in graph.node:
        result += insert.get(id(node), [] if id(node) in remove else [node])
    result = [node for node in result]
    del graph.node[:]
    graph.node.extend(result)
    used = {name for node in result for name in node.input}
    kept = [item for item in graph.initializer if item.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    return sums
