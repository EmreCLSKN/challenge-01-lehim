"""ReLU YOLOv8'i (n/s/m; DFL'li reg_max=16 ya da DFL'siz reg_max=1) NMS dahil hizlandirici icin hazirlar: TIDL OD meta-arch tur 8 (YOLO-V8).

Ne yapar:
- Ultralytics'in TAM ONNX'ini alir (kesmez), 5x5 MaxPool -> iki 3x3
- Cikisin adini "detections" yapar
- 6 bas Conv'unu (3 kutu: 4 kanal, 3 sinif: 80 kanal) bulup TIDL prototxt'ini yazar
  (TIDL bu Conv'lardan sonrasini - kutu cozme, Sigmoid, NMS - kendi blogu ile hizlandiricida yapar)

Kullanim: python3 hazirla_meta8.py best_relu_rm1_s.onnx relu_s_meta8.onnx [guven_esigi]
Cikti: relu_s_meta8.onnx ve relu_s_meta8.prototxt
"""
import sys
import onnx
from onnx import helper, shape_inference

SRC, DST = sys.argv[1], sys.argv[2]
ESIK = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
PROTO = DST.rsplit(".", 1)[0] + ".prototxt"

m = onnx.load(SRC)
g = m.graph

# 1) 5x5 MaxPool -> iki 3x3
yeni, sayi = [], 0
for n in g.node:
    k = [a for a in n.attribute if a.name == "kernel_shape"]
    if n.op_type == "MaxPool" and k and list(k[0].ints) == [5, 5]:
        ara = n.output[0] + "_ara"
        yeni.append(helper.make_node("MaxPool", [n.input[0]], [ara], name=n.name + "_a",
                                     kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
        yeni.append(helper.make_node("MaxPool", [ara], [n.output[0]], name=n.name + "_b",
                                     kernel_shape=[3, 3], strides=[1, 1], pads=[1, 1, 1, 1]))
        sayi += 1
        print("Degistirildi:", n.name)
    else:
        yeni.append(n)
assert sayi == 3, sayi
del g.node[:]
g.node.extend(yeni)

# 2) Cikis adini "detections" yap
assert len(g.output) == 1, [o.name for o in g.output]
eski = g.output[0].name
for n in g.node:
    for i, o in enumerate(n.output):
        if o == eski:
            n.output[i] = "detections"
    for i, x in enumerate(n.input):
        if x == eski:
            n.input[i] = "detections"
g.output[0].name = "detections"

# 3) Bas Conv'larini bul
m = shape_inference.infer_shapes(m)
sh = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.value_info}
kutu, sinif = {}, {}
for n in m.graph.node:
    if n.op_type == "Conv" and n.name.startswith("/model.22/") and n.name.endswith(".2/Conv"):
        s = sh[n.output[0]]
        (kutu if "/cv2." in n.name else sinif)[s[2]] = (n.output[0], s)
assert len(kutu) == 3 and len(sinif) == 3, (kutu, sinif)
KK = sorted({v[1][1] for v in kutu.values()})
assert len(KK) == 1 and KK[0] % 4 == 0, KK
print(f"Kutu dali {KK[0]} kanal -> reg_max {KK[0] // 4}" + ("  (DFL'li model: DFL'i TIDL kendisi yapacak)" if KK[0] > 4 else "  (DFL'siz model)"))
NC = list(sinif.values())[0][1][1]
olcekler = sorted(kutu, reverse=True)            # 80, 40, 20 (640 girdide)
S = m.graph.input[0].type.tensor_type.shape.dim[2].dim_value
for H in olcekler:
    print(f"Olcek {H}x{H}: kutu {kutu[H][0]} | sinif {sinif[H][0]}")

# 4) TIDL prototxt (TI'in yolov8_nano_lite ornegiyle ayni yapi)
satir = ['name: "yolo_v8"', "", "caffe_ssd {", '  name: "yolo_v8"', f"  in_width: {S}", f"  in_height: {S}", ""]
satir += [f'  class_input: "{sinif[H][0]}"' for H in olcekler] + [""]
satir += [f'  box_input: "{kutu[H][0]}"' for H in olcekler] + [""]
for H in olcekler:
    satir += [" head_param {", f'    input: "{sinif[H][0]}"', "  }"]
for H in olcekler:
    satir += [" head_param {", f'    input: "{kutu[H][0]}"', " }"]
satir += ["", "  detection_output_param {", f"    num_classes: {NC}", "    share_location: true",
          "    background_label_id: -1", "    nms_param {", "      nms_threshold: 0.45", "      top_k: 200", "    }",
          "    code_type: CODE_TYPE_DIST2BBOX", "    keep_top_k: 100", f"    confidence_threshold: {ESIK}", "  }",
          "  score_converter: SIGMOID", '  output: "detections"', "}"]
open(PROTO, "w").write("\n".join(satir) + "\n")

# Boyut bilgisini KORU (TIDL "Unknown input dimension" demesin)
del m.graph.value_info[:]
m = shape_inference.infer_shapes(m)
eksik = [n.name for n in m.graph.node for o in n.output
         if o not in {v.name for v in m.graph.value_info} and o not in {x.name for x in m.graph.output}]
print("Boyutu bilinmeyen tensor sayisi:", len(eksik), eksik[:5])
onnx.checker.check_model(m)
onnx.save(m, DST)
print("Kaydedildi:", DST, "ve", PROTO, f"| girdi {S}, {NC} sinif, esik {ESIK}")
