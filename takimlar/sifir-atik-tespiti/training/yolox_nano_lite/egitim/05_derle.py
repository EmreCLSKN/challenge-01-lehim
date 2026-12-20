"""YOLOX-lite ONNX modelini AM67A (J722S) C7x hizlandiricisi icin TIDL ile derler.
Kullanim: 05_derle.py <model.onnx> <model.prototxt> <kalibrasyon gorsel klasoru> <artifacts cikti klasoru> [kare=12] [iterasyon=12]
TIDL_TOOLS_PATH ve LD_LIBRARY_PATH tidl_tools klasorunu gostermelidir. Surum: araclar 11_00_06_00, firmware 11_00_00_00."""
import sys, os, glob, random, shutil, struct, time
import numpy as np, onnx, onnxruntime as rt
from PIL import Image
model, proto, kal, cikti = sys.argv[1:5]; kare = int(sys.argv[5]) if len(sys.argv) > 5 else 12; it = int(sys.argv[6]) if len(sys.argv) > 6 else 12
shutil.rmtree(cikti, ignore_errors=True); os.makedirs(cikti)
onnx.shape_inference.infer_shapes_path(model, model)
def hazirla(f, n=416):
    im = Image.open(f).convert('RGB'); w, h = im.size; r = min(n / w, n / h)
    k = np.full((n, n, 3), 114, np.uint8); y = np.asarray(im.resize((int(w * r + .5), int(h * r + .5)), Image.BILINEAR)); k[:y.shape[0], :y.shape[1]] = y
    return k[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)          # BGR, 0-255, sol ust hizali
secenek = {'tidl_tools_path': os.environ['TIDL_TOOLS_PATH'], 'artifacts_folder': cikti, 'platform': 'J7', 'version': '7.2',
  'tensor_bits': 8, 'debug_level': 0, 'max_num_subgraphs': 16, 'accuracy_level': 1, 'ti_internal_nc_flag': 1601,
  'advanced_options:calibration_frames': kare, 'advanced_options:calibration_iterations': it,
  'advanced_options:quantization_scale_type': 4, 'advanced_options:add_data_convert_ops': 3, 'advanced_options:c7x_firmware_version': '11_00_00_00',
  'object_detection:meta_layers_names_list': proto, 'object_detection:meta_arch_type': 6}
# TI'in bu model icin resmi ayari: ilk evrisim + 9 bas evrisimi 16 bit. Adlar grafikten bulunur (BIT16=0 ile kapatilir).
if os.environ.get('BIT16', '1') == '1':
    import re
    gr = onnx.load(model).graph; bas = re.findall(r'yolo_param \{\s+input: "(\w+)"', open(proto).read())
    cc = {n.output[0]: list(n.input) for n in gr.node if n.op_type == 'Concat'}; ilk = next(n.output[0] for n in gr.node if n.op_type == 'Conv')
    ad16 = [ilk] + [x for b in bas for x in cc[b]]; assert len(ad16) == 10, ad16
    secenek['advanced_options:output_feature_16bit_names_list'] = ', '.join(ad16); print('16 bit:', ad16)
fs = sorted(glob.glob(kal + '/**/*.jpg', recursive=True)); random.Random(0).shuffle(fs); fs = fs[:kare]; assert len(fs) == kare, len(fs)
so = rt.SessionOptions(); so.log_severity_level = 3; t = time.time()
s = rt.InferenceSession(model, providers=['TIDLCompilationProvider', 'CPUExecutionProvider'], provider_options=[secenek, {}], sess_options=so)
g = s.get_inputs()[0]; print('giris', g.name, g.shape, g.type, [(o.name, o.shape) for o in s.get_outputs()])
for f in fs: s.run(None, {g.name: hazirla(f).astype(np.uint8 if 'uint8' in g.type else np.float32)})
del s
for b in sorted(glob.glob(cikti + '/*_tidl_net.bin')):
    v = struct.unpack('<I', open(b, 'rb').read(4))[0]; print(os.path.basename(b), hex(v), 'UYUMLU' if v == 0x20250429 else 'FIRMWARE ILE UYUMSUZ')
print(sorted(os.listdir(cikti)), f'{time.time()-t:.0f}s')
