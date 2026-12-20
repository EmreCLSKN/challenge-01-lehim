"""DFL'siz YOLOv8'i NMS dahil hizlandirici icin derler: TIDL meta-arch tur 8 (PC, tidl-env).
Once hazirla_meta8.py ile .onnx ve .prototxt uretilir.
Kalibrasyon girdisi Ultralytics gibi: RGB, oran korunarak ortalanmis letterbox (114), float /255.

Kullanim: python3 compile_meta8.py <model.onnx> <model.prototxt> <cikis_klasoru> [ti|basit]
  ti    (varsayilan): TI'in YOLOX ayarlari (kanal basina olcek, quantization_scale_type 4)
  basit: calisan rm1 modelleriyle ayni sade ayar (tek olcek, quantization_scale_type 0)
  cikis_klasoru icinde model/ ve artifacts/ olusur; karta oldugu gibi kopyalanir.
Kalibrasyon resimleri: calib/*.jpg
"""
import glob, os, shutil, sys
import cv2
import numpy as np
import onnxruntime as ort

ONNX, PROTO, CIKIS = sys.argv[1], sys.argv[2], sys.argv[3]
MOD = sys.argv[4] if len(sys.argv) > 4 else "ti"
assert MOD in ("ti", "basit"), MOD
print("Ayar:", MOD, flush=True)
if os.path.exists(CIKIS):
    raise SystemExit(f"'{CIKIS}' zaten var. Once: rm -rf {CIKIS}")
os.makedirs(os.path.join(CIKIS, "model")); os.makedirs(os.path.join(CIKIS, "artifacts"))
shutil.copy(ONNX, os.path.join(CIKIS, "model")); shutil.copy(PROTO, os.path.join(CIKIS, "model"))
model = os.path.join(CIKIS, "model", os.path.basename(ONNX))
proto = os.path.join(CIKIS, "model", os.path.basename(PROTO))
art = os.path.join(CIKIS, "artifacts")
resimler = sorted(glob.glob("calib/*.jpg"))
print(f"{len(resimler)} kalibrasyon resmi", flush=True)

opt = {
    "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
    "artifacts_folder": art,
    "tensor_bits": 8,
    "accuracy_level": 1,
    "debug_level": 1,
    "advanced_options:calibration_frames": len(resimler),
    "advanced_options:calibration_iterations": 5,
    "advanced_options:quantization_scale_type": 4,
    "advanced_options:high_resolution_optimization": 0,
    "advanced_options:pre_batchnorm_fold": 1,
    "advanced_options:activation_clipping": 1,
    "advanced_options:weight_clipping": 1,
    "advanced_options:bias_calibration": 1,
    "advanced_options:add_data_convert_ops": 3,
    "object_detection:meta_arch_type": 8,
    "object_detection:confidence_threshold": 0.01,
    "object_detection:top_k": 200,
    "object_detection:meta_layers_names_list": proto,
}
if MOD == "basit":
    for k in ("quantization_scale_type", "pre_batchnorm_fold", "activation_clipping",
              "weight_clipping", "bias_calibration", "add_data_convert_ops"):
        opt.pop("advanced_options:" + k)
    opt["advanced_options:quantization_scale_type"] = 0
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
sess = ort.InferenceSession(model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                            provider_options=[opt, {}], sess_options=so)
g = sess.get_inputs()[0]
S = g.shape[2]
u8 = "uint8" in g.type
print(f"Girdi {g.name} {g.shape} {g.type}", flush=True)
for i, p in enumerate(resimler, 1):
    img = cv2.imread(p); h, w = img.shape[:2]; r = min(S / h, S / w)
    nh, nw = int(round(h * r)), int(round(w * r)); top, left = (S - nh) // 2, (S - nw) // 2
    pad = np.full((S, S, 3), 114, np.uint8)
    pad[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
    x = np.ascontiguousarray(pad[:, :, ::-1].transpose(2, 0, 1)[None])          # RGB
    sess.run(None, {g.name: x if u8 else x.astype(np.float32) / 255.0})
    print(f"[{i}/{len(resimler)}] {os.path.basename(p)}", flush=True)
del sess
print("Derleme bitti:", sorted(os.listdir(art)), flush=True)
