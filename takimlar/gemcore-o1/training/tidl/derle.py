"""MiniUNet v6c -> TIDL (AM67A / J722S, SDK 11.00). Kalibrasyon: O1 kamerasindan gercek kareler.
Kullanim: TIDL_TOOLS_PATH=~/tidl/tidl_tools python derle.py <model.onnx> <kare_klasoru> <cikti_klasoru>"""
import glob, os, shutil, sys
import cv2, numpy as np, onnxruntime as ort

model, kl, cikti = sys.argv[1:4]
ORT_ = np.array([0.485, 0.456, 0.406], np.float32); SAP = np.array([0.229, 0.224, 0.225], np.float32)

def hazirla(yol):  # surus_o1.py ile ayni: 640x480 (180 cevrilmis) -> orta 360 satir -> normalize
    b = cv2.imread(yol)
    if b.shape[0] == 480:
        b = b[60:420]
    if os.environ.get("HAM"):  # model normalizasyonu kendisi yapiyor: ham BGR 0-255
        return b.transpose(2, 0, 1)[None].astype(np.float32)
    x = cv2.cvtColor(b, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((x - ORT_) / SAP).transpose(2, 0, 1)[None].astype(np.float32)

kareler = sorted(glob.glob(os.path.join(kl, "*.jpg")))
secim = kareler[:: max(1, len(kareler) // 24)][:24]
print("kalibrasyon karesi:", len(secim))
shutil.rmtree(cikti, ignore_errors=True); os.makedirs(cikti)
secenek = {
    "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"], "artifacts_folder": cikti,
    "platform": "J7", "version": "7.2", "tensor_bits": int(os.environ.get("BIT", "8")), "debug_level": 0, "max_num_subgraphs": 16,
    "deny_list": "", "deny_list:layer_type": "", "deny_list:layer_name": "", "model_type": "",
    "accuracy_level": 1, "advanced_options:calibration_frames": len(secim),
    "advanced_options:calibration_iterations": 5, "advanced_options:add_data_convert_ops": 3,
    "ti_internal_nc_flag": 1601,
}
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(model, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                         provider_options=[secenek, {}], sess_options=so)
giris = s.get_inputs()[0].name
for y in secim:
    s.run(None, {giris: hazirla(y)})
print("derlendi ->", sorted(os.listdir(cikti)))
