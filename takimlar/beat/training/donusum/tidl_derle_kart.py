# dosya: tidl_derle_kart.py — v1: gerçek kart için kısa kalibrasyonlu TIDL derlemesi (WSL). tidl_kart.sh çağırır
#   python3 tidl_derle_kart.py <ag.onnx> <kalibrasyon .npy/.npz> <cikti> '<ek secenekler json>' ; degeri null olan secenek silinir
import json, os, shutil, sys
import numpy as np, onnxruntime as ort
model, calibration, output, extra = sys.argv[1:5]
data = np.load(calibration)
frames = [frame.astype(np.float32) for frame in data] if isinstance(data, np.ndarray) else [{name: data[name][place].astype(np.float32) for name in data.files} for place in range(len(data[data.files[0]]))]
options = {"tidl_tools_path": os.environ["TIDL_TOOLS_PATH"], "artifacts_folder": output, "tensor_bits": 8, "accuracy_level": 0, "debug_level": 0,
           "advanced_options:calibration_frames": len(frames), "advanced_options:calibration_iterations": len(frames), "advanced_options:quantization_scale_type": 4,
           "advanced_options:add_data_convert_ops": 3, "ti_internal_nc_flag": 83886080, **json.loads(extra)}
options = {key: value for key, value in options.items() if value is not None}
shutil.rmtree(output, ignore_errors=True); os.makedirs(output)
settings = ort.SessionOptions(); settings.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
session = ort.InferenceSession(model, settings, providers=["TIDLCompilationProvider", "CPUExecutionProvider"], provider_options=[options, {}])
name = session.get_inputs()[0].name
for frame in frames: session.run(None, frame if isinstance(frame, dict) else {name: frame})
del session; print("DERLEME_TAMAM", flush=True)
