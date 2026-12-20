"""Offline E30 detector evaluation. Ground truth never generated from model outputs."""
import argparse
import hashlib
import json
import math
import statistics
import time
import zipfile
from pathlib import Path

MODEL = "model/vd02_416_uint8.onnx"
MODEL_SHA = "17c3485cc5d9271e8baa2d3e1c0e8086f9ff829708a593b58e8326d6d5ec4df1"
ARTIFACTS = ("allowedNode.txt", "onnxrtMetaData.txt",
             "subgraph_0_tidl_io_1.bin", "subgraph_0_tidl_net.bin")
ARTIFACT_SHA = dict(zip(ARTIFACTS, [
    "14e70cf404cb030cfa989a8c6698ee067881b637aa559c2989a4a9d031154344",
    "7f38764fd1faec2572aef5ad7cecdcae1790e5643f33fa2e5822907a62eec41a",
    "cddbbd719d41e6e80c89dbd38906792a548b729a9abcd7477d95435b665b047c",
    "47635439149b734bff9ec38624bab9291cad180871de3b951843bc98deecfcc3",
]))
CLASSES = {0: "car", 1: "van", 2: "truck", 3: "bus"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}

def read_model(team, out):
    bundle = team / "model" / "Gemstone_VD02_Epoch30_AM67A.zip"
    if not bundle.is_file():
        raise FileNotFoundError("model/Gemstone_VD02_Epoch30_AM67A.zip eksik; izinli E30 modeli gerekli")
    stage = out / "runtime"
    with zipfile.ZipFile(bundle) as z:
        required = [MODEL, *(f"artifacts/{a}" for a in ARTIFACTS)]
        if any(z.namelist().count(p) != 1 for p in required):
            raise ValueError("E30 model veya TIDL artifaktları eksik/tekrarlı")
        model = z.read(MODEL)
        if hashlib.sha256(model).hexdigest() != MODEL_SHA:
            raise ValueError("E30 ONNX SHA-256 uyuşmuyor")
        for p in required:
            dest = stage / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = model if p == MODEL else z.read(p)
            expected = MODEL_SHA if p == MODEL else ARTIFACT_SHA[dest.name]
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"E30 dosya SHA-256 uyuşmuyor: {p}")
            dest.write_bytes(data)
    return stage / MODEL, stage / "artifacts"

def annotations(data):
    inputs, labels = data / "goruntuler", data / "etiketler"
    images = sorted(p for p in inputs.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES)
    if not 1 <= len(images) <= 500 or len({p.stem for p in images}) != len(images):
        raise ValueError("Test seti 1–500 benzersiz adlı görüntü içermeli")
    if {p.stem for p in labels.glob("*.json")} != {p.stem for p in images}:
        raise ValueError("Görüntü ve etiket dosyaları birebir eşleşmeli")
    result = {}
    for p in images:
        rows = json.loads((labels / (p.stem + ".json")).read_text())
        if not isinstance(rows, list):
            raise ValueError(f"{p.name}: etiket bir liste olmalı")
        for row in rows:
            c, b = row["class_id"], row["bbox"]
            if type(c) is not int or c not in CLASSES or len(b) != 4 or not all(
                type(x) in (int, float) and math.isfinite(x) for x in b
            ) or not (0 <= b[0] < b[2] and 0 <= b[1] < b[3]):
                raise ValueError(f"{p.name}: geçersiz sınıf/kutu")
        result[p] = rows
    if not any(result.values()):
        raise ValueError("En az bir etiketli nesne gerekli")
    return result

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w*h / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w*h)

def evaluate(gt, pred):
    results = {}
    for c, name in CLASSES.items():
        boxes = {k: [r["bbox"] for r in rows if r["class_id"] == c] for k, rows in gt.items()}
        n = sum(map(len, boxes.values()))
        if not n:
            continue
        rows = sorted([(k,r) for k, v in pred.items() for r in v if r["class_id"] == c],
                      key=lambda x: -x[1]["score"])
        matched = set()
        precision, recall = [0.0], [0.0]
        for i,(k,r) in enumerate(rows,1):
            # VOC convention: a detection on a previously matched best object is a duplicate FP.
            best = max(((iou(r["bbox"], b), j) for j,b in enumerate(boxes[k])), default=(0.,-1))
            if best[0] >= .50 and (k,best[1]) not in matched:
                matched.add((k,best[1]))
            precision.append(len(matched)/i)
            recall.append(len(matched)/n)
        precision.append(0.0)
        recall.append(1.0)
        for i in range(len(precision)-2,-1,-1):
            precision[i] = max(precision[i],precision[i+1])
        ap = sum((recall[i]-recall[i-1])*precision[i] for i in range(1,len(precision)))
        results[name] = {"ap50": ap, "gt": n, "tp50": len(matched), "pred": len(rows)}
    return results

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--team",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cpu-diagnostic",action="store_true",
                   help="Local diagnostic only; writes diagnostic.json, not sonuc.json")
    p.add_argument("--diagnostic",action="store_true",
                   help="Use TIDL but do not report a score or write sonuc.json")
    a = p.parse_args()
    diagnostic = a.diagnostic or a.cpu_diagnostic
    a.output.mkdir(parents=True,exist_ok=True)
    target = a.output / ("diagnostic.json" if diagnostic else "sonuc.json")
    # Do not leave stale numerical output after failed execution.
    target.unlink(missing_ok=True)
    if not diagnostic and (a.data/".diagnostic-only").exists():
        raise ValueError("Bu veri yalnız tanı amaçlı; jüri metriği hesaplanmaz")
    gs=annotations(a.data)
    model, artifacts = read_model(a.team,a.output)
    import cv2
    import numpy as np
    import onnxruntime as ort
    from vd02_o1 import prepare_views, decoded, mapped_batch, W, H
    from quickwins import fuse_scalar
    from profiling import Profiler
    cv2.setNumThreads(4)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=opt.inter_op_num_threads=1
    primary = "CPUExecutionProvider" if a.cpu_diagnostic else "TIDLExecutionProvider"
    if primary not in ort.get_available_providers():
        raise RuntimeError(f"{primary} yok")
    if a.cpu_diagnostic:
        s=ort.InferenceSession(str(model),sess_options=opt,providers=[primary])
    else:
        s=ort.InferenceSession(str(model),sess_options=opt,providers=[primary,"CPUExecutionProvider"],
            provider_options=[{"artifacts_folder":str(artifacts),"debug_level":0},{}])
    s.disable_fallback()
    if s.get_providers()[0] != primary:
        raise RuntimeError("Beklenen sağlayıcı etkin değil")
    ins=s.get_inputs()
    if len(ins)!=1 or ins[0].name!="inputNet_IN" or ins[0].type!="tensor(uint8)" or list(ins[0].shape)!=[1,3,416,416]:
        raise RuntimeError("E30 giriş sözleşmesi uyuşmuyor")
    prof=Profiler()
    gt,pred,lat={}, {}, []
    for path,labels in gs.items():
        start=time.perf_counter()
        im=cv2.imread(str(path),cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Görüntü okunamadı: {path}")
        h,w=im.shape[:2]
        if any(r["bbox"][2]>w or r["bbox"][3]>h for r in labels):
            raise ValueError(f"Etiket görüntü sınırında değil: {path}")
        gt[path.name]=labels
        rows=[]
        for i,(box,uw,uh,x) in enumerate(prepare_views(cv2,im,"three",np.uint8,prof)):
            d,c=decoded(s.run(["dets","labels"],{ins[0].name:x}))
            if len(d)!=200:
                raise RuntimeError("Beklenen E30 deteksiyon kapasitesi 200")
            rows.extend(mapped_batch(d,c,box,uw,uh,w,h,i,.15,fast_mask=True))
        d,c,_=fuse_scalar(rows)
        scale=np.asarray([w/W,h/H,w/W,h/H],dtype=np.float64)
        pred[path.name]=[{"bbox":(box[:4]*scale).tolist(),"score":float(box[4]),"class_id":int(cls)} for box,cls in zip(d,c)]
        lat.append((time.perf_counter()-start)*1000)
    per={} if diagnostic else evaluate(gt,pred)
    mean=statistics.fmean(lat)
    payload={"metrik_adi":"mAP@0.5 (test setinde etiketli siniflar; VOC all-point)",
             "metrik_degeri":statistics.fmean(v["ap50"] for v in per.values()) if per else None,
             "fps":1000/mean,"gecikme_ort_ms":mean,
             "gecikme_p95_ms":sorted(lat)[math.ceil(.95*len(lat))-1],
             "ornek_sayisi":len(gt),
             "ek_metrikler":{f"AP50_{k}":v["ap50"] for k,v in per.items()}}
    if diagnostic:
        payload={"scope":"diagnostic only; no accuracy score","provider":primary,"ornek_sayisi":len(gt),"inference_calls":3*len(gt)}
    (a.output/"tahminler.json").write_text(json.dumps({"provider":primary,"per_class":per,"predictions":pred},ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    tmp.replace(target)
    print(f"DEGERLENDIRME_TAMAM {primary} {len(gt)} {target.name}",flush=True)

if __name__ == "__main__":
    main()
