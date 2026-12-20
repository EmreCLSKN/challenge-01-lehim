"""Kendi veri setinle, T3 Gemstone (TIDL, C7x) hizlandiricisina uygun YOLOv8 egitir ve ONNX'e cevirir.

Ne yapar (tek komutta):
  1) Ultralytics'in yolov8.yaml'indan ReLU'lu model tanimi uretir (SiLU hizlandiricida takiliyor)
     DFL'li standart yapi korunur (reg_max 16) -> TIDL meta-arch 8 ile DFL + NMS hizlandiricida calisir
  2) COCO on-egitimli yolov8{n,s,m}.pt agirliklariyla baslatip egitir
  3) En iyi agirligi ONNX'e cevirir (opset 11)
  4) Dogrulama resimlerinden INT8 kalibrasyonu icin calib/ klasoru hazirlar

Veri seti YOLO formatinda olmali:
  veriseti/images/train/*.jpg  veriseti/labels/train/*.txt
  veriseti/images/val/*.jpg    veriseti/labels/val/*.txt
  veriseti/data.yaml  (path, train, val, names)

Kullanim:
  python3 egit_kendi.py --data /yol/veriseti/data.yaml --boyut n --epoch 100 --batch 16 --ad kendi_n

Sonra (TIDL ortaminda):
  python3 hazirla_meta8.py kendi_n.onnx kendi_n_meta8.onnx
  python3 compile_meta8.py kendi_n_meta8.onnx kendi_n_meta8.prototxt meta8_kendi_n basit
"""
import argparse, glob, os, random, shutil

import yaml
import ultralytics
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="veri setinin data.yaml dosyasi")
ap.add_argument("--boyut", default="n", choices=["n", "s", "m"], help="model boyutu")
ap.add_argument("--epoch", type=int, default=100)
ap.add_argument("--batch", type=int, default=16, help="GPU bellek hatasi alirsan 8 yap")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--ad", default=None, help="cikis adi (varsayilan kendi_<boyut>)")
ap.add_argument("--calib", type=int, default=30, help="kalibrasyon icin kopyalanacak resim sayisi (0 = atla)")
a = ap.parse_args()
AD = a.ad or f"kendi_{a.boyut}"

# 1) ReLU'lu model tanimi
kaynak = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "models", "v8", "yolov8.yaml")
cfg = yaml.safe_load(open(kaynak))
cfg["activation"] = "nn.ReLU()"
assert "reg_max" not in cfg or cfg["reg_max"] == 16, "DFL'li yapi gerekli (reg_max 16)"
with open("yolov8_relu.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print("Model tanimi: yolov8_relu.yaml (activation: nn.ReLU())")

# 2) Egitim
# Ultralytics olcegi dosya adindan secer: yolov8n_relu.yaml -> 'n'
olcekli = f"yolov8{a.boyut}_relu.yaml"
shutil.copy("yolov8_relu.yaml", olcekli)
model = YOLO(olcekli).load(f"yolov8{a.boyut}.pt")
model.train(data=a.data, imgsz=a.imgsz, epochs=a.epoch, batch=a.batch, name=AD, exist_ok=True)

# 3) ONNX
best = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
print("En iyi agirlik:", best)
onnx_yol = YOLO(best).export(format="onnx", imgsz=a.imgsz, opset=11, simplify=True)
shutil.copy(onnx_yol, f"{AD}.onnx")
print(f"ONNX: {AD}.onnx")

# 4) Kalibrasyon resimleri (kendi veri setinden; COCO resmiyle kalibre etmek dogrulugu dusurur)
if a.calib > 0:
    d = yaml.safe_load(open(a.data))
    kok = d.get("path") or os.path.dirname(os.path.abspath(a.data))
    val = d["val"] if isinstance(d["val"], str) else d["val"][0]
    val = val if os.path.isabs(val) else os.path.join(kok, val)
    resimler = sorted(glob.glob(os.path.join(val, "*.jpg")))   # compile_meta8 calib/*.jpg okuyor
    if os.path.isdir("calib"):
        eski = "calib_eski"
        i = 1
        while os.path.exists(eski):
            eski = f"calib_eski{i}"; i += 1
        shutil.move("calib", eski)
        print(f"Eski calib/ -> {eski}/")
    os.makedirs("calib")
    random.seed(0)
    for p in random.sample(resimler, min(a.calib, len(resimler))):
        shutil.copy(p, os.path.join("calib", os.path.basename(p)))
    print(f"calib/: {len(os.listdir('calib'))} resim ({val})")

print("\nBitti. Siradaki adimlar (TIDL ortaminda):")
print(f"  python3 hazirla_meta8.py {AD}.onnx {AD}_meta8.onnx")
print(f"  python3 compile_meta8.py {AD}_meta8.onnx {AD}_meta8.prototxt meta8_{AD} basit")
