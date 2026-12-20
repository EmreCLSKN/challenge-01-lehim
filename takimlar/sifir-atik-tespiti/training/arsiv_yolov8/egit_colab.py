"""
YOLOv8n ile 5 sınıflı çöp tespiti ince ayarı (plastik, kagit, cam, metal, organik).
Girdi boyutu: 320x320. Eğitim Google Colab GPU üzerinde çalışacak şekilde tasarlandı.

Colab'da kullanım:
    !pip install -q ultralytics onnx onnxsim onnxslim
    !python egit_colab.py --data /content/veri/data.yaml --epochs 100

Çıktılar:
    runs/sifir_atik/weights/best.pt   -> en iyi PyTorch ağırlığı
    model/sifir_atik_320.onnx         -> TIDL derlemesi için ONNX (opset 11, simplify)
"""
import argparse
import os
import shutil

import yaml
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules import conv as ultralytics_conv

SINIFLAR = ["plastik", "kagit", "cam", "metal", "organik"]
IMGSZ = 320


def data_yaml_dogrula(data_yaml):
    """data.yaml içindeki sınıf sayısı ve adlarını kontrol eder."""
    with open(data_yaml, "r", encoding="utf-8") as f:
        veri = yaml.safe_load(f)
    names = veri.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    if names != SINIFLAR:
        raise ValueError(
            f"data.yaml sınıfları beklenenden farklı.\n"
            f"  beklenen: {SINIFLAR}\n  bulunan : {names}"
        )


def relu_modunu_etkinlestir():
    """YOLOv8 Conv blokları varsayılan SiLU kullanır; TIDL için aktivasyonu ReLU'ya çevirir (TI'nin önerisi).
    Model kurulmadan ÖNCE çağrılmalıdır. Ön eğitimli ağırlıklar yüklenir, fine-tune farkı kapatır."""
    import torch.nn as nn
    from ultralytics.nn.modules import conv as ultralytics_conv
    for sinif in ("Conv", "ConvTranspose", "RepConv"):
        if hasattr(ultralytics_conv, sinif):
            getattr(ultralytics_conv, sinif).default_act = nn.ReLU()
    print("[BİLGİ] Aktivasyon: ReLU")


def silu_relu_degistir(model):
    """Modeldeki kalan tüm nn.SiLU modüllerini nn.ReLU ile değiştirir; değiştirilen sayıyı döner.
    (Detect başının sınıf dalı vb. default_act'ı kullanmayan yerler için.)"""
    import torch.nn as nn
    sayac = 0
    for ust in model.modules():
        for ad, alt in list(ust.named_children()):
            if isinstance(alt, nn.SiLU):
                setattr(ust, ad, nn.ReLU(inplace=True))
                sayac += 1
    return sayac


def egit(args):
    data_yaml_dogrula(args.data)
    if args.relu:
        relu_modunu_etkinlestir()

    model = YOLO(args.agirlik)  # yolov8n.pt (COCO ön eğitimli)
    if args.relu:
        def _relu_geri_cagri(trainer):
            n = silu_relu_degistir(trainer.model)
            if getattr(trainer, "ema", None) is not None:
                silu_relu_degistir(trainer.ema.ema)
            print(f"[BİLGİ] Eğitim başında {n} SiLU -> ReLU değiştirildi")
        model.add_callback("on_train_start", _relu_geri_cagri)
    sonuc = model.train(
        data=args.data,
        imgsz=IMGSZ,
        epochs=args.epochs,
        batch=args.batch,
        device=0 if torch_gpu_var() else "cpu",
        project="runs",
        name="sifir_atik",
        exist_ok=True,
        patience=20,
        seed=42,
    )

    # Ultralytics, project yolunu görev klasörünün (runs/detect/) altına koyabilir; gerçek yolu eğiticiden al.
    kayit = getattr(sonuc, "save_dir", None) or getattr(model.trainer, "save_dir", None)
    en_iyi = os.path.join(str(kayit), "weights", "best.pt")
    print(f"En iyi ağırlık: {en_iyi}")
    model = YOLO(en_iyi)
    metrikler = model.val(data=args.data, imgsz=IMGSZ, split="val")
    print(f"mAP@0.5 (val): {metrikler.box.map50:.4f}")

    if args.relu:
        print(f"[BİLGİ] Dışa aktarmadan önce {silu_relu_degistir(model.model)} SiLU -> ReLU değiştirildi")
    # ONNX'e aktarım. Ultralytics export ONNX dosyasını best.pt yanına yazar.
    onnx_yolu = model.export(
        format="onnx",
        imgsz=IMGSZ,
        opset=11,        # TIDL için opset 11 kullanılıyor
        simplify=True,   # onnxslim/onnxsim ile graf sadeleştirme
        dynamic=False,   # sabit girdi: 1x3x320x320
        half=False,      # FP32 çıkar; int8 kuantizasyonu TIDL tarafında yapılır
    )

    if args.relu:
        # Doğrulama: ReLU gerçekten uygulandıysa grafte "/act/Sigmoid" (SiLU'nun sigmoid kolu) kalmamalı.
        import onnx
        silu = [n.name for n in onnx.load(onnx_yolu).graph.node if n.op_type == "Sigmoid" and "/act/" in n.name]
        if silu:
            raise SystemExit(f"HATA: --relu verildi ama ONNX'te {len(silu)} SiLU sigmoid düğümü var: {silu[:3]}")
        print("[BİLGİ] Doğrulandı: ONNX'te SiLU yok (ReLU).")

    os.makedirs(args.cikti_klasor, exist_ok=True)
    hedef = os.path.join(args.cikti_klasor, "sifir_atik_320.onnx")
    shutil.copy(onnx_yolu, hedef)
    print(f"ONNX kaydedildi: {hedef}")


def torch_gpu_var():
    import torch
    return torch.cuda.is_available()


def main():
    p = argparse.ArgumentParser(description="YOLOv8n çöp tespiti ince ayarı ve ONNX aktarımı")
    p.add_argument("--data", required=True, help="data.yaml yolu (5 sınıf)")
    p.add_argument("--agirlik", default="yolov8n.pt", help="başlangıç ağırlığı")
    p.add_argument("--relu", action="store_true", help="SiLU yerine ReLU (TIDL uyumu için)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--cikti-klasor", default="model", help="ONNX'in kopyalanacağı klasör")
    egit(p.parse_args())


if __name__ == "__main__":
    main()
