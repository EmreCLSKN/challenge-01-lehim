#!/usr/bin/env python3
"""AFLA sınıflandırıcısını eğitir ve ONNX olarak dışa aktarır.

Model: torchvision MobileNetV2 (ImageNet ön eğitimli), son katmanı 2 sınıfa (temiz, supheli)
değiştirilip tüm ağ ince ayarlanır. Girdi 320x240 RGB (4:3, kameranın en-boy oranı; floresan
lekeleri küçük olduğu için 224x224'ten büyük tutuldu).

Veri klasörü (hazirla_*.py betikleri üretir):
    <veri>/train/{temiz,supheli}/*.jpg
    <veri>/valid/{temiz,supheli}/*.jpg

Doğrulama setinde her epoch'ta F2 hesaplanır; en iyi epoch'un ağırlıkları ve F2'yi en yükselten
"supheli" eşiği saklanır. Çıktılar:
    <cikti>/afla_mnv2.onnx      Softmax dahil, sabit 1x3x240x320 girdi, opset 11
    <cikti>/model_bilgi.json    sınıflar, girdi boyutu, normalizasyon, eşik, eğitim özeti
    <cikti>/afla_mnv2.pt        PyTorch ağırlıkları (yeniden eğitim için)

Örnek:
    python3 training/egit.py --veri veri --cikti model --epoch 12
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afla_t3 import metrikler  # noqa: E402

SINIFLAR = ["temiz", "supheli"]
W, H = 320, 240
ORTALAMA, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class Bulanik:
    """Odak kayması / hareket için hafif bulanıklık."""

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.2))) if random.random() < 0.3 else img


class Klasor(Dataset):
    def __init__(self, kok: Path, egitim: bool):
        self.ornekler = [(p, i) for i, s in enumerate(SINIFLAR)
                         for p in sorted((kok / s).glob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        if egitim:
            self.t = transforms.Compose([
                transforms.Resize((H, W)),
                transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                transforms.RandomAffine(degrees=20, translate=(0.08, 0.08), scale=(0.85, 1.15)),
                # UV fenerin gücü, pil seviyesi ve kamera pozlaması değişebilir
                transforms.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.25, hue=0.03),
                Bulanik(),
                transforms.ToTensor(), transforms.Normalize(ORTALAMA, STD)])
        else:
            self.t = transforms.Compose([transforms.Resize((H, W)), transforms.ToTensor(),
                                         transforms.Normalize(ORTALAMA, STD)])

    def __len__(self):
        return len(self.ornekler)

    def __getitem__(self, i):
        yol, etiket = self.ornekler[i]
        return self.t(Image.open(yol).convert("RGB")), etiket


def model_kur(on_egitimli: bool) -> nn.Module:
    agirlik = models.MobileNet_V2_Weights.IMAGENET1K_V1 if on_egitimli else None
    m = models.mobilenet_v2(weights=agirlik)
    m.classifier[1] = nn.Linear(m.last_channel, len(SINIFLAR))
    return m


@torch.no_grad()
def olasiliklar(m: nn.Module, yukleyici: DataLoader):
    m.eval()
    p, g = [], []
    for x, y in yukleyici:
        p.append(torch.softmax(m(x), 1)[:, 1])
        g.append(y)
    return torch.cat(p).numpy(), torch.cat(g).numpy()


def en_iyi_esik(p: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """F2'yi en yükselten eşik; eşitlikte daha yüksek (daha az yanlış ret) olan."""
    en = (0.5, -1.0)
    for esik in np.round(np.arange(0.05, 0.951, 0.01), 2):
        f2 = metrikler.hesapla(g.tolist(), (p >= esik).astype(int).tolist(), p.tolist())["f2"]
        if f2 >= en[1]:
            en = (float(esik), f2)
    return en


class Disa(nn.Module):
    """Dışa aktarılan model: logit -> softmax (TIDL'de çalışır)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.softmax(self.m(x), dim=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--veri", type=Path, required=True)
    ap.add_argument("--cikti", type=Path, required=True)
    ap.add_argument("--epoch", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--baslangic", type=Path, help="önceki afla_mnv2.pt'den devam et (ince ayar)")
    ap.add_argument("--sifirdan", action="store_true", help="ImageNet ön eğitimini kullanma")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--is-parcacigi", type=int, default=4)
    args = ap.parse_args()

    random.seed(args.tohum), np.random.seed(args.tohum), torch.manual_seed(args.tohum)
    torch.set_num_threads(args.is_parcacigi)
    egitim, dogrulama = Klasor(args.veri / "train", True), Klasor(args.veri / "valid", False)
    sayilar = [sum(1 for _, y in egitim.ornekler if y == i) for i in range(len(SINIFLAR))]
    print(f"eğitim: {len(egitim)} ({dict(zip(SINIFLAR, sayilar))}), doğrulama: {len(dogrulama)}")
    ey = DataLoader(egitim, args.batch, shuffle=True, num_workers=args.is_parcacigi, drop_last=True)
    dy = DataLoader(dogrulama, 64, num_workers=args.is_parcacigi)

    m = model_kur(not args.sifirdan and args.baslangic is None)
    if args.baslangic:
        m.load_state_dict(torch.load(args.baslangic, map_location="cpu"))
    agirlik = torch.tensor([len(egitim) / (len(SINIFLAR) * max(s, 1)) for s in sayilar], dtype=torch.float32)
    kayip = nn.CrossEntropyLoss(weight=agirlik, label_smoothing=0.05)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    zam = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epoch * len(ey), pct_start=0.15)

    args.cikti.mkdir(parents=True, exist_ok=True)
    en_iyi, gecmis = None, []
    for ep in range(1, args.epoch + 1):
        m.train()
        t0, top = time.time(), 0.0
        for x, y in ey:
            opt.zero_grad()
            l = kayip(m(x), y)
            l.backward()
            opt.step()
            zam.step()
            top += l.item()
        p, g = olasiliklar(m, dy)
        esik, f2 = en_iyi_esik(p, g)
        mm = metrikler.hesapla(g.tolist(), (p >= esik).astype(int).tolist(), p.tolist())
        satir = {"epoch": ep, "kayip": round(top / len(ey), 4), "val_f2": round(f2, 4), "esik": esik,
                 "val_duyarlilik": round(mm["duyarlilik"], 4), "val_yanlis_ret": round(mm["yanlis_ret_orani"], 4),
                 "val_auc": round(mm["roc_auc"], 4), "sure_sn": round(time.time() - t0)}
        gecmis.append(satir)
        print(json.dumps(satir, ensure_ascii=False), flush=True)
        if en_iyi is None or (f2, mm["roc_auc"]) > (en_iyi[0], en_iyi[2]):
            en_iyi = (f2, esik, mm["roc_auc"], ep)
            torch.save(m.state_dict(), args.cikti / "afla_mnv2.pt")

    m.load_state_dict(torch.load(args.cikti / "afla_mnv2.pt", map_location="cpu"))
    m.eval()
    onnx_yolu = args.cikti / "afla_mnv2.onnx"
    torch.onnx.export(Disa(m), torch.zeros(1, 3, H, W), str(onnx_yolu), opset_version=11,
                      input_names=["girdi"], output_names=["olasilik"], dynamo=False)
    bilgi = {
        "onnx": onnx_yolu.name, "mimari": "MobileNetV2 (torchvision, ImageNet ön eğitimli, ince ayar)",
        "siniflar": SINIFLAR, "girdi_boyutu": [W, H], "girdi_bicimi": "RGB, NCHW, float32",
        "ortalama": ORTALAMA, "std": STD, "supheli_esigi": en_iyi[1],
        "egitim": {"en_iyi_epoch": en_iyi[3], "val_f2": round(en_iyi[0], 4), "val_auc": round(en_iyi[2], 4),
                   "egitim_ornek": len(egitim), "dogrulama_ornek": len(dogrulama),
                   "sinif_sayilari": dict(zip(SINIFLAR, sayilar)), "gecmis": gecmis,
                   "ayarlar": {k: str(v) for k, v in vars(args).items()}},
    }
    (args.cikti / "model_bilgi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"en iyi epoch {en_iyi[3]}: val F2={en_iyi[0]:.4f} eşik={en_iyi[1]} -> {onnx_yolu}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
