#!/usr/bin/env python3
"""Ultralytics YOLO (YOLO11) tespit modelini T3 Gemstone O1'in TIDL hızlandırıcısı için ONNX'e aktarır.

Bilgisayarda çalışır (kartta değil). Gerekenler: ultralytics, torch, onnx, onnxruntime.

    python training/yolo_disa_aktar.py --pt best.pt --hedef cikti/ --genislik 1280 --yukseklik 736

Yaptıkları:
  1. Detect kafası kutu çözümü OLMADAN ham ölçek çıktıları verir: her ölçek için (1, 4*reg_max + sınıf, H, W).
     DFL kutu çözümü ve NMS kartın CPU'sunda src/cikarim.py ile yapılır; hızlandırıcı yalnız evrişim ve
     dikkat katmanlarını koşar.
  2. SPPF'teki 5x5 MaxPool (TIDL'de desteklenmez) ardışık iki 3x3 MaxPool ile değiştirilir. Adım 1 ve
     kenar dolgusu -sonsuz olduğundan sonuç bit bit aynıdır (betik bunu ayrıca denetler).
  3. Giriş boyu sabittir (TIDL dinamik boyut istemez); şekil çıkarımı uygulanır.
  4. ONNX'in CPU çıktısı PyTorch çıktısıyla karşılaştırılır.
  5. model/model_bilgisi.json yazılır: giriş boyu, renk sırası (Ultralytics RGB bekler), sınıflar, adımlar.

Çıktı klasörü: model.onnx, model_bilgisi.json. TIDL derlemesi için training/tidl_derle.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

# ==== AYARLAR ====
OPSET = 17
GIRIS_ADI = "goruntu"
DOLGU = 114              # Ultralytics letterbox dolgu değeri
EN_BUYUK_FARK = 1e-3     # ONNX (CPU) ile PyTorch ham çıktıları arasında kabul edilen en büyük mutlak fark


def sha256(yol: Path) -> str:
    ozet = hashlib.sha256()
    with open(yol, "rb") as dosya:
        for parca in iter(lambda: dosya.read(1 << 20), b""):
            ozet.update(parca)
    return ozet.hexdigest()


def modeli_hazirla(pt_yolu: Path):
    import torch
    import torch.nn as nn
    from ultralytics import YOLO
    from ultralytics.nn.modules import SPPF, Detect

    yolo = YOLO(str(pt_yolu))
    model = yolo.model.float().eval()
    model.fuse()  # Conv+BN birleştirme (kartta da aynı ağ)
    for parametre in model.parameters():
        parametre.requires_grad_(False)

    sppf_sayisi = 0
    for modul in model.modules():
        if isinstance(modul, SPPF) and isinstance(modul.m, nn.MaxPool2d) and modul.m.kernel_size in (5, (5, 5)):
            eski = modul.m
            yeni = nn.Sequential(nn.MaxPool2d(3, 1, 1), nn.MaxPool2d(3, 1, 1))
            ornek = torch.randn(1, 8, 23, 37)
            if not torch.equal(eski(ornek), yeni(ornek)):
                raise RuntimeError("5x5 MaxPool ile iki 3x3 MaxPool farklı sonuç verdi")
            modul.m = yeni
            sppf_sayisi += 1

    kafa = model.model[-1]
    if not isinstance(kafa, Detect) or type(kafa) is not Detect:
        raise RuntimeError(f"yalnız düz Detect kafası destekleniyor, bulunan: {type(kafa).__name__}")
    if getattr(kafa, "end2end", False):
        raise RuntimeError("end2end (NMS'siz) kafa desteklenmiyor; YOLO11 gibi klasik kafa gerekir")

    def ham_ileri(self, x):
        return [torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1) for i in range(self.nl)]

    kafa.forward = ham_ileri.__get__(kafa, Detect)
    adimlar = [int(a) for a in kafa.stride.tolist()]
    siniflar = [model.names[i] for i in range(len(model.names))]
    return model, kafa, adimlar, siniflar, sppf_sayisi


def main() -> int:
    ayristirici = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ayristirici.add_argument("--pt", type=Path, required=True, help="Ultralytics ağırlık dosyası (best.pt)")
    ayristirici.add_argument("--hedef", type=Path, required=True, help="çıktı klasörü")
    ayristirici.add_argument("--genislik", type=int, default=1280, help="giriş genişliği (32'nin katı)")
    ayristirici.add_argument("--yukseklik", type=int, default=736, help="giriş yüksekliği (32'nin katı); 16:9 için 736")
    ayarlar = ayristirici.parse_args()
    if ayarlar.genislik % 32 or ayarlar.yukseklik % 32:
        print("HATA: giriş boyutları 32'nin katı olmalı", file=sys.stderr)
        return 2

    import onnx
    import onnxruntime as ort
    import torch

    model, kafa, adimlar, siniflar, sppf_sayisi = modeli_hazirla(ayarlar.pt)
    ayarlar.hedef.mkdir(parents=True, exist_ok=True)
    onnx_yolu = ayarlar.hedef / "model.onnx"
    cikis_adlari = [f"p{int(np.log2(a))}" for a in adimlar]
    ornek = torch.rand(1, 3, ayarlar.yukseklik, ayarlar.genislik)
    with torch.no_grad():
        beklenen = [t.numpy() for t in model(ornek)]
    torch.onnx.export(model, ornek, str(onnx_yolu), opset_version=OPSET, input_names=[GIRIS_ADI],
                      output_names=cikis_adlari, do_constant_folding=True, dynamo=False)
    cizge = onnx.shape_inference.infer_shapes(onnx.load(str(onnx_yolu)))
    onnx.checker.check_model(cizge)
    onnx.save(cizge, str(onnx_yolu))

    oturum = ort.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
    bulunan = oturum.run(cikis_adlari, {GIRIS_ADI: ornek.numpy()})
    fark = max(float(np.abs(b - o).max()) for b, o in zip(beklenen, bulunan))
    if fark > EN_BUYUK_FARK:
        print(f"HATA: ONNX ile PyTorch arasında fark {fark:.2e} > {EN_BUYUK_FARK}", file=sys.stderr)
        return 1

    bilgi = {
        "ad": ayarlar.pt.stem,
        "kaynak": "ultralytics",
        "kaynak_sha256": sha256(ayarlar.pt),
        "siniflar": siniflar,
        "adimlar": adimlar,
        "reg_max": int(kafa.reg_max),
        "girdi": {"ad": GIRIS_ADI, "genislik": ayarlar.genislik, "yukseklik": ayarlar.yukseklik,
                  "renk": "RGB", "aralik": "0-1", "dolgu": DOLGU, "yerlesim": "sol üst, sağ/alt dolgu"},
        "ciktilar": cikis_adlari,
        "tidl_havuz_degisimi": sppf_sayisi,
        "opset": OPSET,
        "olusturma": time.strftime("%Y-%m-%d %H:%M"),
    }
    (ayarlar.hedef / "model_bilgisi.json").write_text(json.dumps(bilgi, ensure_ascii=False, indent=1) + "\n",
                                                       encoding="utf-8")
    print(f"tamam: {onnx_yolu} ({onnx_yolu.stat().st_size / 1e6:.1f} MB), giriş {ayarlar.genislik}x{ayarlar.yukseklik}, "
          f"çıkışlar {cikis_adlari}, adımlar {adimlar}, {len(siniflar)} sınıf, SPPF değişimi {sppf_sayisi}, "
          f"ONNX-PyTorch en büyük fark {fark:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
