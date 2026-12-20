#!/usr/bin/env python3
"""ONNX modelini T3 Gemstone O1'in hızlandırıcısı (C7x DSP + MMA) için TIDL ile derler.

TI'ın derleme aracı yalnızca x86_64 Linux'ta çalışır (Ubuntu 22.04, Python 3.10). Kurulum:
edgeai-tidl-tools 11_00_06_00 (AM67A / J722S, Processor SDK 11.0 ile uyumlu), bkz.
training/README.md. Gerekli ortam değişkeni: TIDL_TOOLS_PATH=<...>/tools/AM67A/tidl_tools
ve LD_LIBRARY_PATH'te aynı klasör.

Adımlar:
 1. ONNX'te şekil çıkarımı yapılır (TIDL sabit şekil ister).
 2. TIDLCompilationProvider ile oturum açılır ve kalibrasyon görüntüleri modelden geçirilir:
    TIDL bu görüntülerdeki aktivasyon aralıklarına göre ağı 8 bit (ya da 16 bit) nicemler.
 3. Çıkan dosyalar model/artifacts/ altına yazılır (*_tidl_net.bin, *_tidl_io_1.bin,
    allowedNode.txt, onnxrtMetaData.txt). allowedNode.txt hızlandırıcıya giden düğümleri listeler.
 4. --dogrula verilirse x86 üzerinde TIDL öykünmesi (nicemlenmiş ağ) ile float CPU modeli test
    görüntülerinde karşılaştırılır: nicemlemenin doğruluğa etkisi kart olmadan görülür.

Örnek:
    python training/tidl_derle.py --model model --kalibrasyon veri/train --dogrula test-seti/goruntuler
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def on_isleyici(bilgi):
    import cv2
    w, h = bilgi["girdi_boyutu"]
    ort_ = np.array(bilgi["ortalama"], np.float32).reshape(3, 1, 1)
    std = np.array(bilgi["std"], np.float32).reshape(3, 1, 1)

    def f(yol: Path) -> np.ndarray:
        bgr = cv2.imread(str(yol), cv2.IMREAD_COLOR)
        x = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = x.transpose(2, 0, 1).astype(np.float32) / 255.0
        return ((x - ort_) / std)[np.newaxis]
    return f


def goruntuler(kok: Path) -> list[Path]:
    return sorted(p for p in kok.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path("model"), help="model_bilgi.json'un olduğu klasör")
    ap.add_argument("--kalibrasyon", type=Path, required=True, help="eğitim görüntüleri (alt klasörler dahil)")
    ap.add_argument("--kare", type=int, default=40, help="kalibrasyon görüntüsü sayısı")
    ap.add_argument("--yineleme", type=int, default=5, help="kalibrasyon yinelemesi")
    ap.add_argument("--bit", type=int, default=8, choices=(8, 16))
    ap.add_argument("--dogrula", type=Path, help="test görüntüleri: TIDL öykünmesi ile float CPU karşılaştırması")
    ap.add_argument("--yalniz-dogrula", action="store_true", help="derlemeyi atla, var olan artifacts'ı doğrula")
    args = ap.parse_args()
    if args.yalniz_dogrula:
        return dogrula(args)

    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar:
        raise SystemExit("TIDL_TOOLS_PATH tanımlı değil (training/README.md)")
    bilgi = json.loads((args.model / "model_bilgi.json").read_text(encoding="utf-8"))
    onnx_yolu = args.model / bilgi["onnx"]
    onnx.shape_inference.infer_shapes_path(str(onnx_yolu), str(onnx_yolu))
    artifacts = args.model / "artifacts"
    shutil.rmtree(artifacts, ignore_errors=True)  # eski derleme kalmasın
    artifacts.mkdir(parents=True)

    secenekler = {
        "tidl_tools_path": araclar,
        "artifacts_folder": str(artifacts),
        "platform": "J7", "version": "7.2",
        "tensor_bits": args.bit,
        "debug_level": 0,
        "max_num_subgraphs": 16,
        "accuracy_level": 1,                       # TI varsayılanı: gelişmiş kalibrasyon
        "advanced_options:calibration_frames": args.kare,
        "advanced_options:calibration_iterations": args.yineleme,
        "advanced_options:add_data_convert_ops": 3,  # girdi/çıktı biçim dönüşümü de hızlandırıcıda
        "deny_list": "",                           # hiçbir katman CPU'ya zorlanmıyor
    }
    hazirla = on_isleyici(bilgi)
    tum = goruntuler(args.kalibrasyon)
    random.Random(0).shuffle(tum)
    kalib = tum[: args.kare]
    print(f"kalibrasyon: {len(kalib)} görüntü, {args.bit} bit")

    so = ort.SessionOptions()
    oturum = ort.InferenceSession(str(onnx_yolu), providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                  provider_options=[secenekler, {}], sess_options=so)
    ad = oturum.get_inputs()[0].name
    for yol in kalib:
        oturum.run(None, {ad: hazirla(yol)})
    del oturum
    print("derlendi ->", artifacts, sorted(p.name for p in artifacts.iterdir()))

    # Hangi düğümler hızlandırıcıda? allowedNode.txt: alt graf sayısı, sonra her alt graf için düğüm
    # sayısı ve ONNX Runtime graf düğüm numaraları. onnxrtMetaData.txt: toplam düğüm ve alt grafların
    # giriş/çıkış tensörleri.
    satirlar = (artifacts / "allowedNode.txt").read_text().split()
    meta = dict(l.split("=", 1) for l in (artifacts / "onnxrtMetaData.txt").read_text().splitlines() if "=" in l)
    toplam = int(meta.get("numGraphNodes", 0))
    alt_graf, tidl_dugum, i = int(satirlar[0]), 0, 1
    for _ in range(alt_graf):
        n = int(satirlar[i]); tidl_dugum += n; i += n + 1
    graf = onnx.load(str(onnx_yolu)).graph
    giris, cikis = graf.input[0].name, graf.output[0].name
    ozet = {"alt_graf_sayisi": alt_graf, "ort_toplam_dugum": toplam, "tidl_dugum": tidl_dugum,
            "cpu_dugum": toplam - tidl_dugum,
            "alt_graf_giris": meta.get("0:inDataNames"), "alt_graf_cikis": meta.get("0:outDataNames"),
            "tamami_hizlandiricida": alt_graf == 1 and tidl_dugum == toplam
                                     and meta.get("0:inDataNames") == giris and meta.get("0:outDataNames") == cikis,
            "onnx_op_turleri": sorted({n.op_type for n in graf.node}), "bit": args.bit,
            "edgeai_tidl_tools": "11_00_06_00", "kalibrasyon_kare": len(kalib)}
    print(json.dumps(ozet, ensure_ascii=False, indent=2))
    (args.model / "tidl_derleme.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")

    shutil.rmtree(artifacts / "tempDir", ignore_errors=True)  # derleme ara dosyaları, kartta gerekmez
    if args.dogrula:
        # TIDL, derleme oturumundan sonra aynı süreçte yeni oturum açılınca çöküyor: ayrı süreçte doğrula.
        import subprocess
        komut = [sys.executable, __file__, "--model", str(args.model), "--kalibrasyon", str(args.kalibrasyon),
                 "--dogrula", str(args.dogrula), "--yalniz-dogrula"]
        return subprocess.run(komut, check=False).returncode
    return 0


def dogrula(args) -> int:
    bilgi = json.loads((args.model / "model_bilgi.json").read_text(encoding="utf-8"))
    onnx_yolu = args.model / bilgi["onnx"]
    artifacts = args.model / "artifacts"
    hazirla = on_isleyici(bilgi)
    ozet_yolu = args.model / "tidl_derleme.json"
    ozet = json.loads(ozet_yolu.read_text(encoding="utf-8")) if ozet_yolu.exists() else {}
    test = goruntuler(args.dogrula)
    cpu = ort.InferenceSession(str(onnx_yolu), providers=["CPUExecutionProvider"])
    ad = cpu.get_inputs()[0].name
    tidl = ort.InferenceSession(str(onnx_yolu), providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                provider_options=[{"artifacts_folder": str(artifacts), "platform": "J7",
                                                   "version": "7.2", "debug_level": 0}, {}])
    esik = bilgi["supheli_esigi"]
    pc, pt, g = [], [], []
    for yol in test:
        x = hazirla(yol)
        pc.append(float(cpu.run(None, {ad: x})[0][0][1]))
        pt.append(float(tidl.run(None, {ad: x})[0][0][1]))
        g.append(int(yol.parent.name == "supheli"))
    from afla_t3 import metrikler
    mc = metrikler.hesapla(g, [int(p >= esik) for p in pc], pc)
    mt = metrikler.hesapla(g, [int(p >= esik) for p in pt], pt)
    ozet["dogrulama"] = {
        "ornek": len(test),
        "float_cpu_f2": round(mc["f2"], 4), "tidl_oykunme_f2": round(mt["f2"], 4),
        "float_cpu_auc": round(mc["roc_auc"], 4), "tidl_oykunme_auc": round(mt["roc_auc"], 4),
        "tahmin_uyumu": round(float(np.mean((np.array(pc) >= esik) == (np.array(pt) >= esik))), 4),
        "olasilik_farki_ort": round(float(np.mean(np.abs(np.array(pc) - np.array(pt)))), 4),
    }
    print(json.dumps(ozet["dogrulama"], ensure_ascii=False, indent=2))
    ozet_yolu.write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")
    os._exit(0)  # TIDL'in kapanıştaki çökmesini atla; sonuç yazıldı



if __name__ == "__main__":
    sys.exit(main())
