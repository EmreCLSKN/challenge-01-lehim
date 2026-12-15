#!/usr/bin/env python3
"""Ham kafalı ONNX'i (training/yolo_disa_aktar.py çıktısı) T3 Gemstone O1 (AM67A) için TIDL ile derler.

Kartta değil, bilgisayarda TI'ın derleme ortamında çalışır: Ubuntu 22.04 (WSL olabilir), TI edgeai-tensorlab
sanal ortamı (onnxruntime-tidl) ve kartın Edge AI sürümüne uyan TIDL araçları (TIDL_TOOLS_PATH).

    export TIDL_TOOLS_PATH=<.../tidl_tools_package/AM67A/tidl_tools>
    export LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH
    python3 training/tidl_derle.py --model-dizini <paket> --kalibrasyon <goruntu_klasoru> --bit 8

<paket>: model.onnx + model_bilgisi.json. Çıktı aynı klasöre: artifacts/ (kartın yüklediği TIDL ağı) ve
derleme.json (araç sürümü, C7x/CPU düğüm sayıları, GMAC, TI benzeticisinin süre tahmini).

Kalibrasyon görüntüleri kartta yapılan ön işlemenin aynısıyla hazırlanır (src/cikarim.py): oran korunarak
sığdırma, sol üst yerleşim, 114 dolgu, model_bilgisi.json'daki renk sırası, 0-1 aralığı. Test seti
görüntüleri kalibrasyona KONMAZ.

TIDL hata durumunda Python'u çökertebildiği için derleme ayrı bir alt süreçte koşar; ana süreç günlüğü okur.
Derlenmiş modelin TIDL benzetimindeki doğruluğu ayrıca src/degerlendir.py --saglayici tidl ile ölçülür.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# ==== AYARLAR ====
KALIBRASYON_EN_COK = 12   # niceleme için görüntü sayısı
ILERLEME_ARALIGI = 30     # saniye
SRC = Path(__file__).resolve().parent.parent / "src"


def kalibrasyon_goruntuleri(klasor: Path) -> list[Path]:
    yollar = sorted(p for p in klasor.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(yollar) > KALIBRASYON_EN_COK:  # listeye eşit aralıkla yay
        yollar = [yollar[int(i * len(yollar) / KALIBRASYON_EN_COK)] for i in range(KALIBRASYON_EN_COK)]
    return yollar


def tensor_hazirla(goruntu_yolu: Path, bilgi: dict) -> np.ndarray:
    sys.path.insert(0, str(SRC))
    from cikarim import beyaz_boyutlandir, goruntu_oku
    girdi = bilgi["girdi"]
    tuval, _ = beyaz_boyutlandir(goruntu_oku(goruntu_yolu), int(girdi["genislik"]), int(girdi["yukseklik"]),
                                 int(girdi["dolgu"]))
    if girdi.get("renk", "BGR") == "RGB":
        tuval = tuval[:, :, ::-1]
    return (tuval.transpose(2, 0, 1)[None].astype(np.float32) / np.float32(255.0)).copy()


def asama_derle(ayarlar, bilgi: dict) -> None:
    import onnxruntime
    girdiler = [tensor_hazirla(yol, bilgi) for yol in kalibrasyon_goruntuleri(ayarlar.kalibrasyon)]
    artifacts = ayarlar.model_dizini / "artifacts"
    shutil.rmtree(artifacts, ignore_errors=True)
    artifacts.mkdir(parents=True)
    secenekler = {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(artifacts),
        "tensor_bits": ayarlar.bit,
        "accuracy_level": 1,
        "debug_level": 0,
        "advanced_options:calibration_frames": len(girdiler),
        "advanced_options:calibration_iterations": len(girdiler),
        # TI'ın kendi hattının (edgeai-benchmark / ModelMaker, AM67A) kullandığı niceleme ayarları
        "advanced_options:quantization_scale_type": 4,
        "advanced_options:activation_clipping": 1,
        "advanced_options:weight_clipping": 1,
        "advanced_options:bias_calibration": 1,
        "advanced_options:pre_batchnorm_fold": 1,
        "advanced_options:high_resolution_optimization": 0,
        "advanced_options:add_data_convert_ops": 3,
        "ti_internal_nc_flag": 83886080,  # TI benzeticisinin kart süresi tahmini (perfsim)
    }
    oturum = onnxruntime.InferenceSession(str(ayarlar.model_dizini / "model.onnx"),
                                          providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                          provider_options=[secenekler, {}])
    for girdi in girdiler:
        oturum.run(None, {bilgi["girdi"]["ad"]: girdi})
    del oturum  # artifacts dosyaları oturum kapanınca yazılır
    print("DERLEME_TAMAM", flush=True)


def gunlugu_coz(gunluk: str, artifacts: Path) -> dict:
    sonuc: dict = {"c7x_dugum": None, "cpu_dugum": None, "alt_grafik": None, "desteklenmeyen": []}
    if m := re.search(r"\|\s*C7x\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|", gunluk):
        sonuc["c7x_dugum"], sonuc["alt_grafik"] = int(m.group(1)), int(m.group(2))
    if m := re.search(r"\|\s*CPU\s*\|\s*(\d+)\s*\|", gunluk):
        sonuc["cpu_dugum"] = int(m.group(1))
    for satir in gunluk.splitlines():
        if "not supported" in satir and satir.count("|") >= 3:
            parcalar = [p.strip() for p in satir.split("|") if p.strip()]
            if len(parcalar) >= 3:
                sonuc["desteklenmeyen"].append({"tur": parcalar[0], "katman": parcalar[1], "sebep": parcalar[-1]})
    gmac = 0.0
    for yol in glob.glob(str(artifacts / "tempDir" / "subgraph_*_tidl_net.bin_netLog.txt")):
        degerler = re.findall(r"Total Giga Macs\s*:\s*([\d.]+)", Path(yol).read_text(encoding="utf-8", errors="replace"))
        gmac += float(degerler[-1]) if degerler else 0.0
    sonuc["gmac"] = round(gmac, 3) or None
    sure_us = ddr_mb = 0.0
    for yol in glob.glob(str(artifacts / "tempDir" / "subgraph_*_tidl_net" / "*.csv")):
        icerik = Path(yol).read_text(encoding="utf-8", errors="replace")
        if m := re.search(r"total network time \(us\)\s*=\s*([\d.]+)", icerik, re.I):
            sure_us += float(m.group(1))
        if m := re.search(r"ddr bw \(mega bytes\) : total\s*=\s*([\d.]+)", icerik, re.I):
            ddr_mb += float(m.group(1))
    sonuc["perfsim_ms"] = round(sure_us / 1000, 2) or None
    sonuc["perfsim_ddr_mb"] = round(ddr_mb, 2) or None
    return sonuc


def main() -> int:
    ayristirici = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ayristirici.add_argument("--model-dizini", type=Path, required=True, help="model.onnx + model_bilgisi.json")
    ayristirici.add_argument("--kalibrasyon", type=Path, required=True, help="kalibrasyon görüntü klasörü")
    ayristirici.add_argument("--bit", type=int, choices=[8, 16], default=8)
    ayristirici.add_argument("--asama", choices=["ana", "derle"], default="ana", help=argparse.SUPPRESS)
    ayarlar = ayristirici.parse_args()
    ayarlar.model_dizini = ayarlar.model_dizini.resolve()
    ayarlar.kalibrasyon = ayarlar.kalibrasyon.resolve()
    if "TIDL_TOOLS_PATH" not in os.environ:
        print("HATA: TIDL_TOOLS_PATH tanımlı değil", file=sys.stderr)
        return 2
    bilgi = json.loads((ayarlar.model_dizini / "model_bilgisi.json").read_text(encoding="utf-8"))
    if ayarlar.asama == "derle":
        asama_derle(ayarlar, bilgi)
        return 0

    sayi = len(kalibrasyon_goruntuleri(ayarlar.kalibrasyon))
    if sayi < 4:
        print(f"HATA: kalibrasyon için en az 4 görüntü gerekli ({ayarlar.kalibrasyon})", file=sys.stderr)
        return 2
    gunluk_yolu = ayarlar.model_dizini / "derleme_gunlugu.txt"
    komut = [sys.executable, os.path.abspath(__file__), "--model-dizini", str(ayarlar.model_dizini),
             "--kalibrasyon", str(ayarlar.kalibrasyon), "--bit", str(ayarlar.bit), "--asama", "derle"]
    baslangic = time.time()
    print(f"derleme başladı: {ayarlar.bit} bit, {sayi} kalibrasyon görüntüsü", flush=True)
    with open(gunluk_yolu, "w", encoding="utf-8") as gunluk_dosyasi:
        surec = subprocess.Popen(komut, stdout=gunluk_dosyasi, stderr=subprocess.STDOUT)
        while surec.poll() is None:
            time.sleep(ILERLEME_ARALIGI)
            print(f"  derleniyor: {(time.time() - baslangic) / 60:.1f} dk", flush=True)
    gunluk = gunluk_yolu.read_text(encoding="utf-8", errors="replace")
    artifacts = ayarlar.model_dizini / "artifacts"
    rapor = gunlugu_coz(gunluk, artifacts)
    rapor.update(tidl_araclari=Path(os.path.realpath(os.environ["TIDL_TOOLS_PATH"])).parent.name,
                 bit=ayarlar.bit, kalibrasyon_sayisi=sayi, sure_sn=round(time.time() - baslangic),
                 cikis_kodu=surec.returncode)
    rapor["basarili"] = surec.returncode == 0 and "DERLEME_TAMAM" in gunluk and bool(list(artifacts.glob("*.bin")))
    if rapor["basarili"]:
        # Kart yalnız üst düzey dosyaları ister; tempDir (kalibrasyon ara verisi, yüzlerce MB) silinir
        shutil.rmtree(artifacts / "tempDir", ignore_errors=True)
    else:
        rapor["hata"] = " | ".join(gunluk.strip().splitlines()[-4:])[-600:]
    (ayarlar.model_dizini / "derleme.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=1) + "\n",
                                                       encoding="utf-8")
    print("SONUC " + json.dumps(rapor, ensure_ascii=False), flush=True)
    return 0 if rapor["basarili"] else 1


if __name__ == "__main__":
    sys.exit(main())
