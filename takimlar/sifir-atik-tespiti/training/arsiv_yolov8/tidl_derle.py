"""
TI edgeai-tidl-tools (SDK 11.0) ile ONNX modelini PC üzerinde TIDL için derler.
onnxruntime + TIDL provider üzerinden kalibrasyon (int8, tensor_bits=8) yapılır.
Derleme çıktıları (artifacts) T3 Gemstone O1 üzerinde çıkarım için kullanılır.

Kullanım (SDK ortamı etkinleştirildikten sonra):
    python3 tidl_derle.py --model model/sifir_atik_320.onnx \
        --kalibrasyon-klasor kalibrasyon/ --artifacts artifacts/

DOĞRULA: Bu betik, SDK ortamı kurulu bir PC'de çalıştırılmalıdır. Aşağıdaki
provider_options anahtarlarının tamamı SDK 11.0 belgelerinde tek tek doğrulanmadı;
"DOĞRULA" ile işaretli yerler SDK'daki örnek betiklerle karşılaştırılmalıdır.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

IMGSZ = 320
MIN_KALIBRASYON = 20
MAX_KALIBRASYON = 100
UZANTILAR = ("*.jpg", "*.jpeg", "*.png", "*.bmp")


ONISLEME = "ultralytics"  # "yolox": BGR, 0-255, görüntü sol üstte (114 dolgu), TI YOLOX-lite zoo modelleri


def goruntu_hazirla_yolox(yol):
    img = cv2.imread(yol)
    if img is None:
        raise IOError(f"Görüntü okunamadı: {yol}")
    h, w = img.shape[:2]
    oran = min(IMGSZ / h, IMGSZ / w)
    yeni_w, yeni_h = int(round(w * oran)), int(round(h * oran))
    kucuk = cv2.resize(img, (yeni_w, yeni_h), interpolation=cv2.INTER_LINEAR)
    tuval = np.full((IMGSZ, IMGSZ, 3), 114, dtype=np.uint8)
    tuval[:yeni_h, :yeni_w] = kucuk
    return np.transpose(tuval.astype(np.float32), (2, 0, 1))[None, ...]  # BGR, 0-255


def goruntu_hazirla(yol):
    if ONISLEME == "yolox":
        return goruntu_hazirla_yolox(yol)
    return goruntu_hazirla_ultralytics(yol)


def goruntu_hazirla_ultralytics(yol):
    """
    Eğitimdeki Ultralytics ön işlemine yakın bir letterbox (114 dolgu),
    BGR->RGB, [0,1] normalizasyon ve NCHW float32 çıktı üretir.

    DOĞRULA: TIDL'in girdi normalizasyonunu model içinde mi yoksa
    provider/advanced_options üzerinden mi beklediği SDK belgesiyle kontrol edilmeli.
    """
    img = cv2.imread(yol)
    if img is None:
        raise IOError(f"Görüntü okunamadı: {yol}")
    h, w = img.shape[:2]
    oran = min(IMGSZ / h, IMGSZ / w)
    yeni_w, yeni_h = int(round(w * oran)), int(round(h * oran))
    resized = cv2.resize(img, (yeni_w, yeni_h), interpolation=cv2.INTER_LINEAR)
    tuval = np.full((IMGSZ, IMGSZ, 3), 114, dtype=np.uint8)
    dx, dy = (IMGSZ - yeni_w) // 2, (IMGSZ - yeni_h) // 2
    tuval[dy:dy + yeni_h, dx:dx + yeni_w] = resized
    rgb = cv2.cvtColor(tuval, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    return np.transpose(x, (2, 0, 1))[None, ...]  # 1x3x320x320


def kalibrasyon_listesi(klasor, adet_min=MIN_KALIBRASYON, adet_max=MAX_KALIBRASYON):
    dosyalar = []
    for u in UZANTILAR:
        dosyalar.extend(glob.glob(os.path.join(klasor, u)))
    dosyalar = sorted(dosyalar)
    if not (adet_min <= len(dosyalar) <= adet_max):
        raise ValueError(
            f"Kalibrasyon görüntü sayısı {len(dosyalar)}; {adet_min}-{adet_max} aralığında olmalı."
        )
    return dosyalar


def kutuphaneleri_denetle(tidl_tools):
    """libtidl_onnxrt_EP.so'nun bağımlılıklarından eksik olanları yazdırır (EP açılmazsa ilk bakılacak yer)."""
    yol = os.path.join(tidl_tools, "libtidl_onnxrt_EP.so")
    if not os.path.isfile(yol):
        sys.exit(f"{yol} yok; tidl_tools doğru açılmamış.")
    try:
        cikti = subprocess.run(["ldd", yol], capture_output=True, text=True).stdout
    except OSError:
        return
    eksik = [s.strip() for s in cikti.splitlines() if "not found" in s]
    if eksik:
        print("[derle] EKSİK KÜTÜPHANELER (LD_LIBRARY_PATH ya da apt paketi gerekli):")
        print("\n".join("   " + e for e in eksik))
        sys.exit("Eksik kütüphaneler yüzünden TIDL açılamaz.")


def derle(args):
    kalibrasyon = kalibrasyon_listesi(args.kalibrasyon_klasor)
    # TIDL boş olmayan klasörü reddeder ("artifacts_folder is not empty"); önce temizle.
    if os.path.isdir(args.artifacts):
        shutil.rmtree(args.artifacts)
    os.makedirs(args.artifacts, exist_ok=True)
    artifacts = os.path.abspath(args.artifacts)
    if not artifacts.endswith(os.sep):
        artifacts += os.sep  # DOĞRULA: örneklerde artifacts_folder sonunda / ile veriliyor

    tidl_tools = args.tidl_tools or os.environ.get("TIDL_TOOLS_PATH")
    if not tidl_tools:
        raise ValueError("--tidl-tools verilmeli veya TIDL_TOOLS_PATH ortam değişkeni ayarlanmalı.")

    # edgeai-tidl-tools 11_00_08_00 örnekleri (onnxrt_ep.py): derleme için 'TIDLCompilationProvider',
    # çıkarım için 'TIDLExecutionProvider' kullanılır. Seçenek adları common_utils.py'deki gibidir.
    provider = "TIDLCompilationProvider"
    provider_options = {
        "tidl_tools_path": tidl_tools,
        "artifacts_folder": artifacts,
        "platform": "J7",
        "version": "7.2",
        "tensor_bits": args.tensor_bits,
        "debug_level": args.debug_level,
        "accuracy_level": args.accuracy_level,   # 1: gelişmiş bias kalibrasyonu
        "max_num_subgraphs": 16,
        "advanced_options:calibration_frames": len(kalibrasyon),
        "advanced_options:calibration_iterations": args.kalibrasyon_iterasyon,
    }
    if args.cikti_16bit:
        # Ultralytics çıktısı kutu (0-320) ve skor (0-1) değerlerini tek tensörde birleştirir;
        # 8 bit'te skorlar bozulabilir. Çıktı tensörlerini 16 bit tutuyoruz.
        import onnx
        adlar = ",".join(o.name for o in onnx.load(args.model).graph.output)
        provider_options["advanced_options:output_feature_16bit_names_list"] = adlar
        print(f"[derle] 16 bit çıktılar: {adlar}")

    # TI örnekleri derlemeden önce şekil çıkarımı yapar; aksi halde ara tensörlerin boyutu "unknown" kalır.
    import onnx
    gecici = os.path.join(args.artifacts + "_model", os.path.basename(args.model))
    os.makedirs(os.path.dirname(gecici), exist_ok=True)
    shutil.copy(args.model, gecici)
    onnx.shape_inference.infer_shapes_path(gecici, gecici)
    args.model = gecici
    if args.cekirdek_sayisi > 1:
        provider_options["advanced_options:inference_mode"] = args.cikarim_modu
        provider_options["advanced_options:num_cores"] = args.cekirdek_sayisi
        print(f"[derle] Çok çekirdek: mod {args.cikarim_modu}, {args.cekirdek_sayisi} C7x")
    if args.meta_prototxt:
        provider_options["object_detection:meta_layers_names_list"] = os.path.abspath(args.meta_prototxt)
        provider_options["object_detection:meta_arch_type"] = args.meta_arch_tipi
        print(f"[derle] Meta-mimari: {args.meta_prototxt} (tip {args.meta_arch_tipi})")
    if args.deny_tur:
        provider_options["deny_list:layer_type"] = args.deny_tur
        print(f"[derle] CPU'ya bırakılan katman türleri: {args.deny_tur}")
    kutuphaneleri_denetle(tidl_tools)
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        sys.exit("TIDLCompilationProvider yok: onnxruntime_tidl tekerleği kurulu değil "
                 f"(görünen provider'lar: {ort.get_available_providers()}).")

    so = ort.SessionOptions()
    print(f"[derle] Model: {args.model}")
    print(f"[derle] Kalibrasyon görüntüsü: {len(kalibrasyon)}")
    print(f"[derle] Artifacts: {artifacts}")

    t0 = time.time()
    # Derleme oturumu: TIDL artifacts'ı bu oturum oluşturulurken/çalıştırılırken üretir.
    sess = ort.InferenceSession(
        args.model,
        sess_options=so,
        providers=[provider, "CPUExecutionProvider"],
        provider_options=[provider_options, {}],
    )
    # EP açılamazsa onnxruntime sessizce CPU'ya düşer; bu durumda derleme olmaz, hata ver.
    # Derleme oturumu provider listesinde TIDLExecutionProvider adıyla görünebilir; ikisi de geçerli.
    if sess.get_providers()[0] not in ("TIDLCompilationProvider", "TIDLExecutionProvider"):
        sys.exit(f"HATA: TIDLCompilationProvider başlatılamadı (provider'lar: {sess.get_providers()}). "
                 "Yukarıdaki 'EP Error' ve eksik kütüphane çıktısına bakın; LD_LIBRARY_PATH'in "
                 "tidl_tools klasörünü içerdiğinden emin olun.")
    girdi_adi = sess.get_inputs()[0].name

    # Kalibrasyon: her görüntü ile bir çıkarım çalıştırılır.
    for i, yol in enumerate(kalibrasyon, 1):
        x = goruntu_hazirla(yol)
        sess.run(None, {girdi_adi: x})
        if i % 10 == 0 or i == len(kalibrasyon):
            print(f"[derle] kalibrasyon {i}/{len(kalibrasyon)}")

    del sess  # derleme çıktıları oturum kapanırken de yazılabilir
    cikti = [f for f in os.listdir(artifacts) if f.endswith(".bin")]
    if not cikti:
        sys.exit(f"HATA: {artifacts} içinde derlenmiş .bin dosyası yok; derleme başarısız. "
                 f"İçerik: {sorted(os.listdir(artifacts))}")
    print(f"[derle] Derlenmiş dosyalar: {sorted(cikti)}")
    print(f"[derle] Bitti: {time.time() - t0:.1f} sn")
    print(f"[derle] Artifacts klasörü: {artifacts}")
    print("[derle] Derleme raporu ve alt graf bilgisi artifacts içinde aranmalı (README'ye yazılacak).")


def main():
    p = argparse.ArgumentParser(description="ONNX -> TIDL derleme (PC, edgeai-tidl-tools SDK 11.0)")
    p.add_argument("--model", required=True, help="ONNX model yolu")
    p.add_argument("--kalibrasyon-klasor", required=True, help="20-100 adet kalibrasyon görüntüsü")
    p.add_argument("--artifacts", default="artifacts", help="TIDL çıktılarının yazılacağı klasör")
    p.add_argument("--tidl-tools", default=None, help="edgeai-tidl-tools kök yolu (yoksa TIDL_TOOLS_PATH)")
    p.add_argument("--debug-level", type=int, default=0)
    p.add_argument("--accuracy-level", type=int, default=1)
    p.add_argument("--kalibrasyon-iterasyon", type=int, default=10)
    p.add_argument("--meta-prototxt", default=None, help="TI YOLOX-lite için .prototxt (tespit katmanı)")
    p.add_argument("--meta-arch-tipi", type=int, default=6, help="6 = YOLOX")
    p.add_argument("--cekirdek-sayisi", type=int, default=1, help="kullanılacak C7x sayısı (2 = çekirdek 0 ve 1)")
    p.add_argument("--cikarim-modu", type=int, default=2, choices=[1, 2],
                   help="1 = yüksek verim (N kare paralel), 2 = düşük gecikme (tek kare N çekirdekte)")
    p.add_argument("--onisleme", choices=["ultralytics", "yolox"], default="ultralytics")
    p.add_argument("--girdi-boyutu", type=int, default=320, help="kare girdi kenarı (zoo testi için 224)")
    p.add_argument("--tensor-bits", type=int, default=8, choices=[8, 16])
    p.add_argument("--deny-tur", default="", help='CPU\'da kalacak katman türleri, ör. "Sigmoid,Mul"')
    p.add_argument("--cikti-16bit", action="store_true", help="çıktı tensörlerini 16 bit tut (deneysel)")
    args = p.parse_args()
    global IMGSZ, ONISLEME
    IMGSZ = args.girdi_boyutu
    ONISLEME = args.onisleme

    if not os.path.isfile(args.model):
        sys.exit(f"ONNX dosyası bulunamadı: {args.model}")
    derle(args)


if __name__ == "__main__":
    main()
