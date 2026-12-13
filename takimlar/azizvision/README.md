# AzizVision

Sabit sokak ve yaya geçidi kamerasında yayanın 17 eklemli gelecek pozunu (yeşil hayalet iskelet) ve yaklaşan aracın rotasını 0,5–2,0 saniye ileri tahmin ederek çevrimdışı proaktif çarpışma uyarısı (TTC) üreten Edge AI sistemi.

## Problem ve kullanım senaryosu

Yaya geçitlerinde ve dar sokaklarda klasik kamera sistemleri yalnızca yayanın o anki kutusunu tespit eder; yayanın kaldırımda duracağını mı yoksa yaklaşan bir aracın şeridine adım atacağını mı ayırt edemez. Bu gecikme, 40–50 km/sa hızla gelen bir araç için kritik fren mesafesinin kaybedilmesine yol açar.

AzizVision, bulut gecikmesi ve gizlilik riski olmadan tamamen **T3 Gemstone O1** kartı üzerinde çevrimdışı çalışır. Kalça yönelimi, omuz dönüşü ve adım ivmesini analiz ederek yayanın +0,5 s, +1,0 s ve +2,0 s sonraki 17 eklemli iskeletini (yeşil hayalet iskelet) ve aracın tahmini rotasını çıkarır; şerit poligonu üzerinde kesişim (TTC) öngördüğünde erken uyarı verir.

## Donanım düzeneği

- **Hedef kart:** T3 Gemstone O1 (TI AM67A / J722S — 4× Cortex-A53, 2× C7x DSP + MMA, 4 TOPS INT8).
- **Kamera:** Sabit sokak/yaya geçidi konumuna yerleştirilmiş USB UVC veya MIPI CSI RGB kamera (20 FPS, 640×360 / 640×480 yerel okuma).
- **İşletim sistemi ve SDK:** T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai 11.0` (`edgeai-tidl-tools 11_00_06_00`).
- **Ağ:** Çıkarım ve değerlendirme sırasında %100 çevrimdışı (sıfır bulut/sunucu bağlantısı).

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (referans OS'taki TI onnxruntime, numpy ve opencv korunur)
pip install -r takimlar/azizvision/requirements.txt

# İsteğe bağlı: T3-GEM-O1 üzerinde TIDL 11.0 (11_00_06_00) derlemesi
python3 takimlar/azizvision/training/tidl_derle.py \
  --onnx takimlar/azizvision/model/simlpe_2d.onnx \
  --cikti-dir takimlar/azizvision/model/simlpe_2d_tidl

# Canlı uygulamayı çalıştırma
cd takimlar/azizvision && python3 src/canli.py --kaynak 0 --model-dir model

# test-seti/ ile çevrimdışı değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim azizvision
```

## Model

- **Mimari:** Üç aşamalı hibrit hat: (1A) `YOLOX-s-human-pose-ti-lite` (640×640 uint8, 17 COCO eklem), (1B) `YOLOX-nano-lite` (416×416 uint8, araç tespiti), (2B) özel eğitimli 2B `siMLPe` DCT-MLP (`SiMLPe2D`, 123.106 parametre, girdi/çıktı `(1, 34, 1, 24)` 4B NCHW, yalnızca `Conv`, `Relu`, `Add`) + (2A/3) Singer sönümlü ivme Kalman filtresi, ağaç sıralı kemik uzunluğu projeksiyonu ve şerit poligonu TTC motoru.
- **Model biçimi:** ONNX (opset 13) + T3-GEM-O1 için TIDL 11.0 (`11_00_06_00`) INT8 derleme artefaktları.
- **Model dosyaları:** Özel eğitilmiş `model/simlpe_2d.onnx` (483,1 KB) ve `model/kalibrasyon.json` doğrudan `takimlar/azizvision/model/` klasöründedir; `YOLOX-Pose` / `YOLOX-Nano` temel modelleri O1 saha paketlemesinde `model/` altına eklenir.
- **Görev türü:** 2B insan poz öngörüsü (17 eklem, +0,5/+1,0/+2,0 sn) + araç yörünge tahmini ve proaktif TTC çarpışma uyarısı.
- **Başarım metriği ve gerekçesi:** Birincil metrik **`N-MPJPE@1.0s`** (gövde boyuna göre normalize ortalama eklem konum hatası, düşük daha iyi). Yayanın 1 saniye sonraki duruş ve adım yönünü kameraya olan uzaklıktan bağımsız ölçtüğü için doğrudan erken uyarı kalitesini yansıtır; `bone_len_err_pct` ve `ttc_warning_f1` ile desteklenir.
- **Eğitim verisi:** Açık lisanslı **CMU MoCap** (2.548 BVH dosyası → 4 sanal sokak kamerası açısı, 20 FPS, özne-ayrık **97.364 eğitim / 20.928 doğrulama** DCT penceresi) ve **JAAD** sokak yaya XML etiketleri (346 video → 671 anonim sayısal iz, 121.133 kare; ham görüntü kullanılmaz). Ön işlenmiş sayısal paket GitHub Release `data-v1` olarak paylaşılmıştır.
- **Test verisi:** `takimlar/azizvision/test-seti/` klasöründe eğitim verisinden tamamen ayrı 5 kontrollü senaryo × 80 kare = **400 kare** (640×360 JPG, `<=500` sınırı içinde; `meta.json` + `diziler/dizi_001..005/etiketler.json`). Sıfır kişisel veri içerir; ayrıntılar `test-seti/README.md` dosyasındadır.
- **Eğitim süreci:** `training/egit_ongorucu.py` ile PyTorch üzerinde 12 epoch, AdamW (`lr=1.5e-3`, CosineAnnealingLR), batch size 256 ve fizik-bilgili kayıp (`L = L_pos + 0.5*L_vel + 0.3*L_bone + 0.1*L_acc`) ile eğitilmiştir. Ardından `training/kalibre_et.py` ile 5.000 doğrulama örneğinde split-conformal `q90` belirsizlik eşikleri hesaplanmıştır.
- **Hızlandırıcıya derleme:** `training/tidl_derle.py` ile `edgeai-tidl-tools 11_00_06_00` kullanılarak INT8 (`tensor_bits=8`) derlenir; `simlpe_2d.onnx` yalnızca `Conv`, `Relu`, `Add` içerdiğinden tek %100 C7x alt grafiğine derlenmeye uygundur.
- **Hızlandırıcıda / CPU'da çalışan kısım:** `YOLOX-Pose`, `YOLOX-Nano` ve `simlpe_2d.onnx` C7x/MMA hızlandırıcısında (`TIDLExecutionProvider`); çoklu takipçi, Singer Kalman, kemik projeksiyonu ve TTC poligon kesişimi (<1 ms) Cortex-A53 CPU üzerinde çalışır.
- **Hazır model kullanıldıysa:** Ön uç tespit için TI Edge AI Model Zoo (Apache-2.0) `YOLOX-s-human-pose-ti-lite` ve `YOLOX-nano-lite` kullanılır; ana öngörü modeli `simlpe_2d.onnx` sıfırdan tarafımızca eğitilmiştir.

## Sonuçlar

Çevrimdışı `degerlendir.sh` ile `test-seti/` (400 kare) üzerinde elde edilen **4’lü ablasyon** ve CMU MoCap doğrulama sonuçları *(T3-GEM-O1 C7x DSP donanım FPS/gecikme ölçümleri fiziksel kart üzerinde `sudo python3 olcum/calistir.py --takim azizvision` çalıştırıldıktan sonra güncellenecektir)*:

| Metrik | Değer (CPU Referans — `degerlendir.sh`) |
|---|---|
| `N-MPJPE@1.0s` (AzizVision Hibrit) | **0.35478** |
| `N-MPJPE@0.5s` / `@2.0s` | **0.19345** / **0.87305** |
| Kemik uzunluğu hatası (`bone_len_err_pct`) | **0.00003%** (~%0,0) |
| TTC Erken Uyarı F1 (`ttc_warning_f1`) | **0.9226** |
| Öngörü gecikmesi ortalama / p95 (x86 CPU) | 3.115 ms / 3.240 ms |
| CMU MoCap Doğrulama `N-MPJPE@1.0s` (20.928 pencere) | **0.2456** (Zero-Vel: 0.2884, **-%14,8**) |

**4’lü Ablasyon Karşılaştırması (`test-seti/`, düşük daha iyi):**

| Yöntem | N-MPJPE @ 0.5s | N-MPJPE @ 1.0s | N-MPJPE @ 2.0s |
|---|---:|---:|---:|
| A · Sabit Konum (Zero-Velocity) | 0.59238 | 1.00036 | 1.95649 |
| B · Yalnız Singer Kalman | 0.31124 | 0.35540 | 0.88246 |
| C · Yalnız 2B DCT-MLP (`simlpe_2d.onnx`) | 0.51414 | 0.98357 | 1.93157 |
| **D · AzizVision Hibrit (Kalman + DCT-MLP + Kemik)** | **0.19345** | **0.35478** | **0.87305** |

T3-GEM-O1 üzerinde `TIDLExecutionProvider` (C7x DSP) ve `--cpu` (`CPUExecutionProvider`) hız karşılaştırması kart üzerindeki resmi `olcum/calistir.py` koşusundan sonra buraya eklenecektir.

## Demo videosu

T3-GEM-O1 kartında kesintisiz 30–90 saniyelik canlı demo videosu saha çekimi tamamlandığında YouTube (liste dışı / herkese açık) bağlantısı olarak eklenecektir.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde mimari tasarım incelemesi, veri ön işleme betikleri, PyTorch/ONNX eğitim hattı, birim testleri ve dokümantasyon taslakları için Devin (Cognition AI) kodlama asistanı kullanılmıştır; tüm kodlar ve deney sonuçları ekip tarafından denetlenmektedir.

## Takım ve lisans

- **Takım:** AzizVision
- **Takım Kaptanı:** `zynordev`
- **Üyeler:** `zynordev` (diğer ekip üyelerinin GitHub kullanıcı adları teslim öncesi eklenecektir)
- **Danışman:** Takım başvuru formunda beyan edilecektir
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** CMU MoCap (`una-dinosauria/cmu-mocap`, akademik/açık kullanım), JAAD (`ykotseruba/JAAD`, MIT/akademik kullanım — yalnızca sayısal XML etiketleri), TI Edge AI Model Zoo / YOLOX-Lite (Apache-2.0), PyTorch (BSD-3-Clause), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime (MIT).
