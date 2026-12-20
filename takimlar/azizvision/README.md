# AzizVision

Sabit sokak ve yaya geçidi kamerasında yayanın 17 eklemli gelecek pozunu (yeşil hayalet iskelet) ve yaklaşan aracın rotasını 0,5–2,0 saniye ileri tahmin ederek çevrimdışı proaktif çarpışma uyarısı (TTC) üreten Edge AI sistemi.

## Problem ve kullanım senaryosu

Yaya geçitlerinde ve dar sokaklarda klasik kamera sistemleri yalnızca yayanın o anki kutusunu tespit eder; yayanın kaldırımda duracağını mı yoksa yaklaşan bir aracın şeridine adım atacağını mı ayırt edemez. Bu gecikme, 40–50 km/sa hızla gelen bir araç için kritik fren mesafesinin kaybedilmesine yol açar.

AzizVision, bulut gecikmesi ve gizlilik riski olmadan tamamen **T3 Gemstone O1** kartı üzerinde çevrimdışı çalışır. Kalça yönelimi, omuz dönüşü ve adım ivmesini analiz ederek yayanın +0,5 s, +1,0 s ve +2,0 s sonraki 17 eklemli iskeletini (yeşil hayalet iskelet) ve aracın tahmini rotasını çıkarır; şerit poligonu üzerinde kesişim (TTC) öngördüğünde erken uyarı verir.

## Donanım düzeneği

- **Hedef kart:** T3 Gemstone O1 (TI AM67A / J722S — 4× Cortex-A53, 2× C7x DSP + MMA, 4 TOPS INT8).
- **Kamera:** Sabit sokak/yaya geçidi konumuna yerleştirilmiş USB UVC veya MIPI CSI RGB kamera. USB kameradan doğrudan 640×480 istenir; hat kamera hızında çalışır, öngörü geçmişi 20 Hz'e yeniden örneklenir.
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
  --cikti-dir takimlar/azizvision/model/simlpe_2d_tidl --tensor-bits 16

# Canlı demo: USB kamera + web paneli (http://<kart-ip>:8080/), C7x için root gerekir
cd takimlar/azizvision && sudo python3 src/canli.py --kaynak 0 --model-dir model --web-port 8080 \
  --tespit-aralik 3 --ongoru-cpu --titreme-telafi kapali
#   --kaynak 0                 kamera; açılmazsa kare veren ilk USB kamera seçilir (kartta /dev/video0-1 video çözücüdür)
#   --tespit-aralik 3          tespit 3 karede bir (iki C7x çekirdeği); ara karede çizim Kalman hızıyla kaydırılır
#   --ongoru-cpu               DCT-MLP CPU'da toplu çalışır; C7x çekirdekleri tespit modellerine kalır
#   --titreme-telafi kapali    sabit kamerada kamera hareketi telafisi kapalı (varsayılan: otomatik, uyarlamalı)
#   --gizlilik kapali          canlı yüz/plaka gizlemeyi kapat (varsayılan: açık)
#   --cikti kayit.mp4          işlenmiş görüntüyü kaydet (gizleme kayda da uygulanır)
#   --seri                     en düşük gecikme (boru hattı kapalı)
#   --arac-aralik 1            araç tespiti her tespit karesinde

# Uzun süreli uçtan uca stres testi (4 yaya, tam sistem)
sudo python3 src/stres_testi.py --kare 2000 --yaya 4 --arac-aralik 2 --boru --titreme

# test-seti/ ile çevrimdışı değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim azizvision
```

## Model

- **Mimari:** Üç aşamalı hibrit hat: (1A) `YOLOX-s-human-pose-ti-lite` (640×640, 17 COCO eklem, 274/274 C7x düğümü), (1B) `YOLOX-nano-lite` (416×416, araç tespiti, 283/283 C7x düğümü), (2B) özel eğitimli 2B `siMLPe` DCT-MLP (`SiMLPe2D`, 96 kanal × 4 blok, 231.010 parametre, girdi/çıktı `(1, 34, 1, 24)` 4B NCHW, yalnızca `Conv`, `Relu`, `Add`, **43/43 %100 C7x düğümü**) + (2A/3) Singer sönümlü ivme Kalman filtresi, ağaç sıralı kemik uzunluğu projeksiyonu ve şerit poligonu TTC motoru. Singer Kalman kök öngörüsünü, PIE + JAAD gerçek yaya izleriyle eğitilmiş küçük bir **kök öngörü ağı** (`model/kok_ag.npz`, 42.320 parametre, CPU) düzeltir.
- **Model biçimi:** ONNX (opset 13, statik `(1, 34, 1, 24)`) + T3-GEM-O1 için `edgeai-tidl-tools 11_00_06_00` 16-bit derleme artefaktları (`model/simlpe_2d_tidl/`, 2,0 MB).
- **Model dosyaları:** Özel eğitilmiş `model/simlpe_2d.onnx` (907 KB), `model/simlpe_2d_tidl/` (43/43 C7x, 1 alt-graf) ve `model/kalibrasyon.json` doğrudan `takimlar/azizvision/model/` klasöründedir; `YOLOX-Pose` (`ONR-KD-7060`) ve `YOLOX-Nano` (`ONR-OD-8200`) referans O1 SDK'daki `/opt/model_zoo/` altında TIDL 11.0 derlenmiş olarak hazırdır.
- **Görev türü:** 2B insan poz öngörüsü (17 eklem, +0,5/+1,0/+2,0 sn) + araç yörünge tahmini ve proaktif TTC çarpışma uyarısı.
- **Başarım metriği ve gerekçesi:** Birincil metrik **`N-MPJPE@1.0s`** (gövde boyuna göre normalize ortalama eklem konum hatası, düşük daha iyi). Yayanın 1 saniye sonraki duruş ve adım yönünü kameraya olan uzaklıktan bağımsız ölçtüğü için doğrudan erken uyarı kalitesini yansıtır; `bone_len_err_pct` ile desteklenir. `ttc_warning_f1` yalnız 5 sentetik dizide hesaplandığı için bir sağlık kontrolüdür; tek başına başarım kanıtı sayılmaz. Taban yöntemler, %95 güven aralıkları ve rejim kırılımı için [docs/METRIK_PAKETI.md](docs/METRIK_PAKETI.md).
- **Eğitim verisi:** Açık lisanslı **CMU MoCap** (2.548 BVH dosyası → 4 sanal sokak kamerası açısı, 20 FPS, özne-ayrık **97.364 eğitim / 20.928 doğrulama** DCT penceresi) ve **JAAD gerçek sokak videoları** (CC BY 4.0, 346 klip, 1920×1080). JAAD'de her yaya kutusu kırpılıp kendi `YOLOX-s-pose` modelimizle 17 eklem çıkarılmış (`training/jaad_poz_cikar.py`), izler kalite filtresinden geçirilip 30→20 FPS'e örneklenmiştir (`training/jaad_poz_pencere.py`). JAAD'in resmî video-ayrık bölümü kullanılır: **7.882 eğitim** (200 video), **297 doğrulama** (29 video), **1.337 test** (117 video) penceresi. Böylece model, ileride sahada göreceği dedektör gürültüsünü taşıyan gerçek yürüyüşlerle eğitilir. Depoya yalnız sayısal eklem koordinatları girer; görüntü, yüz ya da kişisel veri girmez. Ön işlenmiş CMU paketi GitHub Release `data-v1` olarak paylaşılmıştır.
- **Test verisi:** `takimlar/azizvision/test-seti/` iki kaynaktan oluşur. (1) 5 kontrollü sentetik senaryo × 80 kare = **400 kare** (640×360 JPG, araç ve TTC olayları içerir; `dizi_001..005`). (2) **JAAD resmî test bölümünden 24 gerçek video dizisi** (14 video, 1.803 kare @20 FPS, `dizi_101..124`). Bu diziler sabit kameralıdır, yani yalnız ego aracın durduğu anlar seçilmiştir (kavşak kamerası senaryosu). Seçim kuralları önceden sabitlendi (`training/gercek_test_seti_uret.py`) ve yalnız `etiketler.json` (sayısal eklemler) içerir, görüntü içermez. Hiçbir test videosu eğitimde ya da model seçiminde kullanılmamıştır. `degerlendir.sh`, kaynak bazlı metrikleri (`sentetik_*`, `jaad_gercek_*`) `ek_metrikler` altında ayrıca raporlar.
- **Eğitim süreci:** `training/egit_ongorucu.py` ile PyTorch üzerinde (RTX 4060) eğitilmiştir: 15 epoch, AdamW (`lr=1.5e-3`, CosineAnnealingLR) ve fizik-bilgili kayıp (`L = L_pos + 0.5*L_vel + 0.3*L_bone + 0.1*L_acc`). Eğitim verisi CMU ile 4 kez tekrarlanan JAAD eğitim pencerelerinin karışımıdır. En iyi epoch, **JAAD gerçek-video doğrulama** `N-MPJPE@1.0s` değerine göre seçilir. Singer Kalman parametreleri (α, σ ölçeği, R çarpanı; 36 aday) yine yalnız JAAD doğrulamasında seçilmiştir (`training/gercek_kalibre.py`). Split-conformal `q90` belirsizlik eşikleri `training/kalibre_et.py` ile hesaplanır. Gerçek videoda, kökü de içeren tam hata için ayrı bir kalibrasyon yapılmıştır; JAAD testinde %88,6 kapsama verir (hedef %90).
- **Hızlandırıcıya derleme:** `training/tidl_derle.py` ile `edgeai-tidl-tools 11_00_06_00` (AM67A araç seti, WSL Ubuntu 22.04) kullanılarak **16-bit** (`--tensor-bits 16`) derlenmiştir (`model/simlpe_2d_tidl/`). Kalibrasyon seti 64 penceredir: girdi ve çıktı tepe değerine göre seçilmiş 24 uç pencere + 40 rastgele CMU/JAAD eğitim penceresi. INT8 ile 16-bit TIDL PC emülatöründe karşılaştırıldı; emülatörün sonucu kart ölçümüyle birebir aynıdır (0.52871). INT8, gerçek videoda ML kazancının yaklaşık üçte ikisini siliyordu (aşağıdaki nicemleme satırına bakın). Doğrulanan `allowedNode.txt` çıktısı: **43 / 43 düğüm C7x DSP, 0 CPU düğümü, 1 alt-graf**.
- **Hızlandırıcıda / CPU'da çalışan kısım:** `YOLOX-Pose`, `YOLOX-Nano` ve `simlpe_2d.onnx` C7x/MMA hızlandırıcısında (`TIDLExecutionProvider`); çoklu takipçi, Singer Kalman, kök öngörü ağı, kemik projeksiyonu, TTC poligon kesişimi ve yüz/plaka gizleme Cortex-A53 CPU üzerinde çalışır. Canlı demoda iki tespit modeli kartın iki C7x çekirdeğine ayrılır; öngörü modeli `--ongoru-cpu` ile CPU'da kalabalıktaki tüm yayalar için tek toplu çağrıyla çalışır (`model/simlpe_2d_toplu.onnx`, aynı ağırlıklar, batch boyutu sembolik).
- **Hazır model kullanıldıysa:** Ön uç tespit için TI Edge AI Model Zoo (Apache-2.0) `YOLOX-s-human-pose-ti-lite` ve `YOLOX-nano-lite` kullanılır; ana öngörü modeli `simlpe_2d.onnx` sıfırdan tarafımızca eğitilmiştir.

## Sonuçlar

Gerçek **T3 Gemstone O1 (`o1-04`, TI AM67A / J722S, `t3-gem-o1-edgeai 11.0`)** kartı üzerinde ağ-izole `sudo python3 olcum/calistir.py --takim azizvision` (`basarili`, `tidl_c7x_aktif = 1`) ile elde edilen resmî sonuçlar:

| Metrik | Değer (T3-GEM-O1 `TIDLExecutionProvider` — Resmî `olcum/calistir.py`) |
|---|---|
| `N-MPJPE@1.0s` (AzizVision Hibrit + kök öngörü ağı, 16-bit C7x; 5 sentetik + 24 gerçek dizi, 118 pencere) | **0.47499** (kök ağı öncesi: 0.52370, **−%9,3**; Singer Kalman: 0.52269; FP32 CPU: 0.456) |
| `N-MPJPE@0.5s` / `@2.0s` (16-bit C7x) | **0.24775** / **1.25693** (kök ağı öncesi: 0.26813 / 1.31198) |
| ↳ Yalnız gerçek JAAD dizileri `@0.5s` / `@1.0s` (88 pencere) | **0.25534** / **0.50826** (kök ağı öncesi: 0.29164 / 0.59187; Kalman: 0.30359 / 0.59740) |
| ↳ Yalnız sentetik diziler `@0.5s` / `@1.0s` (30 pencere) | **0.22549** / 0.37741 (kök ağı öncesi: 0.19916 / 0.32373; Kalman @1.0s: 0.30354 — **bu kaynakta Kalman daha iyi**, bkz. kök öngörü ağı bölümü) |
| Kök (kalça merkezi) uç hata `root_fde_1.0s` | **0.37586** |
| Kemik uzunluğu hatası (`bone_len_err_pct`) | **0.00008%** (~%0,0) |
| TTC Erken Uyarı F1 / Ortalama Erken Uyarı Süresi (yalnız sentetik diziler; **sağlık kontrolü**, kanıt değil) | 0.9226 / 0.401 s |
| Resmî `olcum/calistir.py` öngörü aşaması FPS / Ort. / p95 (bkz. Ölçüm notları) | **91.75 FPS** / **10.90 ms** / **14.26 ms** (19 Aralık 2026, güncel kod). Canlı hat için yapılan skaler Kalman ve toplu hesap iyileştirmeleri öngörü aşamasını da hızlandırdı; doğruluk alanlarının tamamı önceki ölçümle birebir aynıdır. Önceki ölçüm: 69.29 FPS / 14.43 ms / 15.70 ms; kök ağı öncesi: 74.18 FPS / 13.48 ms / 14.59 ms. |
| JAAD resmî test bölümü, hibrit `N-MPJPE@1.0s` (1.337 pencere, 117 video, FP32) | **1.128** (önceki model 1.209, **−%6,7**; Zero-Vel 2.350) |
| CMU MoCap Doğrulama `N-MPJPE@1.0s` (20.928 pencere) | **0.2468** (Zero-Vel: 0.2884, **−%14,4**) |
| JAAD gerçek-video doğrulama, lokal poz `N-MPJPE@1.0s` (297 pencere) | **0.231** (Zero-Vel: 0.294, **−%21**) |

**Gerçek veri ve model boyutu ablasyonu** (JAAD resmî test bölümü, 1.337 pencere, hibrit `N-MPJPE@1.0s`, FP32; Singer parametreleri her satırda JAAD doğrulamasında ayrı seçilmiştir):

| Öngörü modeli | Eğitim verisi | JAAD test @1.0s |
|---|---|---:|
| 64 kanal (önceki teslim, Singer varsayılan) | CMU | 1.209 |
| 64 kanal (önceki teslim, Singer JAAD-val ayarlı) | CMU | 1.176 |
| 96 kanal | CMU | 1.167 |
| 64 kanal | CMU + JAAD | 1.141 |
| **96 kanal (teslim)** | **CMU + JAAD** | **1.128** |

**Hızlandırıcı nicemleme karşılaştırması** (JAAD test, 446 pencere, hibritin Kalman'a göre kazancı @1.0s; TIDL PC emülatörü, kart ölçümüyle birebir doğrulandı): FP32 −%1,45; INT8 −%0,42; 16-bit −%0,79; **16-bit + uç-pencere kalibrasyonu −%0,91 (teslim)**. Öngörü modeli küçük olduğundan 16-bit'in hız maliyeti ihmal edilebilir: öngörü aşaması 75,6 FPS'ten 74,2 FPS'e iner.

**Uçtan uca stres testi** (`src/stres_testi.py`, T3-GEM-O1, üç model C7x'te seri, 2.000 kare, kare başına ön/son işleme dahil):

| Ölçüt | Değer |
|---|---|
| Uçtan uca FPS / ortalama gecikme | **11,20** / 89,24 ms |
| Gecikme p50 / p95 / p99 / en kötü | 88,92 / 91,19 / 95,19 / 104,41 ms |
| Aşama ortalamaları (poz / araç / öngörü) | 55,98 / 19,54 / 13,72 ms |
| İlk 200 kare / son 200 kare ortalaması (ısıl kısma) | 89,25 / 89,85 ms |
| SoC sıcaklığı başı → sonu (en yüksek bölge) | 60,80 → 66,40 °C |
| Bellek (RSS) başı → sonu | 563,20 → 563,60 MB |

**Kalabalık, hız ve titreme iyileştirmeleri — kart ölçümü** (`src/stres_testi.py`, T3-GEM-O1, üç model C7x; 1–5. satırlar 400 kare, 6. satır 2.000 kare; `--yaya 4`: öngörü aşaması aynı anda 4 yayayı izler):

| Yapılandırma | Uçtan uca FPS | Gecikme ort. / p99 | Öngörü aşaması |
|---|---:|---:|---:|
| 1 · Önceki hat, 1 yaya | 11,19 | 89,3 / 92,7 ms | 13,7 ms |
| 2 · Önceki hat, 4 yaya (kişi başına `ongor`) | 7,73 | 129,4 / 138,9 ms | 52,9 ms |
| 3 · + toplu öngörü (`ongor_toplu`) | 10,01 | 99,9 / 104,9 ms | 24,4 ms |
| 4 · + araç tespiti 2 karede bir (`--arac-aralik 2`) | 11,05 | 90,5 / 106,1 ms | 24,6 ms |
| 5 · + iki aşamalı boru hattı | 13,18 | 151,6 / 193,5 ms | 45,8 ms |
| **6 · + titreme telafisi (tam sistem, 2.000 kare)** | **13,38** | 149,5 / 159,6 ms | 54,6 ms |

- **Toplu öngörü:** Singer Kalman, medyanlar ve kemik projeksiyonu kişi ekseninde vektörleşir; yalnız DCT-MLP kişi başına C7x'te çalışır, çünkü TIDL derlemesi sabit tek örneklidir (batch=1). Kartın CPU'sunda öngörü süresi 1 yaya 14,8 → 13,7 ms, 4 yaya 55,0 → 26,5 ms, 8 yaya 110,9 → 43,3 ms (2,6×). Sonuçlar kişi başına `ongor` ile aynıdır; `tests/test_ongor_toplu.py` bunu doğrular. 4 yayalı sahnede uçtan uca hız %29,5 artar (7,73 → 10,01 FPS).
- **Araç tespiti atlama:** Tespit yapılmayan karelerde araç kutusu Singer Kalman ile şimdiki zamana ilerletilir. Aynı kutuyu tekrar ölçüm olarak vermek Kalman'a sahte "durdu" bilgisi olurdu; bu yüzden takipçi o karede araç izlerine dokunmaz.
- **Boru hattı ödünleşimi:** C7x bir sonraki karenin tespitini yaparken CPU bu karenin takip, öngörü ve çizimini yapar. Verim 4 yayada 7,73'ten 13,38 FPS'e çıkar (+%73). Kare başına gecikme ise iki aşama süresine uzar (~150 ms). Öngörü 1–2 s ileriye baktığı için bu gecikme uyarı süresinin küçük bir kısmıdır. En düşük gecikme için `src/canli.py --seri` kullanılabilir. Öngörü aşamasının boru hattında uzaması, tespit iş parçacığının ön/son işlemesiyle CPU paylaşımından gelir.
- **Kararlılık:** 2.000 karede ilk ve son 200 kare ortalaması 150,0 / 149,4 ms, yani ısıl kısma yok. En yüksek SoC sıcaklığı 68,5 °C. Bellek ilk karelerde ~15 MB artıp sabitlenir (400 karede +12 MB, 2.000 karede +15 MB), doğrusal sızıntı yok.

**Kamera titremesi telafisi** (`src/kamera_hareketi.py`, ek donanım gerektirmez): Her karede yaya ve araç kutuları maskelenir, arka plandaki köşe noktaları Lucas–Kanade optik akışla izlenir ve RANSAC ile benzerlik dönüşümü (öteleme + dönme + ölçek) kestirilir. Telafi uyarlamalıdır: son 10 karedeki RMS kamera hareketi görüntü genişliğinin %0,08'ini (1920 px'te ~1,5 px) aşarsa, takipçideki tüm geçmiş ve Kalman durumları şimdiki kare koordinatlarına taşınır. Eşik JAAD sabit kamera karelerinde ölçülen dağılımdan seçilmiştir: sabit kamerada kare başına hareket p50 0,51 px, p90 1,04 px; hafif titremede ~2,6 px. Doğrulama `training/titreme_dogrula.py` ile yapılır. JAAD resmî test bölümünün 109 sabit kamera penceresinde video karelerine ve eklemlere gerçekçi direk sallanması + titreme eklenir; kestirici yalnız bozulmuş görüntüyü görür:

| Titreme senaryosu (1920 px) | Telafisiz `N-MPJPE@1.0s` | Uyarlamalı telafi | Kusursuz telafi (üst sınır) | Değişim |
|---|---:|---:|---:|---:|
| Titreme yok | 0.49178 | 0.48877 (pencerelerin %0,9'unda devreye girdi) | — | maliyet yok |
| Hafif (±4 px sallanma, 1 px titreme, ±0,1°) | 0.54621 | 0.50786 | 0.49176 | **−%7,0** |
| Orta (±10 px, 2 px, ±0,3°) | 0.79333 | 0.50406 | 0.49175 | **−%36,5** |
| Şiddetli (±20 px, 4 px, ±0,6°) | 0.72789 | 0.50365 | 0.49180 | **−%30,8** |

Telafili sonuç ~0,504'te sabitlenir; kusursuz telafiye göre kalan ~%2,5'lik fark kestirim hatasından gelir. Bunun büyük kısmı, JAAD'de "duran" aracın kamerasının kendi küçük hareketinin de telafi edilmesidir. Kartta kestirim, boru hattında CPU paylaşımıyla birlikte kare başına 17,5 ms sürer ve ana iş parçacığında tespitle paralel çalışır.

**T3-GEM-O1 Donanım Hız Karşılaştırması — C7x DSP (`TIDLExecutionProvider`) vs Cortex-A53 CPU (`CPUExecutionProvider`):**

| Aşama / Model | C7x Düğüm (Alt-graf) | C7x DSP Ort. / p95 | C7x FPS | Cortex-A53 CPU Ort. | CPU FPS | Hızlanma |
|---|---|---:|---:|---:|---:|---:|
| Stage 1A · `YOLOX-s-pose` (640×640) | **274 / 274** (%100, 1) | **43.14 ms** / 43.29 ms | **23.18** | 3.178,96 ms | 0.31 | **73.7×** |
| Stage 1B · `YOLOX-nano-veh` (416×416) | **283 / 283** (%100, 1) | **10.14 ms** / 10.43 ms | **98.65** | 386,86 ms | 2.58 | **38.2×** |
| Stage 2B · `simlpe_2d` (1×34×1×24, özel) | **43 / 43** (%100, 1) | **1.53 ms** / 1.73 ms | **653.19** | 1,66 ms | 601.21 | **1.1×** |
| **Toplam 3-Model Çıkarım (seri, tek C7x)** | **600 / 600 (%100 C7x)** | **54.81 ms** | **18.24** | 3.567,48 ms | 0.28 | **65.1×** |

> Model bazlı süreler karttaki `TIDLExecutionProvider` ve `CPUExecutionProvider` ile (rastgele girdi, ısınma sonrası ortalama; 17 Aralık 2026) ölçülmüştür. `simlpe_2d` satırı önceki 64 kanallı INT8 modele aittir; teslim edilen 96 kanallı 16-bit modelin etkisi yukarıdaki öngörü aşaması (`olcum/calistir.py`) ve stres testi satırlarında görülür. Toplam satır üç modelin seri toplamıdır; `simlpe_2d` küçük olduğundan CPU'da da hızlıdır, kazanç YOLOX aşamalarındadır.

**4’lü Ablasyon Karşılaştırması (`test-seti/` tamamı: 5 sentetik + 24 gerçek dizi, 118 pencere; T3-GEM-O1 C7x 16-bit, düşük daha iyi):**

| Yöntem | N-MPJPE @ 0.5s | N-MPJPE @ 1.0s | N-MPJPE @ 2.0s |
|---|---:|---:|---:|
| A · Sabit Konum (Zero-Velocity) | 0.79939 | 1.57886 | 3.27119 |
| B · Yalnız Singer Kalman | 0.30023 | 0.52269 | 1.31910 |
| C · Yalnız 2B DCT-MLP (`simlpe_2d.onnx`) | 0.78938 | 1.58874 | 3.29392 |
| D · Hibrit, kök ağı öncesi (Kalman + DCT-MLP + Kemik) | 0.26813 | 0.52370 | 1.31198 |
| **E · AzizVision Hibrit + kök öngörü ağı (teslim)** | **0.24775** | **0.47499** | **1.25693** |

Kök öngörü ağıyla hibrit, üç ufkun üçünde de ortalamada en iyi yöntemdir. Önceki sürüm (D) 1,0 s'de Kalman'ın 0,001 gerisindeydi; teslim sürümü (E) ortalamada 0,048 öndedir. Kazanç gerçek JAAD dizilerinden gelir (0.59740 → 0.50826) ve orada istatistiksel olarak anlamlıdır. Sentetik dizilerde ise E, Kalman'ın gerisindedir (0.37741'e karşı 0.30354). Bu iki kaynak ters yönde çektiği için birleşik sette 1,0 s farkının güven aralığı 0'ı içerir (aşağıdaki dürüst metrik paketine bakın). Ayrıntı "Kök öngörü ağı" bölümündedir.

### Canlı hat: hız, hayalet kararlılığı ve yüz/plaka gizleme

Yukarıdaki stres testi üç modeli tek iş parçacığında art arda çalıştırır. Canlı demoda kullanılan `src/canli.py` hattı, kartın CPU'su darboğaz olduğu için (takip, öngörü ve çizim tek Python iş parçacığında) ayrıca düzenlendi. Bu çalışmadan önce canlı panel 720p videoda 4–5 FPS'te, kalabalık bir caddede 8–10 FPS'te çalışıyordu.

- **İki C7x çekirdeği:** YOLOX-Pose ve YOLOX-Nano iki ayrı C7x çekirdeğinde (`--c7x-cekirdek 1,2`) paralel çalışır. Aynı çekirdekte saniyede ~24, ayrı çekirdeklerde ~36–42 tespit yapılır.
- **Seyrek tespit:** `--tespit-aralik 3` ile tespit, takip ve öngörü üç karede bir yapılır. Ara karelerde son çizim Kalman kök hızıyla kaydırılır; geçmişe uydurma eklem girmez. Kaçırma testinde (JAAD, 20 FPS) ara kare sapması ortalama gövde boyunun 0,127'sidir; yeni giren yaya en fazla 2 kare (66 ms) geç görünür.
- **20 Hz öngörü geçmişi:** Her yayanın geçmişi zaman damgasıyla 20 Hz'e yeniden örneklenir. Böylece model eğitildiği hızda girdi alır ve kök öngörü ağı canlıda da çalışır.
- **Ana iş parçacığı yükü:** Video okuma ve JPEG kodlama ayrı iş parçacıklarındadır. Kalman skaler açılımla, IoU eşleştirme ve TTC vektörel hesaplanır. DCT-MLP kalabalıkta tek toplu CPU çağrısıyla çalışır (`model/simlpe_2d_toplu.onnx`; açılışta tekli çalıştırmayla bit bit aynı olduğu sınanır). Bu değişikliklerin hiçbiri resmî değerlendirme sonucunu değiştirmez (aynı 0.47499).
- **Görsel emniyet:** Bacak IK tabanı (kalça–ayak bileği mesafesi mevcut duruşun 0,8 katından kısa olamaz) hayaletin "havaya uçmasını" önler. Kök hızı saniyede en fazla 3 gövde boyu, dikeyde 1,2 gövde boyu ile sınırlanır; yeni beliren yayada hayalet 8 tespitlik geçmişten sonra çizilir (demo videosunda 900 karede uçan hayalet %0,82 → %0,53). Tam hayalet siluet en yakın 5 kişiye çizilir (`--hayalet-max`).

Kart ölçümü (T3-GEM-O1, 640 px giriş, `--tespit-aralik 3 --ongoru-cpu --titreme-telafi kapali`, 900 kare, izleyiciye teslim edilen kare hızı; ortalama / en kötü 30 karelik pencere; gizleme açık ve kapalı koşular aynı kodla sırayla iki tur dönüşümlü yapıldı). İki halka açık sokak videosu yalnız yerel ölçüm için kullanıldı, depoya ve demoya girmez:

| Sahne | Gizleme kapalı | Gizleme açık (varsayılan) |
|---|---:|---:|
| Kalabalık yaya caddesi (11–16 yaya) | 26,4 / 22,8 FPS | 24,8 / 22,0 FPS |
| Araçlı cadde (yaya + araç) | 33,3 / 27,0 FPS | 32,0 / 26,0 FPS |

Hayalet doğruluğu, canlı koşulda: 88 gerçek JAAD penceresinde, 3 karede bir tespit emüle edilerek gösterilen öngörünün hatası N-MPJPE@0,5 s 0,335 → 0,294, @1,0 s 0,649 → 0,588 (her karede tespitle referans: 0,553). Kalabalık videoda "ayağı gövde boyunun 0,15'inden fazla yukarı kalkan" hayalet oranı %4,69'dan %2,72'ye, "1,3 kattan fazla büyüyen" hayalet oranı %0,88'den %0,26'ya indi.

**Yüz ve plaka gizleme (şartname md. 8):** `src/gizlilik.py`. Canlı panel, kayıt ve pencere çıktısında yüzler kare mozaikle gizlenir; bölge poz modelinin baş eklemlerinden, bunlar yoksa omuzlardan, o da yoksa kişi kutusunun üstünden kestirilir. Yüz kutusu yalnız yüzü kapatır (baş eklemleri ± gövde boyunun 0,22'si; boyun ve omuzlar açık kalır). Plakalar araç kutusunun tampon bandında (yüksekliğin %60–92'si; otobüs, kamyon, motosiklet için ayrı oranlar) yumuşak bulanıklıkla gizlenir. Ek model çalışmaz. İki yöntemde de c×c hücre başına tek değer kalır; görüntü geri döndürülemez. Gizleme, hayalet siluet kurulmadan önce yapılır, çünkü hayalet kişinin kendi pikselinden kurulur. Kısa süre kaçırılan izler Kalman ile şimdiki konuma taşınıp gizlenmeye devam eder; ara karelerde bölgeler kök hızıyla kaydırılır. Kartta her bölge tek `cv2.resize` çağrısıdır (kutu başına ~60–75 µs). Gizleme tespit edilemeyen kişi ya da aracı kapsamaz; bu yüzden rızanın yerini tutmaz ve demo yalnızca onay vermiş yetişkinlerle çekilir. `--arac-kapali` ile araç tespiti kapatılırsa plaka gizlenmez. Testler: `tests/test_gizlilik.py`.

### Kök öngörü ağı (yaya konumu düzeltmesi)

Dürüst metrik paketi, 1,0 s'deki başarının neredeyse tamamının **kök (kalça merkezi) konum öngörüsünden** geldiğini gösterdi. İskelet şeklini öngören DCT-MLP'nin bu ufka katkısı yok denecek kadar azdı. Bu yüzden iyileştirmeyi kök öngörüsüne yönelttik. `training/kok_ag.py` ile eğitilen küçük bir MLP, Singer Kalman'ın 40 karelik kök öngörüsüne bir **artık düzeltme** ekler (`src/ongoru.py`, `KokAg`).

- **Girdi / çıktı:** Son 20 kök konumu ve Kalman'ın 40 karelik öngörüsü (son kareye göre, gövde ölçeğiyle normalize, 120 sayı) → 40 karelik düzeltme (80 sayı). 2 gizli katman × 128 nöron, ReLU, 42.320 parametre. Son katman sıfırla başlatılır; eğitim Kalman'ın kendisinden başlar.
- **Çalışma yeri:** Saf NumPy ile Cortex-A53 CPU'da çalışır, `model/kok_ag.npz` 172 KB'tır. Kartta, aynı oturumda kontrollü ölçüldü: öngörü aşaması kök ağı kapalıyken 13,14 ms, açıkken 14,10–14,31 ms sürer (**+~1 ms**). `duzelt` çağrısının kendisi 0,41 ms'dir. `model/kok_ag.npz` yoksa hat önceki davranışına döner.
- **Yeni eğitim verisi:**
  - **PIE** (anotasyonlar MIT lisanslı, yalnız kutu izleri, video yok): ego aracın durduğu ve yayanın örtülmediği anlardan **11.126 kök penceresi / 511 iz** (`training/pie_kok_izleri.py`). Bölüm: set01–03 + 06 eğitim, set04 doğrulama, set05 test.
  - **JAAD eğitim videoları:** 177 videonun tamamında yayalar kendi `YOLOX-s-pose` modelimizle işlendi ve 4.072 gerçek poz kök penceresi çıkarıldı. Bu çıkarım beş sınıf bilgisayarına ve kartın C7x çekirdeğine dağıtılarak yapıldı. JAAD kutu izleri de ek kaynak olarak kullanıldı.
  - **Sentetik düz hareket penceresi (4.000):** İlk sürüm gerçek yürüyüşe göre eğitildiği için düzgün sentetik harekette fazla düzeltme yapıyordu (sentetik @1.0s 0.324 → 0.602). Bu pencereler, ağa düzgün harekete dokunmamayı öğretir.
- **Model seçimi** yalnız doğrulama verisiyle yapıldı: PIE set04 + JAAD poz-kök doğrulaması @1.0s. Test seti seçimde kullanılmadı.
- **Sonuç (CPU FP32, aynı 118 pencere):** birleşik @1.0s 0.503 → 0.456. Gerçek JAAD dizileri 0.568 → 0.486, sentetik diziler 0.315 → 0.366.
- **Duyarlılık (model genişliği):** Aynı veri ve ayarla 128 / 192 / 256 gizli nöronlu üç ağ eğitildi. Testte @1.0s 0.456 / 0.447 / 0.457 verdiler. Doğrulama ölçütündeki farkları %1,2'nin altındaydı. Bu yüzden testte biraz iyi çıkan 192'yi seçmedik, önceden belirlenmiş 128 nöronlu modeli koruduk. Kazancın ağ genişliğine duyarlı olmaması, sonucun şans eseri olmadığını destekler.

Sınırlamalar, açıkça:

- **Sentetik dizilerde Kalman daha iyidir** (C7x @1.0s: 0.377'ye karşı 0.304). Sentetik düzenlileştirme bu kaybı küçülttü ama kapatmadı. Kök ağı gerçek yaya yürüyüşüne uyarlanmıştır; sentetik dizilerin pürüzsüz yörüngesinde küçük bir fazla-düzeltme kalır.
- **Kök ağı yalnız 20 Hz geçmişle çalışır** (`PozOngorucu._kok_ag_uygun`), çünkü 20 FPS pencereleriyle eğitildi. Canlı hat (`src/canli.py`) kamera hızından ve seyrek tespitten bağımsız olarak her yayanın geçmişini zaman damgasıyla 20 Hz'e yeniden örnekler (`takipci.gecmis_yeniden_toplu`); bu yüzden kök ağı hem değerlendirme hattında hem canlı demoda devrededir.
- JAAD gerçek etiketleri dedektör çıktısı olan sözde etiketlerdir (aşağıdaki ölçüm notlarına bakın).

### Dürüst metrik paketi (taban yöntemler, %95 güven aralığı, rejim kırılımı)

`src/metrik_paketi.py`, `degerlendir.py` ile aynı 118 pencerede altı yöntemi yan yana ölçer ve yaya izi bazlı küme bootstrap (B = 2.000) ile %95 güven aralığı verir. Aynı yayanın örtüşen pencereleri bağımsız sayılmaz. Tam tablolar: [docs/METRIK_PAKETI.md](docs/METRIK_PAKETI.md). Aşağıdaki değerler T3-GEM-O1 C7x (16-bit) ile ölçülmüştür.

| Yöntem | N-MPJPE @ 0.5s | N-MPJPE @ 1.0s | N-MPJPE @ 2.0s |
|---|---:|---:|---:|
| Son kare tutma | 0.799 [0.623, 0.998] | 1.579 [1.208, 1.978] | 3.271 [2.519, 4.000] |
| Sabit hız (CV) | 0.322 [0.286, 0.363] | 0.564 [0.441, 0.688] | 1.374 [0.972, 1.831] |
| Sabit ivme (CA) | 0.628 [0.508, 0.745] | 1.674 [1.257, 2.072] | 5.566 [4.157, 6.900] |
| Singer Kalman | 0.300 [0.267, 0.335] | 0.523 [0.408, 0.636] | 1.319 [0.936, 1.743] |
| Yalnız DCT-MLP | 0.789 [0.609, 0.997] | 1.589 [1.215, 1.993] | 3.294 [2.531, 4.032] |
| **AzizVision hibrit (kök öngörü ağı dahil)** | **0.248** [0.214, 0.285] | **0.475** [0.384, 0.571] | **1.257** [0.941, 1.605] |
| Hibrit − Kalman (eşleşmiş fark) | **−0.052** [−0.069, −0.031] | −0.048 [−0.101, +0.015] | −0.062 [−0.232, +0.138] |

Kaynak kırılımı (@1,0 s, hibrit − Kalman): gerçek JAAD dizileri (88 pencere / 24 iz) **−0.089 [−0.139, −0.025], hibrit daha iyi**; sentetik diziler (30 pencere / 6 iz) **+0.074 [+0.008, +0.142], Kalman daha iyi**.

Açıkça söylemek gerekirse:

- **0,5 s ufkunda** hibrit, Kalman'dan istatistiksel olarak anlamlı biçimde iyidir (fark aralığı 0'ı içermez).
- **1,0 s'de (birincil metrik)** hibrit ortalamada 0,048 öndedir, ancak birleşik sette güven aralığı 0'ı içerir; yani **birleşik sette ayırt edilemez**. Nedeni iki kaynağın ters yönde çekmesidir: **gerçek videoda hibrit anlamlı biçimde iyidir, sentetik dizilerde Kalman anlamlı biçimde iyidir.** Kök öngörü ağından önce gerçek videoda hibrit ile Kalman arasında fark yok denecek kadar azdı (0.59187'ye karşı 0.59740); gerçek videodaki yeni kazanç kök ağından gelir.
- 2,0 s ufkunda hibrit ortalamada öndedir ama fark ayırt edilemez.
- Rejim kırılımında hibrit, 0,5 s'de yürüyen yayalarda anlamlı biçimde iyidir (89 pencere / 24 iz: −0.058 [−0.076, −0.032]). Dönen yayalarda Kalman ortalamada öndedir. Duran, dönen, kalkan ve durma rejimleri 5'ten az yaya izi içerir; bu satırlar eğilim gösterir, kanıt sayılmaz.
- **Duran ve durmaya geçen yayalarda en iyi yöntem hâlâ "son kare tutma"dır.** Hareket modelleri duran yayaya küçük bir hız yükler. Hareket durumuna göre model seçmek (ör. hız eşiğiyle son kareye geçiş) olası bir iyileştirmedir.
- 1,0 s'de C7x 16-bit hibrit (0.475), FP32 CPU hibritten (0.456) biraz geridedir; bu fark DCT-MLP'nin nicemlemesinden gelir.
- TTC F1 = 0,923 yalnız 5 sentetik dizide ölçülür; bir **sağlık kontrolüdür** (uyarı motorunun uçtan uca çalıştığını gösterir), gerçek dünyadaki uyarı başarımının kanıtı değildir.

Yeniden üretmek için (kartta, root): `source /opt/t3-edgeai-env; python3 takimlar/azizvision/src/metrik_paketi.py --test-seti takimlar/azizvision/test-seti --model-dir takimlar/azizvision/model --cikti takimlar/azizvision/docs/METRIK_PAKETI`

### Ölçüm notları ve sınırlamalar

- **Metrik gerekçesi:** Proje bir yayanın geleceğini öngörür; bu yüzden ana metrik, gövde boyuna göre normalize edilmiş ortalama eklem hatasıdır (`N-MPJPE@1.0s`). Normalizasyon, kameraya yakın ve uzak yayaları aynı ölçekte karşılaştırır. 1,0 s, kentsel hızda bir aracın fren kararı için anlamlı bir uyarı süresidir. 0,5 s ve 2,0 s ufukları ayrıca raporlanır.
- **`fps` ve gecikme alanları** `degerlendir.sh` içinde yalnızca öngörü aşamasını (`PozOngorucu.ongor`) ölçer. Üç modelin seri toplamı yukarıdaki model bazlı tablodaki toplam satırıdır; canlı demodaki uçtan uca kamera hattının hızı "Canlı hat" bölümündedir.
- **Değerlendirme girdisi:** `degerlendir.sh` eklem konumlarını test setinin etiketlerinden okur; YOLOX dedektörleri yalnızca canlı demoda (`src/canli.py`) çalışır. Sentetik dizilerde doğruluk algılama hatasını içermez. JAAD dizilerinin etiketleri ise YOLOX-Pose çıktısıdır; yani dedektörün titreşimini ve eklem kaçırmalarını taşır.
- **Test seti:** Sentetik kısım (`training/sentetik_test_seti_uret.py`, 5 dizi, 30 pencere) TTC/araç senaryolarını, gerçek JAAD kısmı (24 dizi, 88 pencere) gerçek yürüyüş ve dedektör gürültüsünü ölçer. Birleşik `N-MPJPE@1.0s` gerçek diziler eklendiği için önceki yalnız-sentetik sürümle (0.33588) doğrudan karşılaştırılamaz; karşılaştırma için kaynak bazlı satırlara bakın.
- **Gerçek etiketlerin niteliği:** JAAD dizilerindeki eklemler insan eliyle değil, yüksek çözünürlüklü kırpılmış kutularda `YOLOX-s-pose` ile çıkarılmış sözde etiketlerdir. Bu nedenle ölçülen hata, "dedektörün göreceği iskeletin geleceğini" tahmin etme hatasıdır; bu da sahadaki kullanım biçimiyle örtüşür.
- **Ego hareket:** JAAD kamerası araç içindedir. Test dizileri ego aracın durduğu anlardan seçilmiştir; hareketli-kamera pencereleri (JAAD test bölümünün çoğu) yalnız eğitim ve ayrı raporda kullanılır.
- **Stres testi:** `src/stres_testi.py`, üç modeli (YOLOX-Pose + YOLOX-Nano + öngörü) art arda 2.000 kare çalıştırır. Uçtan uca gecikme (ort/p50/p95/p99/en kötü), ilk ve son 200 karenin karşılaştırması (ısıl kısma), SoC sıcaklık seyri ve bellek (RSS) değişimi raporlanır.
- **Ablasyonda 1,0 s ufku:** Yürüyüş döngüsü yaklaşık 1,0–1,1 s sürdüğü için "son pozu sabit tut" taban modeli tam 1,0 s'de bacakları yine benzer fazda yakalar. Bu nedenle "Yalnız Singer Kalman" satırı 1,0 s'de hibrite yakın ya da ondan iyi çıkabilir; hibritin üstünlüğü 0,5 s ufkunda ve döngüden sapan hareketlerde (durma, dönme) belirgindir.

## Demo videosu

T3-GEM-O1 kartında kesintisiz canlı demo: https://www.youtube.com/watch?v=0pkAhQg5eX0

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde mimari tasarım incelemesi, veri ön işleme betikleri, PyTorch/ONNX eğitim hattı, birim testleri ve dokümantasyon taslakları için Devin (Cognition AI) kodlama asistanı; kart üzerindeki kurulum, model/TIDL artefakt entegrasyonu, hata ayıklama, kök öngörü ağı, canlı hattın hız optimizasyonu, canlı yüz/plaka gizleme ve ölçümler için Claude Code (Anthropic) kullanılmıştır. Kök öngörü ağı aşamasında JAAD poz dosyalarının toplanması, pencere üretimi ve ek ablasyon deneyleri için Google Antigravity (Gemini) de kullanılmıştır; iki aracın ürettiği aday modeller aynı doğrulama ölçütüyle karşılaştırılmıştır. Tüm kodlar ve deney sonuçları ekip tarafından denetlenmektedir.

## Takım ve lisans

- **Takım:** AzizVision (5 üye; yazılım, veri bilimi, yapay zekâ, makine öğrenimi, web ve siber güvenlik)
- **Takım Kaptanı:** `zynordev`
- **Üyeler ve uzmanlık alanları** (şartname md. 8 gereği ad soyad yerine GitHub kullanıcı adları):

  | GitHub kullanıcı adı | Alan | Projedeki görev |
  |---|---|---|
  | [`zynordev`](https://github.com/zynordev) (kaptan) | Yazılım, web sitesi | Yazılım mimarisi, T3-GEM-O1 üzerinde uçtan uca entegrasyon, canlı web paneli |
  | [`furselsim-boop`](https://github.com/furselsim-boop) | Veri bilimi, yapay zekâ | Veri setlerinin hazırlanması ve analizi, modellerin eğitimi ve değerlendirilmesi |
  | [`I-Like-Neural-Nets`](https://github.com/I-Like-Neural-Nets) | Makine öğrenimi, veri bilimi | Hareket öngörü modelinin eğitimi, ölçüm metrikleri ve karşılaştırmalı (ablasyon) deneyler |
  | [`roomsolo`](https://github.com/roomsolo) | Web sitesi | Proje web sitesinin tasarımı ve geliştirilmesi |
  | [`ktarxhun`](https://github.com/ktarxhun) | Siber güvenlik | Sistem güvenliği ve veri gizliliği: çevrimdışı çalışma, canlı yüz ve plaka gizleme |

- **Danışman:** Takım başvuru formunda beyan edilecektir
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** CMU MoCap (`una-dinosauria/cmu-mocap`, akademik/açık kullanım), JAAD (`ykotseruba/JAAD`; anotasyonlar MIT, video klipleri CC BY 4.0 — Rasouli, Kotseruba, Tsotsos, "Are They Going to Cross?", ICCVW 2017; videolardan yalnızca sayısal eklem koordinatları türetilmiş, görüntü depoya konmamıştır), TI Edge AI Model Zoo / YOLOX-Lite (Apache-2.0), PyTorch (BSD-3-Clause), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime (MIT).
