# Bakimli-O1 — Uçta Motor Titreşim ve Rulman Arıza Dedektörü

T3 Gemstone O1 üzerindeki yerleşik 9-eksen IMU (ICM-20948) titreşim verisini 2B STFT spektrograma dönüştürüp 4 TOPS TIDL hızlandırıcısında internetsiz olarak rulman arızalarını sınıflandıran uçtan uca kestirimci bakım çözümü.

## Problem ve kullanım senaryosu

Sanayi tesislerindeki elektrik motorları, pompalar, havalandırma fanları ve kompresörlerin büyük çoğunluğu 15–30 yıllık mevcut makinelerden oluşur. Geleneksel aşırı akım veya termik korumalar ancak makine kilitlendiğinde ya da aşırı ısındığında devreye girer; bu aşamada üretim plansız olarak durmuş ve yüksek onarım maliyeti oluşmuştur.

**Bakimli-O1**, harici bulut aboneliğine veya yüksek maliyetli yabancı donanımlara gerek kalmadan mevcut dönen makinelere sonradan takılabilen (*retrofit*), tamamen internetsiz bir erken uyarı sistemi sunar:

- **Neden uçta (Edge AI)?** Yüksek örnekleme hızlı ham titreşim verisini sürekli buluta aktarmak hem bant genişliği/abonelik maliyeti yaratır hem de fabrika ağının dışa açılması siber güvenlik açısından istenmez. Arıza ve ani darbe durumlarında kararın internet bağlantısı olmadan milisaniyeler içinde doğrudan T3 Gemstone O1 üzerinde verilmesi gerekir.
- **Sınıflandırılan durumlar (4 sınıf):** `normal` (sağlıklı çalışma), `ic_bilezik` (iç bilezik arızası), `dis_bilezik` (dış bilezik arızası) ve `bilya` (bilya arızası).

## Donanım düzeneği

- **Geliştirme kartı:** T3 Gemstone O1 (TI AM67A / J722S, 4 TOPS C7x/MMA AI hızlandırıcı, 4 GB RAM).
- **Sensör:** Kart üstü yerleşik **InvenSense ICM-20948** 9-eksen MEMS IMU (`/dev/spidev0.3` SPI arayüzü, ±8g ivmeölçer modu; harici sensör veya kamera gerektirmez).
- **Yerel bildirim:** Kart üstü kullanıcı LED'leri (`/sys/class/leds/GREEN/brightness` sağlıklı durum, `/sys/class/leds/RED/brightness` arıza uyarısı) ve internetsiz yerel web paneli (`src/canli_panel.py`).
- **Not:** Geliştirme ve test süreçleri organizatörün uzaktan erişim T3 Gemstone O1 kartı üzerinde yürütülmektedir; aşağıdaki görsel endüstriyel muhafaza/montaj konseptini göstermektedir.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. Referans ortamda `numpy` ve `TIDLExecutionProvider` destekli `onnxruntime` hazır geldiği için ek pip veya apt paketi gerekmez (`requirements.txt` ve `apt.txt` boştur).

```bash
# Kurulum (yalnızca repoyu klonlamak yeterlidir; model doğrudan model/ altındadır)
git clone https://github.com/ismailkelemm/challenge-01.git
cd challenge-01

# Canlı uygulamayı kart üstü ICM-20948 IMU ile çalıştırma (root + Edge AI ortamı)
sudo su
source /opt/t3-edgeai-env
cd takimlar/bakimli-o1
python3 src/canli_panel.py --kaynak imu --saglayici tidl --port 8080

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim bakimli-o1
```

## Model

- **Mimari:** `VibraNet2D` — saf NumPy 2B STFT spektrogram ön işlemesi (`2048` örneklik 1B sinyal → `3×64×64` float32 tensör: global ölçekli log-STFT, pencere içi normalize log-STFT, zamansal fark) ardından 5 adet `Conv2d+BN+ReLU` bloğu, `AvgPool2d(4×4)`, `Flatten` ve `Linear(128→4)` (190.548 parametre).
- **Model biçimi:** ONNX (`opset 13`, sabit giriş `[1, 3, 64, 64]`, sabit çıkış `[1, 4]`, ~746 KB) ve TI AM67A TIDL derlenmiş çıktıları (`model/artifacts/`).
- **Model dosyaları:** Doğrudan `model/vibranet2d.onnx`, `model/model_bilgisi.json`, `model/derleme_ozeti.json` ve TI AM67A INT8 derleme çıktıları (`model/artifacts/`) altında barındırılır (toplam ~2.4 MB; harici indirme gerekmez).
- **Görev türü:** 4 sınıflı titreşim / rulman arıza sınıflandırması.
- **Başarım metriği ve gerekçesi:** **Macro-F1**. Endüstriyel arıza tespitinde her arıza sınıfının (iç bilezik, dış bilezik, bilya) ve normal sınıfın eşit önemle doğru yakalanması gerekir; Macro-F1 yanlış alarm (false positive) ve kaçırılan arıza (false negative) dengesini tüm sınıflar üzerinde eşit ağırlıkla ölçer.
- **Eğitim verisi:** Case Western Reserve University (CWRU) Bearing Dataset 12 kHz Drive End ivmeölçer kayıtları (`srigas/CWRU_Bearing_NumPy` temizlenmiş `.npz` dağıtımı; açık akademik veri seti, kişisel veri içermez). Eğitim ve doğrulama için yalnızca **0 HP (1797 RPM)**, **1 HP (1772 RPM)** ve **2 HP (1750 RPM)** motor yüklerindeki 30 kayıt kullanılmıştır (4.632 eğitim, 303 doğrulama penceresi; her kaydın ilk %85'i eğitim, son %15'i örtüşmesiz tamponla doğrulama).
- **Test verisi:** `test-seti/ornekler/<sinif>/` altında, eğitimde **hiç görülmemiş 3 HP (1730 RPM)** motor yüküne ait 10 ayrı kayıttan alınmış örtüşmesiz 400 adet 2048 örneklik ham titreşim penceresi (`.npy`, sınıf başına 100 örnek) ve `test-seti/siniflar.txt` yer alır. Eğitim verisiyle sıfır örtüşme vardır.
- **Eğitim süreci:** `training/egit.py` ile CPU üzerinde 25 epoch (76 sn), `AdamW` (`lr=1.5e-3`, CosineAnnealingLR), sınıf dengeli `CrossEntropyLoss (label_smoothing=0.03)` ve kazanç/faz/gürültü veri artırması kullanılarak sıfırdan eğitilmiştir.
- **Hızlandırıcıya derleme:** `training/tidl_derle.py` ile Linux x86_64 ortamında TI `edgeai-tidl-tools` (`11_00_06_00`, hedef `AM67A / J722S`, `c7x_firmware_version=11_00_00_00`, `tensor_bits=8`, `accuracy_level=1`) kullanılarak yalnızca eğitim setinden seçilen 48 dengeli kalibrasyon örneğiyle 8-bit nicemlenip `model/artifacts/` altına derlenmiştir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafı 13 düğümden (`Conv`, `Relu`, `AveragePool`, `Flatten`, `Gemm`) oluşur. TIDL derleyici çıktısına göre **13/13 düğümün tamamı (1 tek alt-graf, `CPU: 0`)** TI AM67A C7x/MMA 4 TOPS hızlandırıcısında çalışır; 1B→2B STFT spektrogram ön işlemesi ve softmax son işlemesi ARM Cortex-A53 CPU üzerinde yürütülür.
- **Hazır model kullanıldıysa:** Hazır/önceden eğitilmiş model kullanılmamıştır; `VibraNet2D` sıfırdan eğitilmiştir.

## Sonuçlar

Aşağıdaki sonuçlar doğrudan **T3 Gemstone O1** (`o1-02`, `Ubuntu 22.04.5 LTS`, çekirdek `6.12.24-ti`, `t3-gem-o1-edgeai 11.0-3~ubuntu22.04`, `arm-tidl-j722s 11.0.0-2`, `t3-onnxruntime 1.15.0-3`) üzerinde resmî değerlendirme betiği `sudo python3 olcum/calistir.py --takim bakimli-o1` (internetsiz `unshare --net` modunda) ile `test-seti/` (400 adet eğitim dışı 3 HP örnek) üzerinde ölçülmüştür:

| Metrik | O1 · 4 TOPS C7x TIDL (INT8) | O1 · Yalnız ARM CPU (FP32) |
|---|---|---|
| Macro-F1 | **1.0000** | 1.0000 |
| Doğruluk (Accuracy, 400 örnek) | **1.0000 (400/400)** | 1.0000 (400/400) |
| FPS (uçtan uca: STFT + model) | **210.81** | 172.09 |
| Gecikme ortalama / p95 (ms, uçtan uca) | **4.74 / 4.90** | 5.81 / 5.95 |
| Yalnız sinir ağı çıkarım süresi (`model_ort_ms`) | **1.52 ms** | 2.45 ms |
| Saf NumPy 2B STFT ön işleme (`on_isleme_ort_ms`) | 2.78 ms | 2.87 ms |
| C7x Hızlandırıcı / CPU düğüm dağılımı | **13/13 (%100 C7x, 1 alt-graf)** | 0/13 (tamamı CPU) |

**Karşılaştırma ve değerlendirme:**
- `VibraNet2D` modelinin 13 ONNX düğümünün tamamı tek bir alt-graf olarak C7x/MMA hızlandırıcısına aktarılmıştır (`Offloaded Nodes - 13, Total Nodes - 13`, sıfır bellek sızıntısı: `7 alloc / 7 free`).
- 8-bit INT8 nicemleme sonrasında FP32 CPU çalışmasına kıyasla **doğruluk kaybı sıfırdır** (her iki modda 400/400 doğru sınıflandırma, `Macro-F1 = 1.0000`; ek gürültü testinde SNR 10 dB'de `%99.75`, SNR 5 dB'de `%92.75`).
- Model çok hafif (190.548 parametre) olmasına karşın sinir ağı çıkarım katmanı C7x TIDL hızlandırıcısında **2.45 ms → 1.52 ms (~1.61× hızlanma)** kazanımı sağlamış ve ARM Cortex-A53 çekirdeklerini sürekli 1 kHz SPI sensör okuması ile STFT ön işlemesi için serbest bırakmıştır.

## Demo videosu

- **Canlı çalışma videosu (58 sn, kesintisiz ve kurgusuz):** [https://youtu.be/1VHIGazMGWk](https://youtu.be/1VHIGazMGWk)
- Videoda T3 Gemstone O1 (`o1-02`) üzerinde 4 TOPS C7x TIDL hızlandırıcısıyla sırasıyla: (1) kart üstü yerleşik `ICM-20948` (`/dev/spidev0.3`) canlı okuması ve `GREEN` donanım LED durumu, (2) eğitimde hiç görülmemiş 3 HP motor yükündeki 4 rulman arıza sınıfının (`Normal`, `İç Bilezik`, `Dış Bilezik`, `Bilya`) canlı tespiti ve `RED` donanım LED geçişleri, (3) `test-seti/` dışından üretilen rastgele gürültülü (`SNR 8 dB`) ve faz/genlik kaymalı yeni saha sinyallerinde modelin ezber yapmadan gerçek zamanlı çalıştığı gösterilmektedir.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Geliştirme sürecinde kod yazımı, veri/model mimarisi tasarımı ve dokümantasyon için yapay zekâ kodlama asistanı kullanılmıştır.

## Takım ve lisans

- **Takım:** bakimli-o1
- **Takım Kaptanı:** ismailkelemm
- **Üyeler:** ismailkelemm
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Case Western Reserve University (CWRU) Bearing Dataset (`srigas/CWRU_Bearing_NumPy`, açık akademik kullanım).
  - PyTorch (BSD-3-Clause, yalnızca PC eğitiminde), NumPy (BSD-3-Clause), ONNX Runtime / TI Edge AI SDK (MIT / TI lisansı).
