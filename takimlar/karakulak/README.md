<p align="center">
  <img src="docs/karakulak_logo.svg" alt="Karakulak Takım Logosu" width="220" />
</p>

# NOCTIS-O1: T3 Gemstone O1 için Çift-C7x Düşük Işık Nesne Tespiti

**Takım Adı:** `karakulak`  
**Hedef Platform:** T3 Gemstone O1 (`TI AM67A / J722S` — Çift `C7x DSP + MMA`, `4 TOPS INT8`)

> **Öne Çıkanlar (Doğrulanmış Gerçek Donanım Özeti):**
> - **Gerçek T3 Gemstone O1 Şampiyonu — En Yüksek `mAP@0.5` (`v14s640`, `YOLOv8s@640`, saf `ReLU`):** **`0.7496 mAP@0.5`**, `0.5134 mAP@0.5:0.95`, `32.18 FPS` Dual-C7x (`1.74×` hızlanma vs `18.44 FPS` tek çekirdek; `54.21 ms` ort. / `62.25 ms` p95) | **`165/165` C7x düğümü (`0` CPU fallback)**, TIDL başlık **`0x20250429`**.
> - **Yeni En İyi Karanlık, Hassasiyet & Hız Lideri (`v15s640_acc9`, `o1-08`, `15k COCO-dark + 5.3k ExDark` + 3-lü Soup, TIDL `acc=9` + `calib=50`):** **`0.8836` Dark (`luma<0.08`, `n=71`, `+9.92 pp`)**, **`0.5358 mAP@0.5:0.95` (`+2.24 pp`)**, **`P=0.7781 / R=0.8182`**, **`32.81 FPS` Dual-C7x** (`1.76×` hızlanma vs `18.65 FPS` tek çekirdek; `53.62 ms` ort. / `60.26 ms` p95), `0.7433 mAP@0.5` | **`165/165` C7x (`0` sızıntı `24/24`)**, **`phone2_input.mp4` (`668` kare) `38.39 FPS` Dual-C7x**.
> - **Karanlık Alt Küme (`v14m`, `YOLOv8m@512`):** `0.7249 mAP@0.5`, `Dark (luma<0.08) = 0.8739 mAP@0.5`, `22.92 FPS` Dual-C7x | **`211/211` C7x düğümü**, TIDL başlık **`0x20250429`**.
> - **Repo İçi `v2` Temel Teslim Paketi (TIDL INT8 Emülasyon):** Core 0 (`121/121` düğüm) + Core 1 (`212/212` düğüm), `0.6872 mAP@0.5` (`test-seti/` 200/200).
> - **İsteğe bağlı canlı iyileştirme:** `src/live_demo.py` içinde V15 `ISP+EMA` (`--isp-nv`) ve `SimpleIoUTracker` (`--stabilize`) bulunur. Core 0 parlaklık kapısı eski v2 mimarisine aittir.
> - **Hız ölçümü ayrımı:** Resmî `degerlendir.sh` tek çekirdek çalışır (`~18.65 FPS`, `53.62 ms` ort. / `60.26 ms` p95 gecikme); **`32.81 FPS` (`1.76×`)** ve video **`38.39 FPS`** değerleri iki C7x çekirdeğinde paralel çalışan `src/dual_c7x_parallel.py` ölçümüdür.

NOCTIS-O1, tamamen çevrimdışı çalışan, 12 sınıflı (`ExDark`) karanlık ortam nesne tespit sistemidir. Varsayılan V15 akışında öğrenilmiş Retinex modeli kapalıdır. Dedektörün TIDL alt grafiği hızlandırıcıda, görüntü hazırlama, DFL + Sigmoid çözümü ve NMS ARM A53 üzerinde çalışır. Canlı arayüzde isteğe bağlı V15 ISP ve IoU takibi kullanılabilir. Eski v2 paketindeki Retinex mimarisi aşağıda ayrıca belgelenmiştir.

---

## Problem ve kullanım senaryosu

> **Tek cümle özet:** Gece güvenlik ve otonom sistemler için, ışıksız ortamda 12 sınıf nesneyi harici bilgisayar/bulut olmadan doğrudan **T3 Gemstone O1 (`TI AM67A` Dual-C7x NPU)** üzerinde gerçek zamanlı tespit eden uç yapay zekâ çözümü.

Standart gömülü nesne tespit modelleri alacakaranlık veya sokak lambalı gece sahnelerinde çalışabilse de zifiri karanlık ortamlarda (`luma < 0.08`) kontrast ve kenar bilgisinin çökmesi nedeniyle tespit kaybı yaşar. Öte yandan tam çözünürlüklü bir düşük ışık iyileştirme ağını her kareye koşulsuz uygulamak gereksiz hesaplama ve DDR bellek trafiği oluşturur.

NOCTIS-O1, V15 dedektörünü ve **çift-C7x paralel yürütme** seçeneğini kullanır:
- **Kullanım senaryosu:** Gece şehir/yol güvenliği, otonom devriye, düşük aydınlatmalı endüstriyel/depo izleme ve arama-kurtarma (12 ExDark sınıfı: `Bicycle`, `Boat`, `Bottle`, `Bus`, `Car`, `Cat`, `Chair`, `Cup`, `Dog`, `Motorbike`, `People`, `Table`).
- **V15 çalışma biçimi:** Varsayılan `degerlendir.sh` tek dedektör oturumuyla sıralı çalışır. `32.81 FPS`, `src/dual_c7x_parallel.py` ile ölçülen paralel toplam işleme hızıdır. Tek çekirdek karşılaştırması `18.65 FPS` değerindedir. `53.62 ms` ortalama gecikme kare başına ölçümdür. V15'te eski Retinex yönlendirmesi kapalıdır.
- **Eski v2 akışı:** `BT.601 luma < 0.08` kapısı, Retinex iyileştiricisini gerektiğinde çalıştırır. Bu akışa ait Core 0 sonuçları V15 dedektör ölçümlerinden ayrıdır.

![NOCTIS-O1 v15s640_acc9 Çift-C7x Mimari Akışı](docs/architecture_v15.png)

---

## Donanım düzeneği

- **Hedef Kart ve Referans Ortam:** T3 Gemstone O1 (`TI AM67A / J722S`, T3 Gemstone OS Minimal v2026.1, Ubuntu 22.04, `t3-gem-o1-edgeai 11.0`, `TIDL SDK 11_00_00 / edgeai-tidl-tools 11_00_06_00`).
- **Gerçek O1 Doğrulama Kartları:** Fiziksel/uzaktan T3 Gemstone O1 kartları üzerinde (`o1-01`, `o1-02`, `o1-08`, `o1-10`) gerçek `TIDLExecutionProvider` çıkarımıyla `v8 → v10 → v12 → v13m → v14m → v14s640` serisi ölçülmüştür.
- **Kamera / Girdi Arayüzü:** Canlı demo betiği (`src/live_demo.py`) USB/UVC (`--source 0`), video dosyası ve kart üzerindeki MIPI CSI / V4L2 akışları için `--gst "<pipeline>"` GStreamer desteğine sahiptir.
- **Resmi Değerlendirme Verisi:** `test-seti/` (200 görsel, `train`/`val` ile sıfır kesişim; PII güvenliği nedeniyle `People` etiketi içermediğinden **11 etiketli sınıf** üzerinden değerlendirilir, `People` tahminleri ayrıca sayılır).

![Core 0 LOL-v2-Real Düşük Işık İyileştirme Önizlemesi](docs/core0_preview.png)

![Zifiri Karanlık Karşılaştırma Galerisi (v15s640 + V15-Bright)](docs/pitch_black_v15_compare.png)

---

## Kurulum ve çalıştırma

Referans ortam: **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai 11.0`** (`apt.txt`: `python3-pil`). Ek `pip` bağımlılığı gerekmez; kurulum tamamlandıktan sonra uygulama **internet bağlantısı olmadan** çalışır.

```bash
# 1. Şablon kontrolü (repo kök dizininden)
python3 olcum/kontrol.py --takim karakulak

# 2. Resmî internetsiz değerlendirme (olcum/calistir.py /opt/t3-edgeai-env ortamını kendisi yükler)
sudo python3 olcum/calistir.py --takim karakulak

# 3. Takım klasörü içinden doğrudan çalıştırma (önce root + Edge AI ortamı yükleyin)
sudo su
source /opt/t3-edgeai-env
cd takimlar/karakulak
chmod +x degerlendir.sh
./degerlendir.sh
```

Özel Dual-C7x paralel benchmark (`src/dual_c7x_parallel.py`, `sudo su && source /opt/t3-edgeai-env` sonrası):

```bash
python3 src/dual_c7x_parallel.py \
  --onnx model/v15s640_core1_o1_u8_relu.onnx \
  --artifacts model/tidl_v15s640 \
  --imgsz 640 \
  --conf 0.001 \
  --eval-conf 0.25 \
  --tag v15s640_acc9
```

Canlı kamera / video yan yana demo (`src/live_demo.py` — V15 ISP ve IoU takipçi bayrakları varsayılan olarak kapalıdır, `degerlendir.sh` davranışını etkilemez):

```bash
python3 src/live_demo.py \
  --source video.mp4 \
  --conf 0.30 \
  --adaptive \
  --async-dual \
  --isp-nv \
  --stabilize
```

- `--isp-nv`: En-boy oranını koruyan sıfır bağımlılıklı (`NumPy/OpenCV`) V15 gece görüş ISP'si (`clean_night_vision_isp`: hareket kapılı zamansal EMA, siyah tabanı çapalı `Y` eğrisi, yumuşak `CLAHE` + kenar maskeli keskinleştirme, gölge kroma bastırma).
- `--stabilize`: Tek karelik hayalet tespitleri bastırmak ve kutu titremesini azaltmak için `SimpleIoUTracker` (`min_hits=2`, `max_age=2`, `EMA alpha=0.55`).
- `--adaptive`: `LumaHysteresisGate` (`luma_on=0.08`, `luma_off=0.10`, `ema_alpha=0.30`).

Canlı Web Arayüzü (`src/web_ui.py` — görsel, video ve canlı kamera testi; varsayılan `127.0.0.1:8080`, `SSH -L 8080:127.0.0.1:8080` ile uzaktan erişilebilir):

```bash
sudo python3 src/web_ui.py \
  --onnx model/v15s640_core1_o1_u8_relu.onnx \
  --art model/tidl_v15s640 \
  --core 2 \
  --host 127.0.0.1 \
  --port 8080
```

*(Opsiyonel yerel `--pt` desteği ve `--core 1|2` seçimi mevcuttur; `calistir.py` `C7x-1` kullanırken web arayüzü `--core 2` ile `C7x-2` üzerinde eşzamanlı çalışabilir.)*

---

## Model

- **Ana Teslim Modeli — `v15s640_acc9` (`model/v15s640_core1_o1_u8_relu.onnx` + `model/tidl_v15s640/`):**
  - **Mimari & Biçim:** `YOLOv8s@640` (saf `nn.ReLU` aktivasyonları, statik slice `C2f`, `SPPF 2×(3×3)`, 6 saf `Conv` çıkış başlığı), statik `UINT8` giriş `images_u8 [1,3,640,640]` (`42.51 MiB`, `231` ONNX düğümü, `0` yasak operatör).
  - **Görev Türü:** 12 sınıflı karanlık ortam nesne tespiti (`ExDark`: `Bicycle, Boat, Bottle, Bus, Car, Cat, Chair, Cup, Dog, Motorbike, People, Table`).
  - **Başarım Metriği ve Gerekçesi:** Ana metrik **`mAP@0.5`** (şartname md. 5); yanında sıkı yerelleştirme için **`mAP@0.5:0.95`**, **`Precision/Recall`** ve düşük ışık alt kümesi **`Dark (luma<0.08)`** / **`VDark (luma<0.04)`** / **`Pitch (luma<0.02)`** raporlanmıştır. Hız (`FPS`, ort./p95 gecikme) ikincil referanstır.
  - **Eğitim Verisi:** `15,000` sentetik karartılmış **`COCO2017-dark`** + **`5,362 ExDark`** eğitim görseli (`20,362` toplam; YOLO etiket formatı; `ExDark val` `1,799` görsel).
  - **Test Verisi:** `test-seti/` — `200` görsel (`goruntuler/`, `etiketler/`, `siniflar.txt`, `11` etiketli sınıf; eğitim ve kalibrasyon kümelerinden **%0 sızıntı** garantisiyle `test_stems.txt` üzerinden ayrılmıştır).
  - **Eğitim Süreci:** `v14s640_best.pt` üzerinden 2 aşamalı eğitim (Stage 1 karışık `COCO-dark + ExDark`, Stage 2 `2×15` epoch temiz `ExDark` ince ayar) + 3-lü **Model Soup** (`soup_3way_v14s640_s1_s2`, `ExDark val mAP@0.5 = 0.7618`, `+4.07 pp` vs `v14s640`).
  - **Hızlandırıcıya Derleme (`TIDL 11_00_06_00`):** `accuracy_level=9`, `activation_clipping=1`, `weight_clipping=1`, `bias_calibration=1`, `quantization_scale_type=4`, `add_data_convert_ops=3`, `output_feature_16bit_names_list="head_0..head_5"`, **`calib=50`** gerçek `ExDark val` karesi (`0` test sızıntısı). `subgraph_0_tidl_net.bin` = `13,046,680 B` (`12.44 MB`), başlık **`0x20250429`**.
  - **Hızlandırıcıda / CPU'da Çalışan Kısım:** **`165/165` (`%100`) C7x/MMA hızlandırıcısında (`1` alt grafik, `0` CPU fallback)**; yalnızca hafif letterbox/NMS son işleme ve opsiyonel `V15-Bright` / `ByteTrack` arayüz katmanı ARM CPU'dadır.
- **Önceki Referans Paketler (`model/` & `v14`):**
  - **Core 0 (`karakulak_retinex.onnx`, `C7x-1`):** `KarakulakRetinexNet`, `62,485` param, `121/121` C7x düğümü, `1×3×384×512` (`0.27 MiB`).
  - **Core 1 (`karakulak_detector.onnx`, `C7x-2`):** `YOLOv8s@512` + `SPPF 2×(3×3)` + 6 saf `Conv` çıkışı, `11,130,228` param, `212/212` C7x düğümü, `1×3×512×512` (`42.51 MiB`).
- **Gerçek O1 Şampiyon Ailesi (`v14s640` / `v14m`, TIDL `11_00_06_00`, `0x20250429`):**
  - **`v14s640` (`YOLOv8s@640`, saf `nn.ReLU`):** `165/165` C7x düğümü (`1` subgraph, `0` CPU fallback), `13,046,680 B` (`12.44 MB`) `subgraph_0_tidl_net.bin`, statik `images_u8 [1,3,640,640]`, `12` sınıf (`ExDark val` `0.7211 mAP@0.5`).
  - **`v14m` (`YOLOv8m@512`, saf `nn.ReLU`):** `211/211` C7x düğümü (`1` subgraph, `0` CPU fallback), `27,992,480 B` (`26.69 MB`) `subgraph_0_tidl_net.bin`, statik `images_u8 [1,3,512,512]`, `12` sınıf (`ExDark val` `0.7652 mAP@0.5`).
  - **Sızıntısızlık:** `test-seti/` içindeki 200 görsel (`test_stems.txt`) eğitim ve kalibrasyon kümelerinden tamamen hariç tutulmuştur (`0%` sızıntı).
- **Hazırlanan `v8` Aday Paketi (`model/v8_candidate/`):** `karakulak_v8_core0_td_c7x.onnx` (`38` düğüm, `6,966` param) ve `karakulak_v8_detector_212.onnx` (`212` düğüm); `compile_v8_tidl_o1.py` ile `INT16` Core-0 + `INT8` Core-1 derlemeye hazırdır.

---

## Sonuçlar

### 1. Gerçek T3 Gemstone O1 Donanım Skor Tablosu (`v8 → v10 → v12 → v13m → v14m → v14s640`)

*(Tüm ölçümler gerçek T3 Gemstone O1 `AM67A / J722S` donanımı üzerinde `test-seti/` `200` görsel, `11` etiketli sınıf / `12` toplam sınıf ile alınmıştır.)*

| Sürüm | Mod / Yapılandırma | mAP@0.5 | mAP@0.5:0.95 | P / R (`eval=0.25`) | Dark (`n=71`) | VDark (`n=16`) | Pitch (`n=5`) | FPS (Dual / Tek) | Hızlanma | C7x Offload |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v8` (Raw)** | `o1-10`, tek çekirdek | `0.6156` | `0.4377` | `0.9080 / 0.2394` | `0.6048` | `0.3791` | `0.1553` | `17.62` (tek) | `1.00×` | `328/328` |
| **`v8` (Dual)** | `o1-10`, Dual INT8 | `0.5898` | `0.4257` | `0.9028 / 0.1970` | `0.4138` | `0.3170` | `0.0934` | `12.10` (sıralı) | `1.00×` | `29/29 + 328/328` |
| **`v10` (Dual)** | `o1-01`, Dual INT8 | `0.6733` | `0.4859` | `0.7855 / 0.6879` | `0.7692` | `0.4784` | `0.4950` | `12.93` (sıralı) | `1.00×` | `27/27 + 328/328` |
| **`v10` (Par)** | `mp16`, Dual-C7x paralel | `0.6633` | `0.4606` | `0.8320 / 0.6455` | `0.7846` | `0.8237` | `0.7426` | **`29.45`** / `16.44` | `1.79×` | `%100 C7x` |
| **`v12` (Dual)** | `o1-02`, Dual INT8 | `0.6509` | `0.4911` | `0.8929 / 0.5303` | `0.7318` | `0.4655` | `0.4950` | `13.08` (sıralı) | `1.00×` | `27/27 + 328/328` |
| **`v12` (Par)** | `mp16`, Dual-C7x paralel | `0.6634` | `0.4711` | `0.9192 / 0.5515` | `0.7881` | `0.8319` | `0.7426` | **`29.99`** / `16.68` | `1.80×` | `%100 C7x` |
| **`v13m` (Par)** | `mp16`, Dual-C7x paralel | `0.7005` | `0.4794` | `0.7326 / 0.7636` | `0.7984` | `0.7715` | `0.6188` | `22.72` / `13.22` | `1.72×` | `%100 C7x` |
| **`v14m` (Par)** | `YOLOv8m@512`, Dual-C7x | `0.7249` | `0.5111` | `0.7348 / 0.8061` | `0.8739` | `0.7803` | `0.6188` | `22.92` / `13.34` | `1.72×` | **`211/211`** (`0x20250429`) |
| **`v14s640` (Par)** | **`YOLOv8s@640`, Dual-C7x** | **`0.7496`** | `0.5134` | `0.7301 / 0.7788` | `0.7844` | **`0.8080`** | **`0.7426`** | `32.18` / `18.44` | `1.74×` | **`165/165`** (`0x20250429`) |
| **`v15s640_acc9` (Par)** | **`YOLOv8s@640`, `acc=9` + `calib=50`** | `0.7433` | **`0.5358`** | **`0.7781 / 0.8182`** | **`0.8836`** | `0.7904` | **`0.7426`** | **`32.81`** / **`18.65`** | **`1.76×`** | **`165/165`** (`0x20250429`) |

- **Resmî `sudo python3 olcum/calistir.py --takim karakulak` Doğrulaması (`internetsiz: true`, `200/200` `test-seti/`):**
  - **`o1-02` (`t3-gem-o1-edgeai 11.0-3`):** `durum: basarili` · **`mAP@0.5 = 0.7433`** · `mAP@0.5:0.95 = 0.5358` · `P=0.7781 / R=0.8182` · **`17.53 FPS`** (`57.04 ms` ort. / `66.97 ms` p95, C7x: `36.23 ms`) · `0` DDR sızıntısı (`12/12`).
  - **`o1-14` (`T3 Gemstone O1 Obsidian`, `11.0-3`):** `durum: basarili` · **`mAP@0.5 = 0.7433`** · `mAP@0.5:0.95 = 0.5358` · `P=0.7781 / R=0.8182` · **`17.56 FPS`** (`56.94 ms` ort. / `66.20 ms` p95, C7x: `36.10 ms`) · `core1_tidl_aktif=1`, `core1_cekirdek_sabit=1` · **3 farklı kartta (`o1-08`, `o1-02`, `o1-14`) birebir tekrarlanabilir!**
- **`v15s640_acc9` Ek Doğrulama Özeti (`sonuc_par_v15s640_acc9.json`, `o1-08`):** `gecikme_ort_ms = 53.62 ms`, `gecikme_p95_ms = 60.26 ms`, `par_total_sn = 6.10 s` (`seq_total_sn = 10.73 s`), `eval=0.15` → `P=0.7311, R=0.8485`, `Dark mAP@0.5:0.95 = 0.5787`, `0` DDR sızıntısı (`24/24`). Ayrıca `phone2_input.mp4` (`668` kare) üzerinde **`17.40 s` / `38.39 FPS` Dual-C7x** (`Chair:26, Bottle:26, Cup:20, Car:19, Boat:6, People:2 @0.45`).
- **`v14s640` Ek Doğrulama Özeti (`sonuc_par_v14s640.json`):** `gecikme_ort_ms = 54.21 ms`, `gecikme_p95_ms = 62.25 ms`, `par_total_sn = 6.22 s` (`seq_total_sn = 10.84 s`), `eval=0.15` → `P=0.6726, R=0.7970` (`12` etiketsiz `People` tahmini @ `0.25`, `17` @ `0.15`).
- **`v14m` Ek Doğrulama Özeti (`sonuc_par_v14m.json`):** `gecikme_ort_ms = 74.98 ms`, `gecikme_p95_ms = 82.88 ms`, `par_total_sn = 8.73 s` (`seq_total_sn = 15.00 s`), `eval=0.15` → `P=0.6859, R=0.8273` (`5` etiketsiz `People` tahmini @ `0.25`, `11` @ `0.15`).

![NOCTIS-O1 Gerçek Donanım İlerlemesi (v8 → v15s640_acc9)](docs/scoreboard_v15.png)

### 2. Dürüst `Core-0` Görsel Kusur Analizi ve `V15 ISP+EMA` + `SimpleIoUTracker` İyileştirmesi

Önceki canlı `Core-0` / `Gece Görüş+` önizleme hattının gerçek telefon videosundaki temel kusurları açıkça tespit edilip giderilmiştir:

1. **En-boy oranı bozulması (`2.39×`):** Dikey `464×832` karenin `512×384`'e zorlanıp geri uzatılması (`V15`'te giderildi: `1392×832` üçlü panel, **`%0` esneme**).
2. **H.264 makro blok yükseltmesi:** `8–12s` aralığında (`mean_luma=3.08`, `%98.49–99.97` piksel `<=10`) ölü sıkıştırma bloklarının yükseltilerek kahverengi-gri bloklara dönüşmesi.
3. **Çamurumsu gri siyah tabanı:** Eski hatta `p5` değerinin `0.0–1.9` yerine **`35.4–44.1`**'e fırlaması.
4. **Gölge renk lekesi:** Eski hatta `cb_std` değerinin **`7.1–7.6`**'ya çıkarak yeşil/mor lekeler üretmesi.

**`V15 ISP+EMA` Tüm `668/668` Kare Karşılaştırması (`v15_quality/enhancer/v15_metrics.json`):**

| Metrik | Ham Video (`RAW`) | **`V15 ISP+EMA`** | Değişim |
| :--- | :---: | :---: | :---: |
| **Ortalama Parlaklık (`mean_luma`)** | `15.64` | **`39.04`** | Dengeli kaldırma (yıkama yok) |
| **Kontrast (`std_contrast`)** | `19.04` | **`38.56`** | **`2.03×`** |
| **Siyah Tabanı (`p5`)** | `0.88` | **`2.01`** | Derin siyah korundu *(eski: `35.4–44.1`)* |
| **Parlak Nokta (`p95`)** | `53.73` | **`114.91`** | **`2.14×`** |
| **Keskinlik (`lap_sharpness`)** | `24.20` | **`78.09`** | **`3.23×`** |
| **Karanlık Kırpma (`clip_low_pct`)** | `%66.22` | **`%31.23`** | H.264 ölü blokları temiz koyu kaldı |
| **Kroma Kararlılığı (`cb_std`)** | `1.70` | **`1.79`** | Nötr gölge *(eski: `7.1–7.6`)* |

**Zamansal Tespit Kararlılığı (`SimpleIoUTracker`: `iou=0.35`, `min_hits=2`, `max_age=2`, `EMA alpha=0.55`, `conf=0.45`):**
- **`v14s640`:** `RAW = 172` → `STAB = 205` (`Cup: 63→75, Chair: 54→62, Car: 29→36, Bottle: 8→9, Table: 4→6, Cat: 8→8, Dog: 2→3, People: 4→6`).
- **`v14m`:** `RAW = 287` → `STAB = 352` (`Chair: 176→212, Cup: 40→53, Bottle: 19→27, Cat: 9→12, Table: 10→14, Car: 32→34, Boat: 1→0` — tek karelik **`Boat` hayaleti tamamen elendi**; ardışık karede tetiklenen `Cat` uyarısı dürüstçe raporlanmıştır).

### 3. Repo İçi `v2` Temel Ölçümü ve Elenen Denemeler (`v3–v6`)

- **Tam `200/200` `test-seti/` (`v2`, `conf=0.05, iou=0.45, eval=0.25`):** CPU FP32 `0.6843 mAP@0.5` (`OpenCV`) / `0.6881` (`PIL`) ↔ TI TIDL `AM67A` INT8 Host Emülasyonu **`0.6872 mAP@0.5`** (`-0.0009` nokta fark).
- **`Core 0` (`LOL-v2-Real/Test`, `384×512`):** Ham `9.74 dB / 0.2041 SSIM` → FP32 PyTorch `18.25 dB / 0.8090 SSIM` (`5` görsellik alt kümede TI TIDL INT8: `20.27 dB / 0.8230 SSIM`).
- Elenen ara denemelerin (`v3`, `v4-Fast`, `v4-Rect`, `v5 Pro`, `v6-Core0`) ayrıntılı tabloları [Detaylı Deney Günlüğü (v1–v5)](docs/EXPERIMENTS.md) dosyasında yer almaktadır.

---

- **Web Arayüzü (`src/web_ui.py`):** Sıfır ek bağımlılıklı yerel arayüz; sürükle-bırak **görsel ve video yükleme**, `V15-Bright` anahtarı, güven eşiği kaydırıcısı (varsayılan **`0.35`**) ve ByteTrack çift eşikli takip (`max_age=8`). Çalıştırma:
  ```bash
  python3 src/web_ui.py --onnx model/v15s640_core1_o1_u8_relu.onnx --art model/tidl_v15s640 --port 8080
  ```

## Demo videosu

- **Canlı Uzaktan T3 Gemstone O1 TIDL 11.0 Demo (YouTube Liste Dışı):** https://youtu.be/8YiuB3Ic_9Y
- Çekim akışı ve uzaktan O1 doğrulama komutları için [Teslim ve Demo Rehberi](docs/TESLIM_VE_DEMO_REHBERI.md) ve [O1 Kart Test Rehberi](docs/O1_TEST_REHBERI.md) dosyalarına bakılabilir.

---

## Teslim Kontrol Listesi

- [x] `v15s640_acc9` gerçek `o1-08` donanım sonucu (`0.7433 mAP@0.5`, **`0.5358 mAP@0.5:0.95`**, **`Dark=0.8836`**, **`32.81 FPS`**) işlendi.
- [x] YouTube Liste Dışı demo videosu yüklendi ve eklendi (https://youtu.be/8YiuB3Ic_9Y).
- [x] `olcum/kontrol.py --takim karakulak` WSL/Linux üzerinde **`karakulak: uygun` (0 hata, 0 uyarı)** ile geçti.
- [ ] **UYARI — Veli Onay Formu:** İmzalı Veli Onay Formu **ASLA GitHub'a / PR'a eklenmeyecektir**; yalnızca T3 KYS veya `support@t3gemstone.org` üzerinden iletilmelidir.
- [ ] `git status` kontrol edilerek geçici/büyük/özel dosyaların dışarıda kaldığı doğrulandı ve PR açıldı.

---

## Bu yarışmadaki katkı

- **TI TIDL `11.0` Sıfır-Fallback İki Aşamalı & Dual-C7x Optimizasyonu:** `SPPF 5×5 → 2×3×3`, saf `nn.ReLU` aktivasyon dönüşümü ve `Concat_3` öncesi 6 saf `Conv` kesimi ile `v14s640` (`165/165` C7x, `32.18 FPS`, `0.7496 mAP@0.5`) ve `v14m` (`211/211` C7x, `Dark=0.8739`) modelleri gerçek T3 Gemstone O1 donanımında `0x20250429` başlığıyla doğrulandı.
- **Sıfır Bağımlılıklı V15 Canlı İyileştirme & Takip (`src/live_demo.py`, `src/dual_c7x_parallel.py`):** Hareket kapılı zamansal EMA + siyah tabanı çapalı `Y` eğrisi (`clean_night_vision_isp`), `SimpleIoUTracker` ve yeniden kullanılabilir Dual-C7x paralel benchmark aracı açık kaynak olarak eklendi.
- **Parlaklık Kapılı Çalışma Zamanı:** `BT.601 luma < 0.08` kapısı ve `LumaHysteresisGate` ile aydınlık karelerde gereksiz işlem yükü baypas edilmektedir.

---

## Kullanılan yapay zekâ araçları

Bu projenin mimari araştırması, eğitim/TIDL derleme betikleri, çalışma zamanı pipeline kodu ve dokümantasyonunun hazırlanmasında Google Antigravity yapay zekâ kodlama asistanından yararlanılmıştır. Tüm eğitim, donanım derlemesi ve değerlendirme metrikleri gerçek veri setleri ve gerçek T3 Gemstone O1 kartları üzerinde çalıştırılarak elde edilmiştir.

---

## Takım ve lisans

- **Takım:** `karakulak`
- **Takım Kaptanı:** `avometre` *(bireysel katılım; şartname md. 8 gereği ad soyad yazılmamıştır)*
- **Üyeler:** Yalnızca `avometre` *(bireysel)*
- **Danışman:** Yok *(bireysel katılım)*
- **Özel Kod ve Dokümantasyon Lisansı:** Bu klasörde takım tarafından geliştirilen kaynak kodlar ve dokümantasyon [MIT Lisansı](LICENSE) altında sunulmaktadır.
- **Üçüncü Taraf Bileşenler ve Veri Setleri:**
  - **Model/Çerçeve:** **Ultralytics YOLOv8** (`AGPL-3.0`), **ONNX Runtime** (`MIT`), **TI Edge AI / TIDL 11.0** (`BSD-3-Clause` / TI SDK lisansı), **OpenCV** (`Apache-2.0`), **NumPy** (`BSD-3-Clause`), **Pillow** (`HPND`).
  - **Veri Setleri:** **COCO 2017** (`CC BY 4.0` / Flickr kullanım koşulları), **ExDark** (12 sınıflı karanlık ortam nesne tespiti, akademik araştırma lisansı), **LOL-v2 / LOL-v1 / LSRW / SICE** (düşük ışık iyileştirme, akademik araştırma lisansları) ve `test-seti/` (referans repo **MIT** lisansı; `People` etiketi içermez). Akademik/ticari olmayan veri setleriyle eğitilen ağırlıklar **ticari olmayan** amaçla sunulmaktadır.
