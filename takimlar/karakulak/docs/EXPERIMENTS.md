# NOCTIS-O1 Deney Günlüğü ve Doğrulama Kapıları (v1–v5)

Bu belge, `karakulak` takımının **NOCTIS-O1** projesi kapsamında gerçekleştirdiği tüm mimari, eğitim, kalibrasyon, nicemleme (INT8) ve hızlandırma deneylerini şeffaf biçimde özetler. Yalnızca sıkı doğruluk ve donanım uyumluluk kapılarını geçen **v2** sürümü `model/` altında teslim modeli olarak tutulmuştur.

---

## 1. Sürüm Özeti ve Doğrulama Kapıları (v1–v5)

| Sürüm | Core 0 (İyileştirici) | Core 1 (Dedektör) | ExDark Test (`2563`) | `test-seti/` FP32 | TI TIDL `AM67A` INT8 | Durum |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **v1** | `KarakulakRetinexNet` (`62.5K`, `10.44 GMACs`) | `YOLOv8n@416` (`227/233`, 5 subgraph) | `0.6012` | `0.6436` (`conf=0.25`) | - | v2 ile değiştirildi |
| **v2 (Aktif)** | `KarakulakRetinexNet` (`18.25 dB / 0.8090 SSIM`, `121/121` C7x) | `YOLOv8s@512` (`9.11 GMACs`, `212/212` C7x, `1` subgraph) | `0.6474` | **`0.6843`** (güncel `degerlendir.py`) / **`0.6881`** (`tidl-env` `PIL`) | **`0.6872`** (`200/200`, `conf=0.05, iou=0.45, eval=0.25`) | **Şampiyon / Teslim** |
| **v3** | v2 korundu (`< 18.20 dB`) | `Night-COCO12` + `YOLOv8s@640` (`~1.56×` işlem) | `0.6669` | `0.6576` (`c25`) | `0.4984` (`N=50`, v2: `0.5917`) | Elendi (TIDL INT8 + `test-seti/` düşük) |
| **v4-Fast** | `KarakulakRetinexNetFast` (`43.4K`, `1.77 GMACs`) | - | - | - | - | Elendi (`17.01 dB < 18.0 dB` kapısı) |
| **v4-Rect** | v2 korundu | `YOLOv8s@384×512` (`6.83 GMACs`, `-23%` gecikme) | - | `0.6445` (`c05`) / `0.6460` (`c25`) | - | Elendi (`-0.0398` mAP@0.5 kaybı) |
| **v5 Pro** | `KarakulakUNetRetinex` (`392.2K`, `6.63 GMACs`, ep10 `18.62 dB`, ep20+ AMP `NaN`) | Nadir sınıf dengeli `YOLOv8s@512` (`7498` görsel) | **`0.6851`** | `0.6546` (`c05`) / `0.6505` (`c25`) | `0.6872` (`v2` ile doğrulandı) | Elendi (`test-seti/` + `NaN` kapıları) |
| **v6 Core-0** | `KarakulakUNetRetinex` FP32+EMA (`PRE ep10: 20.94 dB / 0.7808 SSIM`, `FT ep70: 16.94 / 0.7969`) | v2 korundu | - | - | - | Elendi (`SSIM >= 0.82` kapısı + T4 preemption; v2 korundu) |

---

## 2. v2 Tam Bilimsel Denetimi (`200/200` `test-seti/`)

### 2.1 CPU FP32 vs TI TIDL `AM67A` INT8 Karşılaştırması

Tam AP integrasyonu için tüm ana karşılaştırmalar aynı `conf_thresh=0.05`, `NMS IoU=0.45`, `eval_conf=0.25` protokolüyle ve GT etiketi bulunan **11 sınıf** (`People` hariç) üzerinden yapılmıştır; etiketsiz sınıf tahminleri (`etiketsiz_sinif_tahmin_sayisi`, `degerlendir.py` güncel koşumunda `9`) ayrı sayılır. *Metodolojik Not:* `test-seti/` eğitimle sıfır kesişime sahiptir ancak v3–v6 kapılarında incelendiği için seçim sonrası doğrulama kümesi olarak değerlendirilmelidir. Güncel `degerlendir.py` (`OpenCV` resize, `--conf-thresh 0.05 --iou-thresh 0.45 --eval-conf 0.25`) CPU FP32 yeniden üretim sonucu: **`0.6843 mAP@0.5`**, **`0.4682 mAP@0.5:0.95`**, **`P=0.7333`**, **`R=0.7000`** (`ort_luma_ms=0.141`, `ort_letterbox_ms=0.978`, `ort_decode_nms_ms=0.521`, `sonucu_dogrula` uyumlu).

| Koşul (`200/200` görsel, `conf=0.05, iou=0.45, eval=0.25`) | mAP@0.5 (11 etiketli sınıf, %95 GA) | mAP@0.5:0.95 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Güncel `degerlendir.py` CPU FP32 (`OpenCV` resize)** | **0.6843** *(yeniden üretildi)* | **0.4682** | `0.7333` | **0.7000** |
| **Eşleşmiş `tidl-env` CPU FP32 (`PIL` resize)** | **0.6881** `[0.6470, 0.8105]` | **0.4723** | `0.7281` | **0.7061** |
| **Eşleşmiş `tidl-env` TI TIDL `AM67A` INT8 (`PIL` resize)** | **0.6872** `[0.6398, 0.8060]` | **0.4683** | **0.7525** | `0.6818` |

- **Eşleşmiş Nicemleme Farkı (`INT8 - FP32`):** Nokta fark **`-0.0009` mAP@0.5** (`500` örneklemli görsel bootstrap ortalaması `-0.0057`, %95 GA **`[-0.0248, +0.0142]`**; `Motorbike` tek GT içerdiğinden bootstrap örneklerinin `~%37`'sinde sınıf kümesinden düşmektedir, gelecekte katmanlı bootstrap kullanılacaktır).
- **Tekrarlanabilirlik ve Kapsam:** Üç bağımsız `200/200` TIDL `AM67A` emülasyon koşumunda (`736.97 s`, `678.5 s`, `733.6 s`) birebir aynı **`0.6872 mAP@0.5`** ve **`0.4683 mAP@0.5:0.95`** sonucu alınmıştır. Core 0 checkpoint seçimi `LOL-v2-Real` ayrı doğrulama ayrımı içermediğinden `Test` üzerinde yapılmıştır.

### 2.2 INT8 `eval_conf` Güven Eşiği Taraması

| `eval_conf` | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
| :---: | :---: | :---: | :---: | :---: |
| `0.15` | `0.6872` | `0.4683` | `0.7169` | **`0.7061`** |
| `0.20` | `0.6872` | `0.4683` | `0.7329` | `0.6818` |
| `0.25` | `0.6872` | `0.4683` | `0.7525` | `0.6818` |
| `0.30` | `0.6872` | `0.4683` | `0.7621` | `0.6697` |

### 2.3 Sınıf Bazlı Başarım (`200/200` `test-seti/`, `11` sınıf)

| Sınıf (`GT`) | FP32 AP@0.5 | FP32 AP@0.5:0.95 | TIDL INT8 AP@0.5 | TIDL INT8 AP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: |
| `Bicycle (25)` | `0.8766` | `0.6329` | **`0.8872`** | **`0.6429`** |
| `Boat (61)` | `0.6989` | `0.3583` | **`0.7019`** | `0.3534` |
| `Bottle (36)` | `0.7866` | `0.5133` | `0.7681` | `0.4931` |
| `Bus (10)` | `0.9736` | `0.7990` | **`0.9901`** | **`0.8066`** |
| `Car (48)` | `0.8782` | `0.6849` | **`0.8793`** | **`0.6869`** |
| `Cat (43)` | `0.6817` | `0.3837` | `0.6469` | `0.3636` |
| `Chair (33)` | `0.7513` | `0.5704` | **`0.7878`** | **`0.5725`** |
| `Cup (24)` | `0.8613` | `0.6620` | **`0.8811`** | **`0.6836`** |
| `Dog (45)` | `0.6667` | `0.4732` | `0.5976` | `0.4266` |
| `Motorbike (1)` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| `Table (4)` | `0.3947` | `0.1176` | **`0.4188`** | **`0.1225`** |

### 2.4 Core 0 Üçlü Ablasyon, `Gamma + CLAHE` ve `luma` Eşik Taraması (CPU FP32)

| Varyant | Tetiklenen | `test-seti/` (200) mAP@0.5 | Karanlık Alt Küme (`71`) mAP@0.5 | Zifiri Karanlık (`100`) mAP@0.5 / Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Ham Giriş (Core 0 Kapalı)** | `0 / 200` | `0.6856` | `0.8069` | `0.3565 / 0.3317` |
| **Klasik `Gamma (0.45) + CLAHE` (`luma<0.08`)** | `71 / 200` | `0.6506` | `0.7130` | `0.3274 / 0.2426` |
| **Core 0 Kapılı (`luma < 0.05`)** | `31 / 200` | `0.6872` | `0.8080` | - |
| **Core 0 Kapılı (`luma < 0.08`, Varsayılan)** | **`71 / 200`** | **`0.6881`** | **`0.8222`** | - |
| **Core 0 Kapılı (`luma < 0.12`)** | `113 / 200` | `0.6903` | `0.8222` | - |
| **Core 0 Her Zaman Açık** | `200 / 200` | `0.6886` | `0.8222` | **`0.3908 / 0.4406`** |

### 2.5 Kalibrasyon Kümesi Deneyi

Teslim edilen v2 Core 1 INT8 artifaktı yalnızca resmi ExDark `train` ayrımından alınan **6** sızıntısız görsel (`3` ham + `3` Core-0 iyileştirilmiş) ve `2` kalibrasyon iterasyonu (`accuracy_level=1`) ile üretilmiştir. `24` görsel (`12` ham + `12` Core-0) × `3` iterasyonlu bir yeniden kalibrasyon denemesi `N=20` TIDL INT8 doğrulamasında daha düşük çıktığı (`0.4247 < 0.4549`) için reddedilmiştir.

---

## 3. Elenen Geliştirme Denemeleri (v3, v4, v5 Pro)

### 3.1 v3: `Night-COCO12` Ön Eğitimi + `YOLOv8s@640`
- **Kurulum:** `COCO-2017` `train2017`'den türetilen `12000` sentetik gece görseli üzerinde ön eğitim, ardından `7498` görsellik birleşik ExDark setinde 52 epoch ince ayar.
- **Sonuç:** ExDark resmi test (`2563`) `0.6669` (`+0.0195`), ancak yarışma `test-seti/` FP32 `0.6576` (v2 `0.6655`) ve `N=50` TI TIDL INT8 `0.4984` (v2 `0.5917`) düzeyinde kaldı. Çıkış kafalarını 16-bit (`mixed_int16`) yapma denemesi `0.4631` ile INT8'den de düşük çıktı. `~1.56×` daha yüksek işlem maliyetiyle birlikte v2'nin gerisinde kaldığı için elendi.

### 3.2 v4: Hızlandırma Optimizasyonları (`Core 0 Fast` ve `Core 1 384×512`)
- **`KarakulakRetinexNetFast` (`43,370` param, `1.7721 GMACs`):** İşlem yükünü `5.9×` azaltmasına rağmen `LOL-v2-Real/Test` üzerinde `17.0065 dB / 0.7930 SSIM` ile `>= 18.0 dB` kalite kapısını geçemedi.
- **`YOLOv8s@384×512` (`6.8293 GMACs`):** Dikdörtgen sıfır-resize akışı Core 1 FP32 gecikmesini `%23` (`43.27 → 33.33 ms`) ve letterbox süresini `%44` (`2.41 → 1.35 ms`) düşürdü; ancak dikey çözünürlük kaybı nedeniyle `test-seti/` mAP@0.5 `0.6843 → 0.6445` (`c05`) ve `0.6767 → 0.6460` (`c25`) seviyesine gerilediği için elendi.

### 3.3 v5 Pro: `KarakulakUNetRetinex` + Nadir Sınıf Dengeli `YOLOv8s@512`
- **Core 0 (`KarakulakUNetRetinex`, `392,233` param, `6.6317 GMACs`, `1.525 MiB`):** Ön eğitimin 10. epoch'unda `18.6221 dB / 0.8121 SSIM` ile v2'yi (`18.25 dB`, `10.44 GMACs`) hem kalitede hem işlem yükünde geçti; ancak 20. epoch'tan itibaren AMP FP16 altında gradyan taşması (`NaN`) yaşadığı için `>= 19.5 dB` kapısını geçemedi. Mimari kod gelecekte FP32-only ince ayar için `src/karakulak_retinex.py` içinde korunmuştur.
- **Core 1 (`YOLOv8s@512` v5, `7498` nadir sınıf dengeli küme):** ExDark test (`2563`) `0.6851` (`+0.0377`) ve ExDark Extreme (`1203`) `0.6845` (`+0.0139`) ile rekor kırdı; ancak yarışma `test-seti/` FP32 skorunda `0.6546` (`c05`) / `0.6505` (`c25`) ile v2'nin (`0.6881` / `0.6655`) altında kaldığı için otomatik kalite kapısı tarafından elendi ve aktif `v2` modeli korundu.

### 3.4 v6 Core-0: `KarakulakUNetRetinex` FP32-Only + EMA ve ARM A53 CPU Optimizasyonları
- **Core 0 FP32-Only + EMA (`392,233` param, `6.6317 GMACs`):** Saf FP32, `0.1×` artık ağırlık başlatması ve EMA (`0.998`) ile v5'teki `NaN` dağılması giderildi (`2` sonlu-olmayan gradyan adımı güvenle atlandı). `LOL-v2-Real/Test` üzerinde `PRE ep10`'da `20.94 dB / 0.7808 SSIM`, `PRE ep15`'te `20.05 dB / 0.8050 SSIM` ölçüldü; ancak ince ayarda `16.94 dB / 0.7969 SSIM` (`FT ep70`) seviyesine düştü ve Colab T4 High-RAM oturumu preemption nedeniyle sonlanınca (`SSIM >= 0.82` kapısı sağlanamadığı için) mevcut şampiyon v2 Core 0 korundu.
- **ARM A53 CPU Çalışma Zamanı Optimizasyonları (`src/noctis_pipeline.py`):**
  - `compute_bt601_luma` strided alt örneklemesi tam `200/200` `test-seti/` üzerinde **`6.015 ms → 0.091 ms`** (**`66.1×`** hızlanma) sağlarken karanlık tetikleme sayısını birebir **`71 / 200`** olarak korudu.
  - `decode_yolov8_heads` logit eşiği ön-filtresi (`max_logits >= logit_thresh`) reddedilen anchor'larda `exp()` hesabını atlar; önceden ayrılmış sabit NCHW tamponları (`_c0_buf`, `_det_buf`) ise kare başına bellek ayırmayı önler.
