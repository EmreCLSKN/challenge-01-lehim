# Kör Sentetik Kamera Sınaması — Dondurulmuş Deney Planı (`f478663`)

Bu plan, **hiçbir deney çalıştırılmadan önce** hazırlanmış ve dondurulmuştur. Deney sırasında betik, tohumlar, sahne üretimi, eşikler, örnek seçimi veya eleme kuralları değiştirilmeyecektir.

> **Önemli Kapsam Notu:** Bu sınama bir **sentetik A4 kamera zinciri + TI SDK 11.0 AM67A INT16 host emülasyonu** deneyidir; fiziksel kamera veya fiziksel T3 Gemstone O1 kartı testi değildir.

## 1. Sabitlenen Hedef ve İzolasyon
- Hedef depo sürümü: `f478663` (salt okunur; model, karar eşiği `THRESHOLD = 0.20`, `src/core.py` ve `model/artifacts/` değiştirilmeden kullanılır).
- `test-seti/` (288 çift), `Gray3`, `model/prova/`, `training/shapes.py` ve `training/bench.py` kesinlikle kullanılmaz.
- Tüm çalışma ve çıktılar yalnızca `tmp/agy-kor-kamera/` altındadır.

## 2. Özgün Prosedürel Atölye Nesneleri ve Kamera Zinciri
Üretici (`teslim/takimlar/yerli-yerinde/training/kor_kamera_sinama.py`), 8 özgün prosedürel atölye parça ailesi çizer (10 yüksek kontrastlı atölye rengi + alt-varyantlar, yönlü gölge ve 3B gölgelendirme):
1. `kablo_bagi` — Renkli naylon kablo bağı halkası, kilit başı ve dişli kuyruk
2. `conta` — Flanşlı kauçuk/bakır conta ve 2–3 civata kulakçığı
3. `klips` — Yaylı klips gövdesi ve ikiz metal tel kulplar
4. `plaket` — Pahlı baskılı plaket, köşe perçinleri ve çapraz şeritler
5. `pim` — Başlıklı yivli metal pim ve renkli tanımlama halkası
6. `konnektor` — Çok pinli renkli konnektör gövdesi, mandal ve pirinç pin dizisi
7. `sigorta` — Bıçaklı oto sigortası, pencere içi sigorta teli ve çift metal bıçak
8. `klemens` — 2 veya 3 yollu vidalı klemens bloğu ve pirinç vidalar

Kamera zinciri:
- Gerçek `docs/altlik.pdf` (`297×210 mm`) dosyasının `4.0 px/mm` (`1188×840`) rasterı (`altlik_a4_1188x840.png`) üzerine yönlü gölgeli nesne bileşimi.
- Referans ve güncel kare arasında bağımsız 3B perspektif (`pitch/yaw ±9°`, `roll ±4.5°`, kadraj doluluğu `%68–80`), çözünürlük (`1280×720` ve `1920×1080` %50/%50), çalışma masası dokusu, ışık kazancı (`0.84–1.08`), renk sıcaklığı (`±%6`), yönlü ışık rampası (`±%11`), vinyet, küçük parça yer/açı kayması (`±1.6..2.0 mm`, `±8..12°`), optik bulanıklık (`sigma 0.30–0.75`), sensör gürültüsü (`sigma 1.5–3.8`) ve JPEG sıkıştırma (`Q 74–92`).
- Her iki kare `f478663` içindeki değiştirilmemiş `core.align()` fonksiyonundan geçirilir; reddedilen çiftler atlanmaz, geçersiz sahne oranında dürüstçe raporlanır.

## 3. Örnek Dengesi, Senaryolar ve Olumsuz Kontroller
- **Ana Kör Değerlendirme Seti: `240` çift**
  - Normal (`dogru`): **80 çift (%33.3)**
  - Hatalı toplam: **160 çift (%66.7)**
    - `eksik`: 26 çift (1–2 eksik parça)
    - `fazla`: 26 çift (1–2 fazla parça)
    - `yanlis`: 28 çift (1–2 farklı aile+renk yanlış parça)
    - `ikili_degisim`: 28 çift (2 parça karşılıklı yer değişimi)
    - `uclu_degisim`: 26 çift (3 gözlü döngüsel yer değişimi `a -> b -> c -> a`)
    - `karisik`: 26 çift (2–3 karma hata: eksik+fazla+yanlış veya ikili değişim+eksik/taşıma)
- **Değerlendirme Dışı Olumsuz Kontroller: `24` kare** (240 paydasına karıştırılmaz, ayrı raporlanır):
  - `gizli_kose`: 6 (4 ArUco köşe işaretinden biri kapalı)
  - `sinir_tasma`: 6 (göz beyaz kenar çerçevesi koyu şeritle kapalı)
  - `uzak_kucuk`: 6 (altlık alanı `< 60000 px²`)
  - `karanlik`: 6 (aşırı düşük pozlama, kenar medyanı `< 70`)

## 4. Dondurulmuş Tohumlar ve SHA256 Özetleri
- `MASTER_SEED = 20260719` (ana 240 çift; her çift `MASTER_SEED + pair_idx * 9973`)
- `NEG_SEED = 20260799` (24 olumsuz kontrol; her sahne `NEG_SEED + neg_idx * 7919`)

| Dosya | SHA256 |
| :--- | :--- |
| `tmp/agy-kor-kamera/teslim/takimlar/yerli-yerinde/training/kor_kamera_sinama.py` | `b0f2cff984b01745edd7940effb00e27e351e15a9513ad5ed735ec50f38c0e2a` |
| `takimlar/yerli-yerinde/docs/altlik.pdf` | `e2e38fa237b512b96333eccf613b2a65d16ae3d033ddb682c1d96b1124632ee2` |
| `tmp/agy-kor-kamera/altlik_a4_1188x840.png` | `2502a392ebdc50b7f164bc2dc2c44d1e488c28a81ec2469c98e9a191d9bd76e3` |
| `takimlar/yerli-yerinde/model/yerli-yerinde.onnx` | `2055544e5d202aefe54167c19bc0b02bbfc76ccea6d04a68c0aed12f40909dc3` |
| `takimlar/yerli-yerinde/model/artifacts/compile_meta.json` | `605c0eace559cf00f25890575607346dfaed8eca436e489c7614a861c040dba6` |
| `takimlar/yerli-yerinde/model/artifacts/allowedNode.txt` | `3802c4709202cc373477650dab5c6f6945613eee17de5f3c6f96420cfcb2c754` |
| `takimlar/yerli-yerinde/model/artifacts/onnxrtMetaData.txt` | `7f0f0ced29558a3bd8e7fc5926d48756a454ce757d592adcf007c02f49830d45` |
| `takimlar/yerli-yerinde/model/artifacts/subgraph_0_tidl_net.bin` | `c5db66a52cdb7465aa5891ba889424bfd4b3a24c3bca4e13d49f76c78ac850f3` |
| `takimlar/yerli-yerinde/model/artifacts/subgraph_0_tidl_io_1.bin` | `989b690b3bc129147ace5db377e7fbfdb383ac56ce606d39c1ce0c837030977e` |

## 5. Çalıştırma Komutları (WSL Ubuntu 22.04 `~/tidl11/venv`)
CPU ve TI SDK 11.0 INT16 host emülasyonu aynı OpenCV 4.10.0 ortamında çalıştırılır ve `dataset_jpeg_sha256` eşitliği doğrulanır:
1. CPU: `~/tidl11/venv/bin/python .../kor_kamera_sinama.py --repo .../yerli-yerinde --mat-png .../altlik_a4_1188x840.png --backend opencv --out .../cpu_raw.json`
2. TIDL INT16 host emülasyonu: `TIDL_TOOLS_PATH=~/tidl11/edgeai-tidl-tools/tools/AM67A/tidl_tools LD_LIBRARY_PATH=$TIDL_TOOLS_PATH:$LD_LIBRARY_PATH ~/tidl11/venv/bin/python .../kor_kamera_sinama.py --repo .../yerli-yerinde --mat-png .../altlik_a4_1188x840.png --backend tidl --out .../tidl_raw.json`
3. Karşılaştırma ve Özet: `~/tidl11/venv/bin/python .../kor_kamera_sinama.py --compare .../cpu_raw.json .../tidl_raw.json --out .../teslim/takimlar/yerli-yerinde/docs/kor-kamera/ozet.json`
