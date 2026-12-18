# training/

Eğitim, kalibrasyon ve dönüştürme betikleri. Eğitim verisi buraya konmaz. Eğitimin yapıldığı ortam ana README'nin "Model" başlığında yazılır.

## bolme.py: nesne-grubu bölme

Fotoğraf dosya adları nesne kimliğiyle başlar (ör. `pet-0123_a.jpg`, `pet-0123_b.jpg` aynı nesnedir; kimlik ilk `_` öncesidir). Aynı nesnenin tüm fotoğrafları aynı bölmeye (train/val/test) gider; test setine sızıntı olmaz. Bölmeler arası yakın-kopya denetimi dHash (ya da aHash) ile yapılır.

```bash
# kuru çalıştırma: yalnızca rapor (bolme_raporu.json)
python3 training/bolme.py ham-foto/ --oran 0.7 0.15 0.15 --tohum 42

# dosyaları kopyala (sınıf alt klasörleri korunur)
python3 training/bolme.py ham-foto/ --kopyala --cikti bolunmus/

# Hamming eşiği ve özet fonksiyonu
python3 training/bolme.py ham-foto/ --hash ahash --hamming 5

# K2 kilitli test modu: test-seti/ kilitli kalır, eğitim havuzu (kaynak + sınıf tabakalı,
# havuz içi yakın-kopyalar atomik kümelenmiş) 0 yakın-kopya ile train/val olarak bölünür
python3 training/bolme.py veri_seti/trashnet_egitim veri_seti/taco_ek_egitim \
  --kilitli-test test-seti/goruntuler \
  --siniflar test-seti/siniflar.txt \
  --ood-kontrol veri_seti/ood_seti veri_seti/trashnet_ood \
  --val-orani 0.15 --tohum 42 --hamming 5 \
  --rapor docs/bolme_raporu.json
```

Çıkış kodu: 0 temiz, 1 bölmeler arasında yakın-kopya veya K2 kuralı ihlali bulundu (rapora bakın), 2 hatalı kullanım. Kilitli K2 bölmesinin son raporu ve deterministik `val_nesne_kimlikleri` listesi [docs/bolme_raporu.json](../docs/bolme_raporu.json) dosyasındadır (`G-26`, `G-27`, `G-31` ve `G-34` aynı `val` bölmesini kullanır).

## saha_foto_hazirla.py: EXIF temizleme, adlandırma ve ön doğrulama

Saha çekimlerini (`G-09`, `G-12`, `G-18`, `G-19`) `training/bolme.py` ve `olcum/kontrol.py` kurallarına uyumlu hale getirir: EXIF yön bilgisini piksele işler, tüm EXIF/GPS/XMP/IPTC üst verilerini siler, `<sinif>-<nesneid>_<n>.jpg` biçiminde yeniden adlandırır ve `bolme.py` kuru koşusuyla doğrular.

```bash
# tekil fotoğraf EXIF temizliği (ör. G-09 docs/duzenek.jpg)
python3 training/saha_foto_hazirla.py tekil ham_duzenek.jpg --cikti docs/duzenek.jpg

# toplu hazırlama (her fiziksel nesne kendi alt klasöründe: <sinif>/<nesne>/*.jpg)
python3 training/saha_foto_hazirla.py hazirla ham-tur1/ --cikti temiz-tur1/

# ikinci turda nesne kimliği çakışmaması için --baslangic-id ile devam
python3 training/saha_foto_hazirla.py hazirla ham-tur2/ --cikti temiz-tur2/ --baslangic-id 16

# EXIF, dosya adı, sınıf dengesi ve bolme.py yakın-kopya doğrulaması
python3 training/saha_foto_hazirla.py denetle temiz-tur1/ --tur g12
```

## acik_veri_hazirla.py: açık lisanslı eğitim/OOD veri indirme (TrashNet + TACO)

Eğitim ve OOD verilerini repoya kopyalamadan (`K-20`) yalnızca izinli HTTPS kaynaklarından indirir: **TrashNet (`MIT`)** temiz arka plan verisi + **TACO (`CC BY 4.0 / CC`, `img.tacodataset.org`)** gerçek saha bbox kırpımları (`ODbL`/`SA`/`NC` görselleri dışlanır; `test-seti/` ile `0 image_id` ve `0 dHash` çakışması, OOD için 4 sınıftan nesne içermeyen saf kare seçimi). Tüm görsellerin EXIF/GPS üst verileri silinir ve `LISANS_VE_ATIFLAR.md` otomatik üretilir.

```bash
# eğitim + kilitli test adayı + dengeli saf OOD setini çalışma dizini altında üret
python3 training/acik_veri_hazirla.py --cikti veri_seti --ood-kategori-siniri 8
```

## ek_veri_v4_dogrula.py: ek açık-lisanslı paket doğrulama (`G-34`)

Ortak Drive üzerinden aktarılan ek veri paketinin (`game-of-stones-ek-veri-v4.zip`, `221` görsel: `54` cam, `13` PET, `146` OOD, `8` ayrı kırık cam; bkz. [docs/ek_veri_v4_raporu.json](../docs/ek_veri_v4_raporu.json)) `training/egit.py` öncesinde tüm proje kapılarına (`0` EXIF, `0` yasaklı lisans `ODbL`/`NC`/`SA`/`ND`, `K-17` adlandırma, `val`/`test`/`ood_seti` kimlik çakışması yok, `dHash <= 6` yakın-kopya yok, `kirik_cam_ayri/` ayrımı korunmuş) uyduğunu doğrular (`K-20` gereği görseller repoya eklenmez):

```bash
python3 training/ek_veri_v4_dogrula.py veri_seti/game-of-stones-ek-veri-v4 \
  --bolme-raporu docs/bolme_raporu.json \
  --mevcut-dizin test-seti/goruntuler \
  --mevcut-dizin veri_seti/trashnet_egitim \
  --mevcut-dizin veri_seti/taco_ek_egitim \
  --mevcut-dizin veri_seti/ood_seti \
  --mevcut-dizin veri_seti/trashnet_ood
```

## Model ihracından sonra: sözleşme kontrolü (`src/model_kontrol.py`)

`model/model.onnx` PR'a girmeden önce değerlendirme ve canlı demonun beklediği biçime uyduğunu tek komutla doğrulayın:

```bash
pip install onnx   # isteğe bağlı: opset ve Softmax düğümü denetimi için
python3 src/model_kontrol.py              # model/model.onnx, test-seti/, model/esik.json
```

Denetlenenler:
- opset 13, tek giriş `(1, 3, 224, 224)` float32.
- Ham logit (çıkışta Softmax yok), `siniflar.txt` ile aynı sayıda çıkış.
- Örnek görüntülerde **sınıf sırası** (yanlışsa doğru sırayı önerir).
- `esik.json` geçerliliği.

Herhangi bir `HATA` varsa çıkış kodu 1'dir.

## egit.py: MobileNetV2 eğitimi ve ONNX (`opset=13`) ihracı (`G-26`)

`test-seti/siniflar.txt` sınıf sırasını (`K-16`), `docs/bolme_raporu.json` içindeki kilitli `val_nesne_kimlikleri` ayrımını (`K-18`) ve `src/onisleme.py` önişlemesini (`K-26`) birebir kullanarak 4 sınıflı, Softmax'sız ham logit üreten `model/model.onnx` (`opset=13`, sabit `(1, 3, 224, 224)` float32) üretir (`K-08`):

```bash
# Model B (TrashNet + TACO): Colab veya yerel GPU/CPU
python3 training/egit.py veri_seti/trashnet_egitim veri_seti/taco_ek_egitim \
  --siniflar test-seti/siniflar.txt \
  --bolme-raporu docs/bolme_raporu.json \
  --cikti-onnx model/model.onnx \
  --val-logit-cikti val_logitler.npz

# Model B v3 (ek TR cam/saha + 90° dik açı döndürme + opsiyonel ayrı OOD Outlier Exposure)
# Not: --ood-dizinleri değerlendirmede kullanılan OOD kümesinden ayrı olmalıdır. Örneğin
# eğitimde trashnet_ood kullanıldıysa zor_ood_degerlendir.py raporunda görülmemiş OOD
# olarak yalnızca veri_seti/ood_seti (60) ayrı raporlanmalıdır (K-18/K-19).
python3 training/egit.py veri_seti/trashnet_egitim veri_seti/taco_ek_egitim veri_seti/saha_cam_egitim \
  --siniflar test-seti/siniflar.txt \
  --bolme-raporu docs/bolme_raporu.json \
  --dik-dondurme 0.5 \
  --ood-dizinleri veri_seti/trashnet_ood \
  --ood-agirlik 0.05 \
  --ood-marj-ic -4.0 --ood-marj-dis -1.5 \
  --cikti-onnx model/model.onnx \
  --val-logit-cikti val_logitler.npz

# Sözleşme doğrulaması
python3 src/model_kontrol.py
```

## tidl_derle.py: TI Edge AI TIDL derlemesi (`rel_11_00`, `SOC=am67a`) (`G-14` / `G-29`)

ONNX modellerini PC'deki Ubuntu 22.04 + `edgeai-tidl-tools` (`rel_11_00`, `SOC=am67a`) Docker ortamında (`--shm-size=1g` ile, TIOVX ortak bellek gereksinimi nedeniyle) `TIDLCompilationProvider` ile INT8 PTQ derler, `tempDir/` artıklarını temizler, 1 subgraph (`K1`/`K-09`) kapısını denetler ve isteğe bağlı host emülasyonuyla `CPU` vs. `TIDL` çıktı farkını raporlar:

```bash
# K1 kuru derleme (örnek MobileNetV2 ONNX -> 1 subgraph doğrulaması)
python3 training/tidl_derle.py \
  --model kuru_mobilenetv2.onnx \
  --kalibrasyon-dizini test-seti/goruntuler \
  --artifacts kuru_artifacts \
  --kalibrasyon-karesi 16

# Model B TIDL 16-bit derlemesi (K-11 ablasyonu sonrası seçilen; yalnızca eğitim split'inden 40 kare)
# Not: O1 C7x firmware 11_00_00 uyumu için tidl_tools 11_00_06_00 kullanılmalıdır.
python3 training/tidl_derle.py \
  --model model/model.onnx \
  --kalibrasyon-dizini veri_seti/egitim_havuzu \
  --bolme-raporu docs/bolme_raporu.json \
  --artifacts model/artifacts \
  --tensor-bits 16 \
  --kalibrasyon-karesi 40 \
  --kalibrasyon-iterasyonu 15 \
  --rapor docs/tidl_derleme_raporu.json
```

## kalibre.py: sıcaklık ölçekleme (T), enerji eşiği ve risk-kapsam kalibrasyonu (`G-27` / `G-34`)

Kilitli `test-seti/`'ne dokunmadan (`K-12`) yalnızca doğrulama (`val`) logitlerinden sıcaklık `T > 0` (NLL minimizasyonu) ve enerji eşiği `esik` (hedef ID kapsam yüzdeliği) kalibre eder; `model/esik.json` ile risk-kapsam ve güvenilirlik verilerini (`docs/kalibrasyon_raporu.json`) yazar:

```bash
# Taslak FP32 val kalibrasyonu (G-27)
python3 training/kalibre.py \
  --model model/model.onnx \
  --val-dizinleri veri_seti/trashnet_egitim veri_seti/taco_ek_egitim \
  --ood-dizinleri veri_seti/ood_seti veri_seti/trashnet_ood \
  --bolme-raporu docs/bolme_raporu.json \
  --siniflar test-seti/siniflar.txt \
  --kapsam-hedefi 0.90 \
  --esik-cikti model/esik.json \
  --rapor-cikti docs/kalibrasyon_raporu.json

# O1 TIDL val logitleriyle son kalibrasyon (G-34; G-31 o1_dogrula.py çıktısıyla uyumlu yol)
python3 training/kalibre.py --val-logitler cikti/o1_val_logitler.npz --bolme-raporu docs/bolme_raporu.json
```

## o1_dogrula.py: O1 kartında CPU vs. TIDL ölçümü ve `val` logit çıkarımı (`G-31` / `G-36`)

T3 Gemstone O1 kartında (veya Docker TIDL emülasyonunda) `dpkg` Edge AI paket sürümlerini kaydeder, `src/onisleme.py` (`K-26`) ve `ISINMA=5` ısınma koşusuyla `CPUExecutionProvider` vs. `TIDLExecutionProvider` doğruluk/gecikme/FPS kıyaslamasını üretir; `--yalnizca-val` modunda kilitli `test-seti/` sızıntısını engelleyerek `kalibre.py --val-logitler` için `.npz` çıkarır:

```bash
# G-31: O1 üzerinde yalnız K2 val setinden TIDL logitleri + CPU vs. TIDL farkı
python3 training/o1_dogrula.py \
  --dizin veri_seti/trashnet_egitim veri_seti/taco_ek_egitim \
  --bolme-raporu docs/bolme_raporu.json \
  --yalnizca-val \
  --val-logit-cikti cikti/o1_val_logitler.npz \
  --rapor cikti/o1_val_rapor.json

# G-36: Kilitli test-seti/ üzerinde CPU vs. TIDL hız ve doğruluk tablosu
python3 training/o1_dogrula.py \
  --dizin test-seti/goruntuler \
  --rapor cikti/o1_cpu_tidl.json \
  --markdown-cikti cikti/o1_cpu_tidl.md
```

## guvenilirlik_ciz.py: güvenilirlik diyagramı ve risk-kapsam grafiği (`G-34` / `K-30`)

`docs/kalibrasyon_raporu.json` verisinden ek çizim kütüphanesi gerektirmeden (saf Pillow, 2x süperörnekleme) iki panelli [docs/guvenilirlik_egrisi.png](../docs/guvenilirlik_egrisi.png) grafiğini üretir (`#31` O1 TIDL kalibrasyonundan sonra tek komutla güncellenir):

```bash
python3 training/guvenilirlik_ciz.py \
  --rapor docs/kalibrasyon_raporu.json \
  --cikti docs/guvenilirlik_egrisi.png
```

## zor_ood_degerlendir.py: zor örnek ve OOD analizi (`G-34` / `K-19`)

`training/zor_ornek_hazirla.py` (`G-19`) ile üretilen zor örnekler ve 4 sınıf dışı OOD klasörleri üzerinde `model/model.onnx` (isteğe bağlı `--artifacts model/artifacts` ile TIDL) + `model/esik.json` başarımını (4-sınıf doğruluk, 2'li DOA/mavi kutu doğruluğu, red oranı, kabul doğruluk artışı, yanlış DOA kabul oranı ve ID-vs-OOD AUROC) ölçerek [docs/zor_ood_raporu.json](../docs/zor_ood_raporu.json) ve [docs/zor_ood_raporu.md](../docs/zor_ood_raporu.md) üretir:

```bash
python3 training/zor_ood_degerlendir.py \
  --model model/model.onnx \
  --esik model/esik.json \
  --siniflar test-seti/siniflar.txt \
  --zor-dizin veri_seti/zor_ornekler \
  --ood-dizinleri veri_seti/ood_seti veri_seti/trashnet_ood \
  --manifest veri_seti/manifest.json \
  --val-logitler cikti/o1_val_logitler.npz \
  --bolme-raporu docs/bolme_raporu.json \
  --cikti-json docs/zor_ood_raporu.json \
  --cikti-md docs/zor_ood_raporu.md
```

## enerji_olcum_raporla.py: O1 güç ve çıkarım başına enerji raporu (`G-35` / `K-30`)

USB-C güç ölçer veya multimetre watt okumaları ile ortalama çıkarım gecikmesini (`ms`) birleştirerek çıkarım başına enerji (`mJ`), 1.000 çıkarım (`mWh`) ve `FPS/W` değerlerini JSON ve README uyumlu Markdown tablo olarak üretir *(yalnızca Python standart kütüphanesi; bkz. [docs/saha_ve_o1_kurulum.md](../docs/saha_ve_o1_kurulum.md))*:

```bash
python3 training/enerji_olcum_raporla.py \
  --o1-rapor cikti/o1_cpu_tidl.json \
  --bosta-watt 2.10 2.15 2.12 \
  --cpu-watt 4.80 4.90 4.85 \
  --tidl-watt 3.90 3.95 3.92 \
  --olcer "USB-C guc olcer" \
  --besleme "5V 5A" \
  --cikti-json cikti/enerji_raporu.json \
  --cikti-md cikti/enerji_raporu.md
```
