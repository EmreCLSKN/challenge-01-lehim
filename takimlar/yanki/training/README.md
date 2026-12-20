# K6v2 eğitimi ve model dönüşümü

Bu klasör bilgisayardaki eğitim hattını içerir. Kart yalnızca [hazır modeli](../model/kws_cnn.onnx) ve [çıkarım kodunu](../src/) kullanır. Son tur (`k6v2_tur2`) ile seçilen `k6v2_son` ONNX dosyaları ve teslimdeki ONNX birebir aynıdır.

- ONNX SHA-256 `3c228389ab7e10c4c2accdb784f8d43ef1e0140b7beed785f7882756ba8bb295`
- Eğitim ortamı WSL2, Ubuntu 22.04, Python, PyTorch CPU. TTS ve TI derleme işlemleri ayrı ortamlarda yürütüldü.
- [dsp.py](dsp.py), [model.py](model.py) ve [degerlendir.py](degerlendir.py) eğitim betiklerinin kullandığı Türkçe işlev adlarını ve metadata alanlarını korur. Kart kodu İngilizce adlar kullanır. Eğitim çıktısını doğrudan teslimdeki `model/` üzerine yazmayın.

## 1. Ortam ve veriler

Aşağıdaki sıra **depo dışında boş bir çalışma dizinine** kopyalanmış `training/` klasörü içindir. Komutları bu klasörün üst dizininden çalıştırın. Betikler veri oluşturur, mevcut ara sonuçları kullanabilir ve bazı çıktı dizinlerini yeniden oluşturur. Eğitim verileri, ara ağırlıklar ve kalibrasyon dizileri teslimde yoktur.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r training/requirements-pc.txt
export MSWC=data/mswc/tr/tr SPLITS=data/mswc/tr/tr_splits.csv
KOK=yardım,acil,kaza,düştü,tehlike,kurtar,yangın
```

[Kaynaklar](../README.md#takım-ve-lisans) için ilgili kullanım koşulları geçerlidir. Ses dönüştürme için FFmpeg, hizalama için MMS_FA gerekir. Common Voice Türkçe 28.0 ve FLEURS Türkçe seslerini yerel olarak hazırlayın.

```bash
python3 training/cv_kes.py --cv data/commonvoice/tr --cikti data/commonvoice/kelime --ekli --kontrol 4
python3 training/fleurs_duzen.py --fleurs data/fleurs/tr_tr --cikti data/fleurs/tr_tr/cv_duzen
python3 training/cv_kes.py --cv data/fleurs/tr_tr/cv_duzen --tsv train.tsv,dev.tsv,test.tsv --cikti data/fleurs/tr_tr/kelime --ekli
```

Sentez adımında ayrı bir Python ortamında Piper, tr_TR-dfki-medium sesi ve Coqui XTTS v2 kullanıldı. `TTS_PYTHON` bu ortamın Python yürütücüsünü gösterir. Piper model dosyaları `data/tts/piper/` altında beklenir. Kesim adımı tekrar MMS_FA ortamında çalışır.

```bash
"$TTS_PYTHON" training/tts_uret.py --sadece-sentez --kokler "$KOK" --motorlar piper,xtts --xtts-konusmaci-sayisi 0 --tekrar 1 --cikti tts_acil --is-sayisi 6 --tohum 42
python3 training/tts_uret.py --sadece-kes --kokler "$KOK" --motorlar piper,xtts --cikti tts_acil --is-sayisi 6 --guven 0.35
python3 training/acil_kaynak.py --kesim data/commonvoice/kelime,data/fleurs/tr_tr/kelime \
  --mswc "$MSWC" --splits "$SPLITS" --kokler "$KOK" \
  --arka data/musan/acik/musan/noise --arka-sayi 150 --ek-kaynak tts_acil --cikti kaynak_acil_tts
```

Son turda bu havuzun `kaynak_acil_v2` adlı kopyasından `KAYNAKLAR.csv` içindeki `bicim` değeri “tehlikesiz”, “kazağı”, “kazasker”, “yardımlaşır” veya “yardımlı” olan kayıtlar ve FLEURS kaynaklı “yangın” kesitleri çıkarıldı. Filtre hem dosyalara hem listeye uygulandı. Kaynak listesindeki 13.149 satırın 1.041'i Common Voice, 55'i FLEURS, 4.500'ü MSWC, 150'si MUSAN, 123'ü Piper ve 7.280'i XTTS kaynaklıdır. Bunlar ayrım ve artırma öncesi havuz sayılarıdır. “Kaza” son altı hedef arasında yer almaz.

## 2. Gövde, ince ayar ve ONNX

```bash
bash training/gomme_hat.sh
env KELIMELER=yardım,acil,düştü,tehlike,kurtar,yangın \
  KAYNAK=kaynak_acil_v2 KELIME_KAYNAK=kaynak_acil_v2 \
  AK=training/akislar_acil6 VERI=training/veri_acil6_v2 SURUM=k6v2 \
  TTS_ONEK=tts IS_SAYISI=6 TUR=2 ZOR_ESIK=0.5 AGIRLIK_TABAN=1 \
  ARDISIK=1 HEDEF_FA=3 ZOR_EN_COK=1500 GOVDE=training/modeller/gomme/gomme.pt \
  DONDUR=3 ZAMAN_CONV=7 bash training/yanlis_alarm_azalt.sh
```

[Gövde eğitimi](egit_gomme.py) MSWC'den başlar. [Sınıflandırıcı](egit.py) bu gövdeyi ilk üç dönem dondurur. `ZAMAN_CONV=7` beşinci evrişimi 1 × 7 yapar. Giriş boyutu 1 × 1 × 40 × 98, çıkış sekiz sınıftır. Log-Mel için 16 kHz seste 400 örneklik Hann penceresi, 160 örneklik adım, 512 noktalı FFT ve 100–4000 Hz arasında 40 Mel bandı kullanılır.

Başlangıçta 48.895 örnek vardı. [Zor negatif çıkarımı](zor_negatif.py) iki turda 1.500 ve 1.140 örnek ekledi. Son turda 42.338 eğitim ve 9.197 doğrulama örneği kullanıldı. `egit.py` ONNX opset 11 dışa aktarımını da yapar. Özgün koşuda daha önce üretilen `akislar_acil6` akışları yeniden kullanıldı. Yeni üretilen akışlar aynı sonuçları garanti etmez.

## 3. Toplam olasılık eşiği

Kabuk betiğinin sonundaki 3 yanlış alarm/saat hedefi `max` yöntemi içindir. Teslimde `sum` kullanılır. [Eşik betiği](calisma_nokta2.py) 120 dakikalık negatif ayar akışında toplam olasılığı tarar. Test klipleri karşılaştırma tablosu için okunur. Betik önbellek kullanır, her yeni koşu için boş bir `deney/` dizini kullanın. Aşağıdaki `test-seti` yolu [teslim test setinin](../test-seti/README.md) çalışma kopyasıdır.

```bash
M=training/modeller/k6v2_son
mkdir -p deney
python3 training/degerlendir.py --test-seti test-seti --cikti deney/deg_k6v2_son --model-dizini "$M" --skor max
python3 training/calisma_nokta2.py k6v2_son
```

Özgün `esik_k6v2_son.json` sonucunda 5 ve 10 yanlış alarm/saat hedefleri için sırasıyla 0,776437 ve 0,731139 bulundu. [Teslim ayarları](../model/meta.json) üç basamağa yuvarlandı. Eğitim kopyasındaki Türkçe alanlara bu değerleri yazma komutu aşağıdadır.

```bash
python3 training/meta_skor.py --model "$M" --yontem toplam --esik 0.776 --esik-hassas 0.731
```

## 4. INT8 TIDL derlemesi

Ayrı x86 derleme ortamında SDK 11.0 ile uyumlu edgeai-tidl-tools kullanılır. `TI_TOOLS` araçların kök dizinidir. [Derleme betiği](derle.py) hedef artifacts dizinini varsa silip yeniden oluşturur. Yalnızca yeni bir çıktı yolu kullanın.

```bash
WORK="$PWD"
cd "$TI_TOOLS"
source ./setup_env.sh am67a
cd "$WORK"
python3 training/derle.py --model training/modeller/k6v2_son/kws_cnn.onnx \
  --kalibrasyon model/kalibrasyon.npy --artifacts deney/k6v2_int8/artifacts --bit 8
```

Özgün derleme varsayılan `model/kalibrasyon.npy` dosyasından 64 pencere kullandı. SHA-256 değeri `3e069a250a2d5b9cc334e5fea095e2430395bff363402da2a6ae901f33a23a01`. Bu dosya son eğitim turunun ürettiği `training/modeller/k6v2_son/kalibrasyon.npy` ile aynı değildir. Özgün dizi olmadan birebir derleme doğrulanamaz. Kart değerlendirmesi derleme gerektirmez.
