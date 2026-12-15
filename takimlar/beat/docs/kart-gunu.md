# Kart günü kontrol listesi

Amaç: kartın hangi TIDL sürümünü çalıştırdığını bulmak, modelin hızlandırıcıda gerçek süresini ölçmek, kamerayı ve `olcum/calistir.py`'yi uçtan uca denemek. Bütün çıktılar bilgisayara geri getirilir.

Kartın referans ortama hazırlanması ayrı bir belgede: [kart-kurulum.md](kart-kurulum.md) (imaj, Edge AI paketi, overlay).

## 0. Kartı almadan önce (bilgisayarda)

`kart-gunu` klasörü hazırlanır (repoya konmaz; modeller büyük).

```
kart-gunu/
  paketler/
    duba640_11_00_08_00/  teslim modeli (YOLO11s duba, 640x384), TIDL 11_00_08_00
    duba640_11_00_00_00/  aynı model, TIDL 11_00_00_00
    duba_11_00_08_00/     aynı ağ, 1280x736 (karşılaştırma için)
    (eski Beyaz denemeleri m_*, n_*, s_* de durabilir; deneme.py hepsini sınar)
  prova-test-seti-duba/  calistir.py provası için 30 doğrulama görüntüsü (5 duba sınıfı)
```

İki sürümün paketleri birbirinin çalışma ortamında yüklenmez ("Create state function failed"). Kart 11_00_00_00'ı yüklerse `model/indir.txt` içindeki TIDL dosyalarının adresleri ve SHA256 özetleri HuggingFace deposundaki `tidl_11_00_00_00/` klasörüne göre, `model/derleme.json` da o klasördekiyle değiştirilir.

`prova-test-seti-duba/` test seti değildir: doğrulama verisinden 11 gerçek video karesi ve 19 sentetik kare, gerçek etiketleriyle. Gerçek kareler eğitim videosundan geldiği için mAP'ı iyimserdir. Amaç hattın kartta uçtan uca çalıştığını ve kartın sonucunun bilgisayardaki TIDL benzetimiyle aynı çıktığını görmektir.

## 1. Kurulumu doğrula

```bash
sudo su
source /opt/t3-edgeai-env          # "SDK: 11_00_00" satırını not et
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"   # TIDLExecutionProvider olmalı
```

## 2. Repo ve paketler karta

```bash
git clone https://github.com/klashain/challenge-01.git
cd challenge-01
python3 olcum/kontrol.py --takim beat
```

Paketleri bilgisayardan karta kopyala (bilgisayarda, PowerShell):

```
scp -r $env:USERPROFILE\Desktop\kart-gunu\paketler $env:USERPROFILE\Desktop\kart-gunu\prova-test-seti-duba gemstone@<kart-ip>:~/kart-gunu/
```

## 3. Tek komut: ortam + paketler + kamera

Kamera takılıyken, repo kök dizininden:

```bash
python3 takimlar/beat/src/deneme.py --paketler ~/kart-gunu/paketler --kamera 0
```

Ne yapar:
- Sistem bilgisini kaydeder: sürümler, `uEnv.txt`, firmware, kameralar, bellek, sıcaklık.
- Ortam raporunu çıkarır.
- Her paketi ayrı süreçte hızlandırıcıda yükleyip 50 kez çalıştırır.
- Çalışan ilk paketle 300 karelik kamera kaydı alır.

Çıktı `deneme_<tarih>/` klasörüne yazılır; `OZET.txt` hangi sürümün çalıştığını söyler.

Kamera yoksa `--kamera` verilmez. CSI kamerada GStreamer hattı verilir: `--kamera "v4l2src device=/dev/video2 ! ... ! appsink"`.

## 4. `calistir.py` provası

Bu adım çalışma kopyasını geçici olarak değiştirir; sonunda geri alınır.

Örnekteki `duba640_11_00_08_00`, kartta çalışan sürüme göre değiştirilir.

```bash
cp -r ~/kart-gunu/paketler/duba640_11_00_08_00/* takimlar/beat/model/
rm -rf takimlar/beat/test-seti && cp -r ~/kart-gunu/prova-test-seti-duba takimlar/beat/test-seti
sudo python3 olcum/calistir.py --takim beat
```

Beklenen sonuç `basarili`; çıktı `sonuclar/<tarih>/` altına yazılır.

Hızlandırıcısız karşılaştırma (README "Sonuçlar" bölümü için):

```bash
cd takimlar/beat
python3 src/degerlendir.py --test-seti test-seti --model-dizini model --sonuc /tmp/cpu_sonuc.json --saglayici cpu
cd ../..
```

Geri al:

```bash
git checkout -- takimlar/beat
git clean -fd takimlar/beat/model takimlar/beat/test-seti
git status    # temiz olmalı
```

## 5. Canlı izleme (demo provası)

```bash
python3 takimlar/beat/src/kamera.py --kaynak 0 --model-dizini ~/kart-gunu/paketler/duba640_11_00_08_00
```

Bilgisayardan izlemek için:

```
ssh -L 8080:localhost:8080 gemstone@<kart-ip>
```

Ardından tarayıcıda `http://localhost:8080` açılır.

## 6. Bilgisayara getirilecekler

```
New-Item -ItemType Directory -Force $env:USERPROFILE\Desktop\kart-gunu\sonuc
scp -r gemstone@<kart-ip>:~/challenge-01/deneme_* gemstone@<kart-ip>:~/challenge-01/sonuclar $env:USERPROFILE\Desktop\kart-gunu\sonuc\
```

Bunlara ek olarak not edilecekler:
- `source` çıktısındaki SDK satırı.
- Kamera modeli ve bağlantı şekli (README "Donanım düzeneği").
- Düzeneğin fotoğrafı: `docs/duzenek.jpg` olacak.

## Sorun çıkarsa

- **Hiçbir paket çalışmadı:**
  - Önce `paket_sina.txt`'deki hata satırlarına bak.
  - `Create state function failed` ikisinde de çıktıysa kartın TIDL sürümü ikisinden de farklıdır. `OZET.txt` ve `sistem_firmware.txt`'yi bilgisayara getir: o sürümle yeniden derlenir.
- **`TIDLExecutionProvider` yok:** [kart-kurulum.md](kart-kurulum.md) "Sorun giderme".
- **Kamera açılmadı:** `sistem_kameralar.txt`'de aygıt var mı bak. USB kamerada `--kamera 0` yerine `/dev/videoN` dene.
