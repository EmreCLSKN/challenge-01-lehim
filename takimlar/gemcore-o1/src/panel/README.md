# Araç paneli (sürüş kodu)

Demo videosundaki aracı süren program. Kartta çalışır: kameradan kare alır, segmentasyon modelini TIDL hızlandırıcısında çalıştırır, şerit ortasını bulur, motorları Build HAT üzerinden sürer ve tarayıcıdan açılan bir kontrol paneli sunar. Demo videosu bu panelin maske görünümünden kaydedildi (`KAYIT` tuşu + `video_yap.py`).

`baslat.sh` varsayılan olarak bu repodaki modeli açar: `../../model/v8_g24.onnx`. TIDL çıktıları da aynı yerdeki `model/v8_g24_tidl/` klasöründen okunur. Değerlendirme (`degerlendir.sh`, `src/degerlendir.py`) bu klasörü kullanmaz.

## Gereken donanım

- T3 Gemstone O1, referans ortam (T3 Gemstone OS Minimal v2026.1 + t3-gem-o1-edgeai 11.0)
- Raspberry Pi Camera Module 3 Wide (IMX708). O1 için topluluk portu kurulu olmalı (`/dev/video-imx708-cam0`). Bu yoksa kod IMX219 boru hattına düşer.
- Raspberry Pi Build HAT, O1'e UART ile bağlı (`/dev/ttyS3`)
- 4 LEGO Technic motor, Build HAT'in A–D portlarında (sağ ön B, sağ arka A, sol ön D, sol arka C)
- Sollama için ICM-20948 IMU (SPI, `/dev/spidev0.3`). IMU yoksa panel açılır, yalnız sollama kapalı kalır.

## Donanım olmadan

Kuru çalışma modu ve video dosyasından besleme modu **yok**. Program açılırken Build HAT'e bağlanır; Build HAT bulunamazsa panel başlamaz. Kamera boru hattı da kartın kamera aygıtını bekler. Modeli donanımsız denemek için `src/degerlendir.py` kullanılır.

## Kartta çalıştırma

```bash
cp -r buildhat_o1 ~/buildhat_o1      # surus_o1.py Build HAT katmanını bu yoldan yükler
pip install buildhat smbus2 pyserial # referans ortamdakilere ek olarak panelin ihtiyacı
./baslat.sh                           # panel: http://<kart>:8084
./durdur.sh
```

Başka bir model dosyası açmak için: `MODELLER=/yol/model.onnx ./baslat.sh`. Modelin yanında `<ad>.tidl/` ya da `<ad>_tidl/` klasörü varsa model TIDL sağlayıcısıyla açılır, yoksa CPU'da (aşağıdaki doğrulamaya bakın).

## Hızlandırıcıda çalıştığını doğrulama

`baslat.sh` programı `sudo` ile başlatır. `sudo` ortam değişkenlerini (`LD_LIBRARY_PATH` dahil) siler. Bu yüzden referans ortamda model hiçbir uyarı vermeden CPU'ya düşebilir.

Modelin nerede çalıştığı panelden anlaşılır:

- **Model süresi:** TIDL'de yaklaşık 18–24 ms, CPU'da yaklaşık 530 ms.
- **Sürüş hızı:** TIDL'de yaklaşık 12 kare/sn, CPU'da 2 kare/sn'nin altı.

`surus.log`'daki `...: TIDL (...)` satırı yalnız TIDL klasörünün bulunduğunu gösterir; sağlayıcının gerçekten TIDL olduğunu göstermez.

## Ne nereden geliyor

- **Model (yapay zekâ):** şerit çizgileri ve yol, buradan şerit ortası ve direksiyon. Hemzemin geçitte durma da modelden gelir: hemzemin sınıfının alt banttaki oranına bakılır.
- **Klasik görüntü işleme (HSV renk eşiği + geometri):** yeşil ışık (`yesil_isik_px`), turuncu engel kutusu (`kutu_bul`), mavi park alanı (`park.mavi_bul`).

## Dosyalar

| Dosya | Ne yapar |
|---|---|
| `surus_o1.py` | Ana program: kamera, model, şerit ortası, direksiyon, sollama, park, HTTP panel sunucusu |
| `sayfa.html` | Tarayıcı paneli |
| `baslat.sh`, `durdur.sh` | Paneli başlatır ve durdurur |
| `serit_kus.py` | Maskeden kuş bakışı şerit uydurma |
| `park.py` | Mavi dikdörtgene park |
| `yolo_harita.py` | İsteğe bağlı YOLO segmentasyon çıktısını panel maskesine çevirir. YOLO modeli repoda yok, varsayılan olarak açılmaz. |
| `elle_surus.py` | Kamera boru hattı (GStreamer) ve eski PCA9685 sürücüsü |
| `imx708_kip.sh` | Camera Module 3 Wide (IMX708) kip ayarı |
| `video_yap.py` | Panel kaydını videoya çevirir |
| `serit026_servis.py`, `serit_opencv_pi.py` | Takımın Raspberry Pi döneminden kalan OpenCV şerit hattı; panelde `P` ile seçilen ayrı Mecanum modu kullanır |
| `buildhat_o1/` | LEGO Build HAT'in O1'de çalıştırılması (`bh_o1.py`), motor, enkoder ve IMU katmanı |
| `kontrol.sh` | Kartta hızlı durum kontrolü |
