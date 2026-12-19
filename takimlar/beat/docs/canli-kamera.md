# Canlı kamera

Bir kez kurulur, sonra hep aynı komutla açılır:

```bash
sudo bash kur.sh
sudo beat
```

- **Karta bağlı monitörde:** HDMI monitörü ve USB klavyeyi takın, giriş yapın ve `sudo beat` yazın. Minimal imajda masaüstü gerekmez; görüntü doğrudan ekran belleğine çizilir (`src/ekran.py`). Ctrl+C ile metin ekranına dönülür.
- **Bilgisayardan:** monitör yoksa ve kart USB kablosuyla bilgisayara bağlıysa tarayıcıda `http://192.168.7.2:8080` açılır.

`sudo beat`, root olarak `source /opt/t3-edgeai-env` ve `python3 src/sam3_canli.py` komutlarını çalıştırır. Aşağıdaki seçenekler `beat`'e de verilebilir, örneğin `sudo beat --boy 640x480`.

| Seçenek | Anlamı |
|---|---|
| `--kaynak usb` | USB kamera (varsayılan). `/dev/video` numarası ya da video dosyası da verilebilir; `sudo beat video.mp4` aynı işi yapar |
| `--adres`, `--port` | Web görüntüsünün adresi; `--port 0` kapatır |
| `--ekran` | Görüntüyü karta bağlı HDMI monitöre çizer |
| `--boy 640x480` | Kameradan istenen boy. Varsayılan 640×480, `--ekran` ile 1280×720 |
| `--esik 0.5` | En düşük güven |
| `--sure 60` | Bu kadar saniye sonra dur |
| `--yedek` | Hızlı motor yerine parçaları sırayla yükleyen motoru kullan |

Durum satırında iki hız ayrı yazar: `goruntu` kutuların güncellenme hızı, `SAM3` yeni nesne aramanın sıklığı ve sonucun yaşıdır.

## Kamera

- Web görüntüsünde 640×480, monitörde (`--ekran`) 1280×720 kullanılır. Kartta 1366×768 monitörle ölçülen kutu hızı 1280×720'de 5-7, 640×480'de yaklaşık 9 FPS'tir; SAM3'ün hızı değişmez.
- Görüntü bulanıksa merceğin odak halkasını elle çevirin; denenen kamerada yazılımdan odak ayarı yoktur.
- C7x belleği yoğun kullanırken 640×480'de USB'den gelen karelerin %5-10'u eksik veriyle gelir, 1280×720'de daha çoğu; program bunları anlayıp atlar (`atlanan kare`).
- Kablo çıkarsa program kamerayı kendisi yeniden açar; 60 saniyede geri gelmezse durur. Web sayfası da bağlantı kopunca kendisi yeniden bağlanır.
- Karanlıkta kamera pozlamayı uzatır ve kendi hızı saniyede 5-10 kareye düşer.

## Video dosyası

`sudo beat video.mp4` kamera yerine dosyayı oynatır. Kareler açılışta bir kez çözülür (`video hazırlanıyor: %40`), sonra video gerçek hızında, kameradan geliyormuş gibi oynar. Saniyede 10 kare alınır, uzun kenarı 1280 pikselden büyük kareler küçültülür. En çok ilk 120 saniye oynatılır. 4K videoların hazırlanması uzun sürer; 1080p ya da 720p önerilir. Monitörde ölçülen kutu hızı yaklaşık 5 FPS'tir. Ses çalınmaz.

## Sorun olursa

- **`C7x ... Kartı yeniden başlatıp deneyin`:** bir parça yüklenemeyince C7x'in belleği kirli kalır, yalnız yeniden başlatma düzeltir.
- **`Monitör bulunamadı`:** HDMI kablosunu takıp kartı yeniden başlatın.
- **`Video açılamadı`:** videoyu mp4 (H.264) olarak kaydedin.
- **`USB kamera bulunamadı`:** kamerayı söküp takın, `lsusb` ile bakın.
- **`Kameraya erişilemedi`:** `sudo su` ile root olun.
- Kart uzun çalışmada 81-83 °C'de durur; fan ya da soğutucu önerilir.
