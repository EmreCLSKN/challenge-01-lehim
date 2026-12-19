# Canlı kamera

```bash
sudo su
source /opt/t3-edgeai-env
python3 src/sam3_canli.py --adres 192.168.7.2
```

USB kablosuyla bağlı bilgisayarın tarayıcısında `http://192.168.7.2:8080` açılır. `--adres` verilmezse yayın yalnız kartın kendisine açıktır (`127.0.0.1`).

**Bilgisayar olmadan, karta bağlı monitörde:** HDMI monitörü ve USB klavyeyi karta takıp öyle güç verin, giriş yapın ve aynı komutu `--ekran` ile çalıştırın:

```bash
python3 src/sam3_canli.py --ekran
```

Minimal imajda masaüstü gerekmez; görüntü doğrudan ekran belleğine çizilir (`src/ekran.py`). Ctrl+C ile metin ekranına dönülür.

| Seçenek | Anlamı |
|---|---|
| `--kaynak usb` | USB kamera (varsayılan). `/dev/video` numarası ya da MJPEG video dosyası da verilebilir |
| `--adres`, `--port` | Web görüntüsünün adresi; `--port 0` kapatır |
| `--ekran` | Görüntüyü karta bağlı HDMI monitöre çizer |
| `--boy 640x480` | Kameradan istenen boy. Varsayılan 640×480, `--ekran` ile 1280×720 |
| `--esik 0.5` | En düşük güven |
| `--sure 60` | Bu kadar saniye sonra dur |
| `--yedek` | Hızlı motor yerine parçaları sırayla yükleyen motoru kullan |

Durum satırında iki hız ayrı yazar: `goruntu` kutuların güncellenme hızı, `SAM3` yeni nesne aramanın sıklığı ve sonucun yaşıdır.

## Kamera

- Web görüntüsünde 640×480, monitörde (`--ekran`) 1280×720 kullanılır. Kartta 1366×768 monitörle ölçülen kutu hızı 1280×720'de yaklaşık 7, 640×480'de yaklaşık 9 FPS'tir; SAM3'ün hızı değişmez.
- Görüntü bulanıksa merceğin odak halkasını elle çevirin; denenen kamerada yazılımdan odak ayarı yoktur.
- C7x belleği yoğun kullanırken 640×480'de USB'den gelen karelerin %5-10'u eksik veriyle gelir, 1280×720'de daha çoğu; program bunları anlayıp atlar (`atlanan kare`).
- Kablo çıkarsa program kamerayı kendisi yeniden açar; 60 saniyede geri gelmezse durur. Web sayfası da bağlantı kopunca kendisi yeniden bağlanır.
- Karanlıkta kamera pozlamayı uzatır ve kendi hızı saniyede 5-10 kareye düşer.

## Sorun olursa

- **`C7x ... Kartı yeniden başlatıp deneyin`:** bir parça yüklenemeyince C7x'in belleği kirli kalır, yalnız yeniden başlatma düzeltir.
- **`Monitör bulunamadı`:** HDMI kablosunu takıp kartı yeniden başlatın.
- **`USB kamera bulunamadı`:** kamerayı söküp takın, `lsusb` ile bakın.
- **`Kameraya erişilemedi`:** `sudo su` ile root olun.
- Kart uzun çalışmada 81-83 °C'de durur; fan ya da soğutucu önerilir.
