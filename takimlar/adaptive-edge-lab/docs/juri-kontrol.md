# E30 jüri ön kontrolü

- `degerlendir.sh` resmî değişkenleri kullanır: `TAKIM_DIZINI`, `TEST_SETI`, `CIKTI_DIZINI`. Ağ bağlantısı veya gömülü demo klibi/komutu gerekmez. E30 model ve dört TIDL dosyası içerik bazında doğrulanır.
- `sonuc.json` yalnız gerçek, ayrı etiketli veriyle TIDL değerlendirmesi tamamlandığında yazılır. Varsayılan modda CPU'ya oturum düşüşü hata olarak kabul edilir. Kart başlangıç kaydından 272/272 offload ayrıca doğrulanır.
- Sonuç yalnız dört sınıflı tespiti ölçer; hedef takibi, yeniden eşleme veya ilişki doğruluğu bu metrikten çıkarılmaz. Zamanlama teker teker okunan bağımsız görüntülerde üç görünüm içindir; demo FPS'iyle aynı protokol değildir.
- 2 CC0 fotoğraf ile gerçek E30 ONNX CPU çıkarımı, 6 çağrı, geçti. Bu fotoğraflar tanı amaçlı ayrı pakettedir; resmi değerlendirme bunları reddeder. Ne AP skoru üretilmiştir ne de fiziksel O1 jüri testi çalıştırılmıştır.
- Temiz E30 çalışma zamanı `model/` altında mevcut ve arşiv özeti doğrulandı. 8 görüntülü Open Images seti ve 12 insan etiketli kutu `test-seti/` altında mevcut. CPU tanı koşusu 24 gerçek çağrı ile geçti. Kalan fiziksel doğrulama çevrimdışı O1 jüri koşusu. Eğitim ve kalibrasyon fotoğrafları yayımlanmadı.
- Repo kökünden önce `python3 olcum/kontrol.py --takim adaptive-edge-lab`, ardından kartta `sudo python3 olcum/calistir.py --takim adaptive-edge-lab` çalıştırılır. Jüri çalışma kopyasında eklentilerin (TIDL ORT, Python OpenCV ve NumPy) referans ortamdan görüldüğü doğrulanmalıdır.
