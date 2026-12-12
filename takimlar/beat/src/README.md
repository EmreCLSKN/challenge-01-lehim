# src/

Kart üzerinde çalışan kod. Çıkarımın tamamı T3-GEM-O1 üzerinde yapılır; kurulum tamamlandıktan sonra internet bağlantısı gerekmez.

| Dosya | Görev |
|---|---|
| `degerlendir.py` | `test-seti/` üzerinde modeli çalıştırır, metrikleri hesaplar, `sonuc.json` ve `tahminler.json` yazar (`degerlendir.sh` çağırır). `--saglayici cpu` ile hızlandırıcısız karşılaştırma yapılır. |
| `olcum.py` | mAP@0.5, mAP@0.5:0.95, kesinlik ve anma hesabı (yalnızca numpy, COCOeval akışıyla aynı). |
| `cikarim.py` | `model/` içindeki Beyaz paketini çalıştırır: ağ hızlandırıcıda ham P3/P4/P5 çıktısı verir, kutu çözümü (DFL) ve sınıf başına NMS burada numpy ile yapılır; ön işleme Beyaz eğitimindekiyle aynı (oran korunur, sol üst + 114 dolgu, BGR, 0-1). Ölçüm eşiği 0,001 (Beyaz'ın doğrulama mAP'ıyla aynı akış; gerçek bir modelde 12 karede 368 kutu birebir aynı çıktı). Model sınıfları `test-seti/siniflar.txt`'ye adla eşlenir (Türkçe harf ve büyük/küçük harf farkı önemsenmez); test setinde olmayan model sınıfı atılır, modelde olmayan test sınıfı hata verir. TIDL yoksa CPU'ya sessizce düşmez, hata verir. |
| `ortam_raporu.py` | Kartın yazılım ortamını salt okunur raporlar: Edge AI paket sürümleri, ONNX Runtime sağlayıcıları, numpy/OpenCV varlığı, overlay'ler, kameralar. |
| `test_olcum.py` | Metrik ve değerlendirme akışı testleri (kartsız çalışır). |
| `kamera.py` | Canlı uygulama: kameradan (USB `--kaynak 0`, aygıt yolu, GStreamer hattı) ya da video dosyasından kare alır, `cikarim.py` ile tespit yapar, kutuları ve FPS/gecikmeyi çizer; tarayıcıya MJPEG akışı (`/`, `/akis`, `/kare.jpg`) ve isteğe bağlı `--kayit` ile .mp4 kaydı. Yayın varsayılan olarak yalnız 127.0.0.1'e açıktır (SSH tüneliyle izlenir). |
| `paket_sina.py` | Kart günü sınaması: birkaç derlenmiş model klasörünü kartın hızlandırıcısında ayrı süreçlerde yükler; hangisinin çalıştığını, uçtan uca ve yalnız hızlandırıcı süresini raporlar (farklı TIDL araç sürümleriyle derlenmiş paketleri ayırt etmek için). |
| `deneme.py` | Kart günü tek komutu: sistem bilgisini ve ortam raporunu kaydeder, verilen paket klasörlerini (farklı TIDL sürümleriyle derlenmiş) `paket_sina.py` ile hızlandırıcıda dener, isteğe bağlı kamerayla kısa kayıt alır, hepsini tek klasöre ve `OZET.txt`'ye yazar. Hiçbir şey kurmaz ya da silmez. Adımlar: [docs/kart-gunu.md](../docs/kart-gunu.md). TIDL benzetiminde denendi: 11_00_08_00 araçlarıyla 08 paketi çalıştı, 00 paketi "Create state function failed" ile ayrıldı. |
| `test_cikarim.py` | Ön ve son işleme testleri; oturum sahte nesneyle değiştirilir (kartsız, onnxruntime gerektirmez): yerleşim ve ölçek, BGR/0-1 tensör, DFL kutu çözümü, sınıf eşleştirme, sınıf başına / sınıftan bağımsız NMS, yanlış bilgi dosyası. |
| `test_kamera.py` | Kamera okuma iş parçacığı (hep en yeni kare, kopukta hata) ve yayın tamponu testleri (kamerasız). |
