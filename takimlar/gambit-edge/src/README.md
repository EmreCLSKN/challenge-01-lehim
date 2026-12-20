# src/

Kartta çalışan kod:

| Dosya | Görev |
|---|---|
| `panel.py` | ana uygulama: web sayfası (oyun, köşe seçimi, rehberli veri toplama), oyun akışı, OLED |
| `gambit-panel.service` | paneli kart açılışında başlatan systemd servisi |
| `kamera.py` | Hikrobot (Aravis) ya da OpenCV kamera, kalibrasyon dosyası |
| `tahta.py` | perspektif düzeltme, 64 kare kesme, FEN ↔ etiket |
| `model.py` | kare sınıflandırıcı: onnxruntime + TIDLExecutionProvider (yoksa CPU, uyarıyla) |
| `oyun.py` | geçerli hamlelerle sınırlı hamle tespiti, Stockfish |
| `oled.py` | SSD1306 OLED sürücüsü (SPI + GPIO, ek paket gerektirmez) |
| `oled_taslar.py` | OLED ekran düzeni ve 16×16 taş ikonları |
| `taslar/` | web sayfasındaki taş görselleri (RhosGFX, CC0) |
| `degerlendir.py` | test-seti → `sonuc.json` (TIDL ve CPU karşılaştırması dahil) |
