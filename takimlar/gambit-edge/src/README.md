# src/

Kartta çalışan kod:

| Dosya | Görev |
|---|---|
| `tahta.py` | köşe sıralama, perspektif düzeltme, 64 kare kesme, FEN ↔ etiket |
| `model.py` | kare sınıflandırıcı: onnxruntime + TIDLExecutionProvider (yoksa CPU) |
| `oyun.py` | geçerli hamle kısıtlı hamle tespiti, Stockfish (oyna/antrenör) |
| `kamera.py` | kamera, kalibrasyon dosyası, otomatik köşe bulma, ekrana çizim |
| `kalibre.py` | köşe kalibrasyonu (bir kez) → `ayarlar/kalibrasyon.json` |
| `canli.py` | canlı uygulama: oyna / antrenör / kayıt |
| `degerlendir.py` | test-seti → `sonuc.json` (TIDL ve CPU karşılaştırması dahil) |
