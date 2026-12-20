# model_hcsr04/

Kendi veri setimizle (HC-SR04 ultrasonik sensör kartı) eğitilen model; demo videosundaki canlı çalışma
bu modelledir. Jüri değerlendirmesinin modeli `model/` (VisA pcb1) olarak kalır.

| Dosya | İçerik |
|---|---|
| `model.onnx` | `model/` ile aynı mimari (EfficientAD-S, TIDL dostu otokodlayıcı, kart uyumlu biçim), 43 MB |
| `tidl_8bit/` | TIDL 11_00_06_00 ile derlenmiş 8 bit, 3 alt grafik (51 düğüm C7x'te, 10 düğüm Arm'da) |
| `esik.json` | Karar eşiği 0.181: eğitimde kullanılmayan doğrulama kartının (kart 7) 30 sağlam görüntüsünün TIDL 8 bit skorlarının en büyüğü; test kartları kullanılmadı |
| `on_isleme.json` | `{"yumusatma": 0.8}`: küçültmeden önce Gauss yumuşatması (`src/on_isleme.py`); `src/cikarim.py` bu dosyayı okur, veri hazırlamadakiyle aynı ön işlemeyi uygular |

Eğitim: kart 1–6'nın 179 sağlam görüntüsü, 70 000 adım, küçük kayma/dönme/ölçek artırmasıyla
(`training/egit.py --artirma`). Üretim komutları ve sonuçlar ana README'nin "Kendi veri setimiz: HC-SR04"
başlığında.

Kartta doğrulandı (14 Aralık 2026, `test_hcsr04/`, 150 görüntü): görüntü AUROC 0.9704, piksel AUROC
0.8723, 5.76 FPS.
