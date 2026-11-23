# model/

| Dosya | İçerik |
|---|---|
| `model.onnx` | EfficientAD-S (öğretmen + öğrenci + TIDL dostu otokodlayıcı + skor katmanları), tek grafik, opset 11, 31 MB |
| `tidl_8bit/` | `model.onnx` için TIDL 11_00_06_00 (AM67A) ile derlenmiş 8 bit alt grafik: `subgraph_0_tidl_net.bin`, `subgraph_0_tidl_io_1.bin`, `allowedNode.txt`, `onnxrtMetaData.txt` |

| `esik.json` | Karar eşiği: 90 sağlam doğrulama görüntüsünün TIDL 8 bit skorlarının en büyüğü (`training/esik_hesapla.py`); test verisi kullanılmadı |

`model.onnx` ile `tidl_8bit/` bir çifttir: biri değişirse öteki de yeniden üretilmelidir
(`training/k5.sh`, ayarlar `training/README.md`'de). Derleme kalibrasyonu yalnızca sağlam eğitim
görüntüleriyle yapıldı (10 kare × 3 iterasyon). Dosyalar repoda tutulur; kurulumda indirme gerekmez.
