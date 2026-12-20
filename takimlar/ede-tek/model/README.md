# model/

| Dosya | İçerik |
|---|---|
| `model.onnx` | EfficientAD-S (öğretmen + öğrenci + TIDL dostu otokodlayıcı + skor katmanları), tek grafik, opset 11, 44 MB. Kartta doğru çalışan biçime çevrilmiş haldedir (`training/kart_uyumlu.py`); CPU'da özgün modelle birebir aynı sonucu verir |
| `tidl_8bit/` | `model.onnx` için TIDL 11_00_06_00 (AM67A, C7x yazılımı 11_00_00_00) ile derlenmiş 8 bit, 3 alt grafik: `subgraph_{0,1,2}_tidl_net.bin`, `subgraph_{0,1,2}_tidl_io_1.bin`, `allowedNode.txt`, `onnxrtMetaData.txt` |
| `esik.json` | Karar eşiği: 90 sağlam doğrulama görüntüsünün TIDL 8 bit skorlarının en büyüğü (`training/esik_hesapla.py`); test verisi kullanılmadı |

`model.onnx` ile `tidl_8bit/` bir çifttir: biri değişirse öteki de yeniden üretilmelidir. Üretim:
`training/gece.sh` (`05b_kart` ve `06_tidl_8bit` adımları), ayarlar `training/README.md`'de. Derleme
kalibrasyonu yalnızca sağlam eğitim görüntüleriyle yapıldı (1 kare × 3 iterasyon). Dosyalar repoda
tutulur; kurulumda indirme gerekmez.

Kartta doğrulandı (3 Aralık 2026, `olcum/calistir.py`, 200 görüntü): görüntü AUROC 0.9936, piksel AUROC
0.9986, 5.78 FPS, eşik 0.293 ile kaçan hata 0, yanlış alarm 6.
