# training/

Eğitim, veri hazırlama, ince ayar ve ONNX dışa aktarma betikleri:

- `train_fly_stereo_v3.py` — `FlyStereoDepthV3` (36×128 ommatidyum, ON/OFF yatay yanal inhibisyon, 3 ölçekli NCC, popülasyon-vektörü okuması) eğitimi ve ONNX dışa aktarımı.
- `prepare_bottle_dataset.py` & `enrich_bottle_dataset.py` — COCO `val2017` şişe görüntüleri, poligon kesimleri ve zor negatif nesnelerin hazırlanması.
- `train_fly_bottle.py` — `FlyBottleConnectomeNet` temel eğitimi (COCO + oda arka planı domain uyarlaması).
- `finetune_fly_bottle.py` — Gerçek kamera su şişesi kareleri üzerinde ince ayar ve ONNX dışa aktarımı.
- `collect_stereo_depth.py` & `collect_bottle_frames.py` — ROS 2 stereo akışından kalibre veri toplama yardımcı betikleri.

Eğitimler geliştirme bilgisayarında PyTorch (CUDA) ile yapılmış, yalnızca son ONNX modelleri `model/` klasörüne konulmuştur.

## Stereo eğitimini yeniden çalıştırma

Repo kökünden `cd takimlar/subu-asto-flymind` komutuyla takım klasörüne geçin. Eğitim ortamında PyTorch, NumPy, OpenCV, ONNX, ONNX Runtime ve kullanılan PyTorch sürümüne göre ONNX Script gerekir. Değerlendirme için eğitim gerekmez.

Özgün eğitim oturumları ve başlangıç ağı depoda yoktur. Kendi kayıtlarınızı ana README'deki ROS 2 yayıncısı çalışırken üç farklı oturumda toplayın. Her komutun tamamlanmasını bekleyin. Kayıt betiği mevcut klasörlere veri ekler, yeni bir veri diziniyle başlayın.

```bash
python3 training/collect_stereo_depth.py --output outputs/stereo_depth_samples --max-samples 60
python3 training/collect_stereo_depth.py --output outputs/stereo_depth_samples_v2 --max-samples 60
python3 training/collect_stereo_depth.py --output outputs/stereo_depth_samples_far --max-samples 80
python3 training/train_fly_stereo_v3.py
```

Sıralı kayıtlarda ilk oturumun 46. örneğinden sonrası (46 dahil), ikincinin ilk 15 örneği ve uzak mesafe oturumunun 26–45. örnekleri doğrulamaya ayrılır. Diğerleri eğitimde kullanılır. Her NPZ dosyası sol ve sağ BGR görüntülerini (`left`, `right`) ve metre cinsinden `depth_m` etiketini içerir. Test setini eğitime katmayın.

`outputs/fly_connectome.pt` varsa ilk iki bağlantı katmanı bu ağdan başlatılır. Yoksa rastgele başlangıç kullanılır. Yeni kayıtlarla veya farklı başlangıçla aynı skorlar garanti edilmez. Çıktı `exports/fly_stereo_depth_v3.onnx` altında oluşur, teslim edilen model değişmez.
