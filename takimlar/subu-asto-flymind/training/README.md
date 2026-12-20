# training/

Eğitim, veri hazırlama, ince ayar ve ONNX dışa aktarma betikleri:

- `train_fly_stereo_v3.py` — `FlyStereoDepthV3` (36×128 ommatidyum, ON/OFF yatay yanal inhibisyon, 3 ölçekli NCC, popülasyon-vektörü okuması) eğitimi ve ONNX dışa aktarımı.
- `prepare_bottle_dataset.py` & `enrich_bottle_dataset.py` — COCO `val2017` şişe görüntüleri, poligon kesimleri ve zor negatif nesnelerin hazırlanması.
- `train_fly_bottle.py` — `FlyBottleConnectomeNet` temel eğitimi (COCO + oda arka planı domain uyarlaması).
- `finetune_fly_bottle.py` — Gerçek kamera su şişesi kareleri üzerinde ince ayar ve ONNX dışa aktarımı.
- `collect_stereo_depth.py` & `collect_bottle_frames.py` — ROS 2 stereo akışından kalibre veri toplama yardımcı betikleri.

Eğitimler geliştirme bilgisayarında PyTorch (CUDA) ile yapılmış, yalnızca son ONNX modelleri `model/` klasörüne konulmuştur.
