# training/

- `egit.py`: CWRU titreşim verisinden 0–2 HP kayıtlarıyla `VibraNet2D` modelini eğitir, `model/vibranet2d.onnx` ve `model/model_bilgisi.json` dosyalarını üretir, 3 HP kayıtlarından `test-seti/` klasörünü oluşturur ve TIDL nicemlemesi için eğitim setinden kalibrasyon tensörü kaydeder.
- `tidl_derle.py`: Linux x86_64 ortamında `edgeai-tidl-tools` (`c7x_firmware_version=11_00_00_00`) kullanarak `model/vibranet2d.onnx` dosyasını TI AM67A (J722S) 4 TOPS TIDL hızlandırıcısı için `model/artifacts/` klasörüne derler.
