# src/

T3 Gemstone O1 üzerinde internet bağlantısı olmadan çalışan çıkarım, değerlendirme, tanılama ve canlı izleme kodları:

- `on_isleme.py`: Saf NumPy ile 2048 örneklik ham titreşim penceresinden 3 kanallı 64×64 STFT spektrogram üretimi.
- `cikarim.py`: ONNX Runtime (`TIDLExecutionProvider` / `CPUExecutionProvider`) tabanlı `TitresimSiniflandirici` sınıfı.
- `degerlendir.py`: `degerlendir.sh` tarafından çağrılan, `test-seti/` üzerinde Macro-F1, doğruluk, FPS ve gecikme ölçüp `sonuc.json` üreten betik.
- `imu_okuyucu.py`: Kart üstü ICM-20948 (`/dev/spidev0.3`) saf Python SPI okuyucu ve kart üstü `GREEN`/`RED` LED kontrolü.
- `canli_panel.py`: Sıfır dış bağımlılıklı, internetsiz yerel web arayüzü ve canlı CLI izleme uygulaması.
- `ortam_kontrol.py`: Kartta TIDL, ICM-20948 IMU, I2C, kamera ve LED erişimini tek komutla raporlayan tanılama aracı.
- `test_bakimli.py`: Ön işleme, model/artifact bütünlüğü, çıkarım, `sonuc.json` ve canlı panel birim testleri.
