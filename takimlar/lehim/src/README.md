# src/

Kart üzerinde çalışan uygulamanın ve çıkarım kodunun kaynak kodu. Çıkarımın tamamı T3-GEM-O1 üzerinde yapılır; kurulumdan sonra uygulama internet bağlantısı olmadan çalışır.

- `degerlendir.py`: `degerlendir.sh`'ın çalıştırdığı değerlendirme betiği (TIDL üzerinde YOLOX, `test-seti/` ile mAP@0.5, FPS, gecikme).
- `idrak/`: canlı İDRAK uygulaması.
  - `engine/`: C++17 motor (`merlin_stereo`).
    - `main.cpp`: GStreamer/TIOVX hattı (ISP, MSC, SDE), sağ görüntü hizalama, kare eşleme ve faz kilidi, öz-hizalama, H.264 akışları.
    - `detector.*`: ONNX Runtime + TIDL ile YOLOX.
    - `fusion.*`: tespit + derinlik + IMU füzyonu ve 3B izleme.
    - `vo.*`: stereo görsel odometri.
    - `voxel_map.*`: 3B harita.
    - `mavlink_pose.*`: ArduPilot'tan yönelim ve konum.
    - `http_server.*`: `:8090` web sunucusu.
  - `takip/iz.hpp`: Kalman filtresi + Macar algoritması ile çoklu hedef izleyici.
  - `web/`: çevrimdışı arayüz (Three.js yerel kopyası `vendor/` altında).
  - `kalibrasyon/`: hizalama (`hizala.py`, `hiza.yaml`), nominal kalibrasyon ve satranç tahtası kalibrasyon araçları, VPAC LDC tablo üretici.
  - `overlay/`: CSI1 için IMX219 Device Tree overlay'i (kaynak `.dtso` ve derlenmiş `.dtbo`).
  - `test/`: bilinen kaymalı sentetik stereo çifti üreteci (SDE doğrulaması).
  - `run.sh`: başlatma betiği (ayarlar başında).
  - `idrak.service`: systemd birimi.
  - `mediamtx.yml`: akış sunucusu ayarı.
