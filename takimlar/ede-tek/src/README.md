# src/

Kart üzerinde çalışan çıkarım ve değerlendirme kodu. Yalnızca numpy, Pillow ve Edge AI paketindeki
onnxruntime (TIDL sağlayıcısı) kullanılır; kurulumdan sonra internet gerekmez.

| Dosya | İçerik |
|---|---|
| `cikarim.py` | `AnomaliModeli`: model.onnx + derlenmiş TIDL dosyalarıyla oturum açar; ön işleme, 56x56 → 256x256 anomali haritası ve görüntü skoru. Model klasöründe `on_isleme.json` varsa (ör. `model_hcsr04/`) oradaki ön işlemeyi uygular |
| `on_isleme.py` | Görüntüyü 256x256'ya küçültme; isteğe bağlı küçültme öncesi Gauss yumuşatması (HC-SR04 sensör ızgarasındaki hare desenine karşı). Veri hazırlamada da aynı fonksiyon kullanılır |
| `degerlendir.py` | `test-seti/` üzerinde görüntü/piksel AUROC, FPS ve gecikme ölçer; `sonuc.json` ve `tahminler.csv` yazar |
| `metrik.py` | AUROC (Mann-Whitney U), yalnız numpy |
| `canli.py` | Canlı demo: kamera (CSI IMX219 / USB), ağ akışı (ör. telefonda IP Webcam, `http://<ip>:8080/video`) ya da dosya → anomali haritası, hata konturu, SAĞLAM/HATALI kararı; tarayıcıdan MJPEG ile izlenir. Kartta referans ortamdaki OpenCV (GStreamer'lı) kullanılır |

Ağın gövdesi (54 düğüm) C7x/MMA hızlandırıcısında, skor katmanları (5 düğüm) Arm CPU'da çalışır;
ayrıntı ana README'nin "Model" başlığında.
