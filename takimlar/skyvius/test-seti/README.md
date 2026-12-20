# test-seti/

Jüri Heyeti'nin modeli test etmesi için test verisi (şartname md. 5), nesne tespiti biçiminde:

- `goruntuler/`: 325 görüntü (640×640 JPEG)
- `etiketler/`: her görüntü için YOLO biçiminde etiket (`sinif x_merkez y_merkez genislik yukseklik`, normalize); toplam 329 drone kutusu
- `siniflar.txt`: tek sınıf, `drone`

Görüntüler Seraphim veri setinin resmî test bölümündendir; eğitimde ve doğrulamada kullanılmamıştır, eğitim verisiyle ad ve md5 çakışması olmadığı kontrol edilmiştir. Hepsi tek tek incelenmiştir: tanınabilir yüz (şartname md. 8) ve stok fotoğraf filigranı yoktur. Bu setteki sonuçlar ana README'nin "Sonuçlar" bölümündedir; ölçmek için repo kök dizininden `sudo python3 olcum/calistir.py --takim skyvius`.

Kaynak ve lisans: [Seraphim Drone Detection Dataset](https://huggingface.co/datasets/lgrzybowski/seraphim-drone-detection-dataset), Łukasz Grzybowski (Seraphim Defence Systems), 2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Veri setinin bir alt kümesi kullanılmıştır.
