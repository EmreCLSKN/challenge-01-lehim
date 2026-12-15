# Tek kare işleme

1. `yolox.py` BGR görüntüyü en-boy oranını koruyarak RGB 640×640 alana sol üstten yerleştirir. Dolgu 114. COCO sınıfı 19, en az 0,40 skor ve 0,65 IoU ile tek sınıflı bastırma uygulanır.
2. `merkez.py` gri 384×192 girdiden üretilen 24×48 ızgaranın yerel maksimumlarını çözer. Skor eşiği 0,35.
3. `a0.py` önce YOLOX kutularını tutar. Bir merkez kutusu, bütün YOLOX kutularıyla IoU değeri 0,50’nin altındaysa eklenir. Kutular sol, üst, sağ, alt sırasındadır.
4. `yama.py` kırpımı oranını koruyarak 80×80 alana ortalar. Dolgu 127. Girdi tek kanallı float32 ve normalleştirme işlemi (piksel − 127,5) / 127,5.
5. `durus.py` iki logiti olasılığa çevirir. Sıra ayakta ve yatıyor. `degerlendir.py` ayrı jüri alt görevini çalıştırır.

Sabit şekiller, yanlış sınıf, boş tespit, tekrar bastırma, geçersiz kutu ve dengesiz sınıf örnekleri ağırlıksız testlerde kapsanır.
