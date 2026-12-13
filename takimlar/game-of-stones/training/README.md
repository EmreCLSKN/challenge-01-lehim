# training/

Eğitim, kalibrasyon ve dönüştürme betikleri. Eğitim verisi buraya konmaz. Eğitimin yapıldığı ortam ana README'nin "Model" başlığında yazılır.

## bolme.py: nesne-grubu bölme

Fotoğraf dosya adları nesne kimliğiyle başlar (ör. `pet-0123_a.jpg`, `pet-0123_b.jpg` aynı nesnedir; kimlik ilk `_` öncesidir). Aynı nesnenin tüm fotoğrafları aynı bölmeye (train/val/test) gider; test setine sızıntı olmaz. Bölmeler arası yakın-kopya denetimi dHash (ya da aHash) ile yapılır.

```bash
# kuru çalıştırma: yalnızca rapor (bolme_raporu.json)
python3 training/bolme.py ham-foto/ --oran 0.7 0.15 0.15 --tohum 42

# dosyaları kopyala (sınıf alt klasörleri korunur)
python3 training/bolme.py ham-foto/ --kopyala --cikti bolunmus/

# Hamming eşiği ve özet fonksiyonu
python3 training/bolme.py ham-foto/ --hash ahash --hamming 5
```

Çıkış kodu: 0 temiz, 1 bölmeler arasında yakın-kopya bulundu (rapora bakın, ilgili nesneleri gözle inceleyip silin/birleştirin), 2 hatalı kullanım.

## TODO

- Eğitim betiği (MobileNetV2, 4 sınıf, ışık kutusu verisi)
- ONNX dışa aktarma ve TIDL int8 PTQ derlemesi (`model/artifacts/`)
- Sıcaklık ölçekleme (T) ve enerji eşiği kalibrasyonu, sonucu `model/esik.json`'a yaz
