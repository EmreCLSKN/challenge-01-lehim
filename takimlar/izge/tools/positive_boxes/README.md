# Eksik etiketlerde yalnız pozitif kutuların kaybı

`positive_loss(rows)` işlevine, ataması tamamlanmış bir ızgaradan durum ve dört koordinat hatasını içeren çiftler verin. İşlev, seçili koordinatlar üzerinde beta değeri bir olan Smooth L1 kaybının ortalamasını hesaplar. Etiketsiz ve kapsam dışı hücreler paya da paydaya da katılmaz. Atamadan önce çakışmaları giderin. İşlev nesne varlığı puanını eğitmez ve tek başına bir nesne dedektörü olarak çalışmaz.

MEDIGNORE-17 deneyinde altı sentetik ızgarada yok sayılan hücreler değiştirildiğinde ilk kayıp değeri değişmedi. MEDBOX-18-01 deneyinde omurga ve puan çıkışı sabit tutuldu. Kutu regresyonu 136 kare ve 818 hedefle eğitildi. Eğitim kaybı üç dönemde 0,329986’dan 0,243568’e düştü. Bu ölçümden tespit doğruluğu hesaplanamaz.

## Yöntemi doğrulama

Komutu deponun kök dizininde Python 3.10 veya daha yeni bir sürümle çalıştırın. Standart kütüphane yeterlidir. Testler sentetik girdiler kullanır. Yukarıdaki deney ölçümleri test girdilerinden ayrı kaydedilmiştir.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/positive_boxes -v
```

Araç MIT lisanslıdır. Veri veya model dosyası içermez.
