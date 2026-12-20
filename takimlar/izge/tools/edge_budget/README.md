# O1 gecikmesi ve aynı örneklerde çıktı uyumu

`summarize(reference, candidate)` işlevine örnek kimliklerini anahtar olarak kullanan iki sözlük verin. Referans sözlüğünde her kimliğin karşısında çıktı imzası bulunur. Aday sözlüğünde ise her değer, geçen süreyi milisaniye cinsinden ve ardından çıktı imzasını içerir. İki koşuda da aynı çözümleme ve eşleştirme yöntemlerini kullanın. Zaman ölçümünü aynı işlem adımlarında başlatıp bitirin. P95 doğrusal ara değerleme ile hesaplanır.

O1-96 deneyinde O1-07 kartının işlemcisinde G5 kümesinden 42 örnek eşleştirildi. A0 ve BLOK4 için 500 ms içinde tamamlanan örnek sayısı ayrı ayrı 0 oldu. BLOK4 çıktılarının 42’si referansla eşleşti. Yalnız merkeze bakan M0, süre hedefini 41 örnekte karşıladı ancak yalnızca 18 çıktıda referansla eşleşti. Toplam kutu sayısı 62’den 36’ya düştü. Bu kısa deney bağımsız doğruluk ölçümü veya DSP üzerinde çalışma kanıtı sağlamıyor. A0 referans olarak korunmalı.

## Yöntemi doğrulama

Komutu deponun kök dizininde Python 3.10 veya daha yeni bir sürümle çalıştırın. Standart kütüphane yeterlidir. Testler sentetik girdiler kullanır. Yukarıdaki deney ölçümleri test girdilerinden ayrı kaydedilmiştir.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/edge_budget -v
```

Araç MIT lisanslıdır. Veri veya model dosyası içermez.
