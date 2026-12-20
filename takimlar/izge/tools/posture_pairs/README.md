# Duruş kararlarında kalıcı farkları eğitim sırasının etkisinden ayırma

`compare(baseline, x1, y1, x2, y2)` işlevine aynı kırpım kimliklerini anahtar olarak kullanan beş sözlük verin. Her sözlük bir kimliği ikili bir kararla eşleştirir. Parametre adlarının sonundaki rakamlar iki ayrı eğitim sırasını gösterir. Farkın kalıcı sayılması için adayların dört kararının da B0 kararından farklı olması gerekir.

BARN-PERSIST-17 deneyinde 3.147 eğitim kırpımı kullanıldı. B0, RegNetX ve RegNetY modelleri ilk sırada 1.975, ikinci sırada 1.972 kırpımda aynı karara varamadı. Her iki adayın her iki sırada da B0’dan farklı karar verdiği 1.952 kırpım vardı. Eğitim verisi üzerindeki bu kontrol, modelleri saha doğruluğuna göre sıralamaya yetmez. Bağımsız etiketler sağlanana kadar B0 korunmalı.

## Yöntemi doğrulama

Komutu deponun kök dizininde Python 3.10 veya daha yeni bir sürümle çalıştırın. Standart kütüphane yeterlidir. Testler sentetik girdiler kullanır. Yukarıdaki deney ölçümleri test girdilerinden ayrı kaydedilmiştir.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/posture_pairs -v
```

Araç MIT lisanslıdır. Veri veya model dosyası içermez.
