# Kamera ve sınıf gruplarında öğretmen ağırlıklarını sınırlama

`weights(rows)` işlevine sırasıyla kamera grubu, eğitim etiketi ve o etiketin katlama dışı olasılığını içeren üçlüler verin. Bu olasılık hesaplanırken öğretmen modelin eğitiminde hedef örneğin bağımlılık grubu yer almamalıdır. İşlevi çağıran taraf veri katlarının birbirinden ayrıldığını doğrulamalıdır. Ağırlık çarpanı, örneğin olasılığı ile ilgili kamera ve etiket grubunun ortalaması arasındaki farkın yarısına bir eklenerek bulunur.

MN3S-GW-E4-01 deneyinde 24 kamera ve etiket grubu kullanıldı. Katsayıların toplamını korumak, grupların gradyana eşit katkıda bulunacağını garanti etmez. Zor ama doğru etiketlenmiş örneklerin etkisi azalabilir. Öğretmenin verdiği olasılık insan değerlendirmesinin yerini tutmaz.

## Yöntemi doğrulama

Komutu deponun kök dizininde Python 3.10 veya daha yeni bir sürümle çalıştırın. Standart kütüphane yeterlidir. Testler sentetik girdiler kullanır. Yukarıdaki deney ölçümleri test girdilerinden ayrı kaydedilmiştir.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/teacher_support -v
```

Araç MIT lisanslıdır. Veri veya model dosyası içermez.
