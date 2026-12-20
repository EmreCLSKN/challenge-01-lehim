# Eğitim karelerini saymadan önce veri bölümleri arasında sızıntı denetimi

`audit(rows)` işlevine ortak biçime getirilmiş üst verileri verin. Her özgün kayıt için veri bölümü, değişmeyen kaynak anahtarı, bağımlılık grubu ve açık bir kabul işareti gerekir. İncelemeler ve düzeltmeler kare sayısını artırmaz. Geçerliliğini yitirmiş kayıtları denetimden önce ayıklayın. İlişkili kaynaklar farklı anahtarlar taşısa bile birden fazla veri bölümüne dağılıyorsa denetim kabulü durdurur.

MED-SCOPE-18 denetiminde 198 özgün kayda ek olarak 42 yeni kaynak ve toplam 2.484 kutu sayıldı. O aşamada hiçbir kare tam kabul koşullarını karşılamıyordu. Yalnız pozitif kutularla yapılan göreve özgü eğitimde ayrı ölçütler kullanılır. Bu araç kullanım hakkı vermez ve kayıtlarda ilişkisi belirtilmeyen çok benzer görüntüleri saptayamaz.

## Yöntemi doğrulama

Komutu deponun kök dizininde Python 3.10 veya daha yeni bir sürümle çalıştırın. Standart kütüphane yeterlidir. Testler sentetik girdiler kullanır. Yukarıdaki deney ölçümleri test girdilerinden ayrı kaydedilmiştir.

```sh
python3 -B -m unittest discover -s takimlar/izge/tools/split_audit -v
```

Araç MIT lisanslıdır. Veri veya model dosyası içermez.
