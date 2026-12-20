# Conv4 duruş sınıflandırıcısının eğitimi

Conv4, bir hayvanın görüntüsünden ayakta mı yoksa yatıyor mu olduğunu tahmin eder. Jürinin çalıştırdığı `durus.onnx` bu modelin dışa aktarılmış sürümüdür.

## Veri kaynağı ve ayrım

Nilmini Pusweli, *Dataset for “A Computer Vision - based system for dairy cow behaviour monitoring in a barn environment”*, Zenodo, DOI `10.5281/zenodo.20426189`. Creative Commons Attribution 4.0 International (CC BY 4.0).

Kayıt oturumlarını gruplara ayırdık ve birbirine çok benzeyen tekrarları eledik. Her grup yalnızca bir kümede yer alır. Yayıncının işaretlediği kutuları kırptık ve duruş etiketlerini kullandık. Her bir etiketi bir insanın ayrıca doğrulayıp doğrulamadığı bilinmiyor.

| Küme | Oturum grubu | Ayakta | Yatıyor | Toplam kırpım |
|---|---:|---:|---:|---:|
| Eğitim | 7 | 1.344 | 941 | 2.285 |
| Doğrulama | 2 | 131 | 268 | 399 |
| Ayrılmış test havuzu | 2 | 530 | 449 | 979 |

Jüri testi, son satırdaki 979 kırpımın puanlamadan önce seçilen 500'ünü kullanır. Bu sayılar görüntü kırpımlarını ifade eder. Aynı hayvan birden çok karede görülebilir.

## Eğitim ve model seçimi

Dört evrişim katmanı, ortalama havuzlama ve doğrusal çıkış katmanından oluşan ağ 26.366 parametre içerir. 80 × 80 piksellik gri tonlu görüntülerle, 17 tohum değeri ve 64 örneklik gruplar kullanarak sekiz dönem eğitim yaptık. AdamW için öğrenme oranı 0,002, ağırlık azalması 0,0005 idi.

Her dönemin sonunda doğrulama kümesinde iki sınıfın duyarlılıklarını eşit ağırlıkla ortaladık. En yüksek dengeli doğruluğu dördüncü dönemde elde ettik. Bu aşamada model 131 ayakta örneğin 129'unu, 268 yatan örneğin 234'ünü doğru sınıflandırdı. Böylece doğrulama puanı `(129/131 + 234/268) / 2` hesabıyla %92,893 oldu. Jüri puanı ayrı test kümesinde hesaplanır.

PyTorch 2.7.1 ve MPS ile kaydedilen sekiz dönemin toplam süresi 18,619 saniyedir. Bu ölçüm her dönemin eğitim ve doğrulama adımlarını kapsar. Ağırlıkların dosyaya yazılması ve ONNX biçimine aktarılması ölçümün dışındadır.

Dördüncü dönemin ağırlıklarını ONNX opset 13 biçimine aktardık. Depoda eğitim verisi ve eğitim ortamı bulunmaz.

## Sekiz dönemde model seçimi

Her nokta bir dönemin sonunu gösterir. Aynı 399 doğrulama örneğini her dönemin sonunda kullandık. Jüri testindeki 500 örnek bu seçimde yer almadı.

```mermaid
xychart-beta
    title "Eğitim kaybı"
    x-axis "Dönem" [1, 2, 3, 4, 5, 6, 7, 8]
    y-axis "Kayıp" 0 --> 0.60
    line [0.52375, 0.38612, 0.30062, 0.24907, 0.21569, 0.19924, 0.19913, 0.16877]
```

*Eğitim kaybı 0,52375’ten 0,16877’ye indi. Bu sayı, modelin eğitim örneklerine ne kadar iyi uyduğunu gösterir.*

```mermaid
xychart-beta
    title "Doğrulamada dengeli doğruluk"
    x-axis "Dönem" [1, 2, 3, 4, 5, 6, 7, 8]
    y-axis "Dengeli doğruluk (%)" 60 --> 100
    line [75.236, 65.657, 87.422, 92.893, 89.347, 87.430, 83.240, 90.119]
```

*İkinci dönemde kayıp azalırken doğrulama puanı %65,657’ye düştü. Dördüncü dönemde %92,893 ile en yüksek puana ulaştık. Son dönemin puanı %90,119 oldu.*

| Dönem | Eğitim kaybı | Doğrulamada dengeli doğruluk | Eğitim ve doğrulama süresi (sn) |
|---:|---:|---:|---:|
| 1 | 0,52375 | %75,236 | 10,218 |
| 2 | 0,38612 | %65,657 | 0,862 |
| 3 | 0,30062 | %87,422 | 1,966 |
| 4 | 0,24907 | %92,893 | 0,982 |
| 5 | 0,21569 | %89,347 | 0,957 |
| 6 | 0,19924 | %87,430 | 0,951 |
| 7 | 0,19913 | %83,240 | 1,327 |
| 8 | 0,16877 | %90,119 | 1,356 |
