# Bağımsız araç tespiti test seti

[Open Images](https://storage.googleapis.com/openimages/web/download_v7.html) doğrulama bölümünden, VD02’nin VisDrone eğitim/kalibrasyon verisi ve Marek demo klibi dışında kalan **8 görüntü, 12 kutu**. Bu küçük sabit set kartta tekrarlanabilir tespit kontrolü içindir; geniş drone genellemesi veya takip doğruluğu ölçümü değildir. Görseller çıkarım sonuçlarına bakılmadan seçildi. Yakın, kısmi kesilmiş, farklı yön ve uzaklıkta örnekler bulunuyor. Open Images sınıf tanımları (ör. pickup → Truck) VisDrone ile birebir aynı olmayabilir; küçük sınıf örnekleri nedeniyle AP oynaktır.

## Veri biçimi
- `goruntuler/<id>.jpg` ve `etiketler/<id>.json` birebir eşleşir.
- Sınıflar: 0 otomobil/Car (4), 1 van/Van (1), 2 kamyon/Truck (6), 3 otobüs/Bus (1).
- Google’ın [validation bbox](https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv) dosyasındaki insan çizimi `xclick` kutular kullanıldı. Normalize koordinatlar görüntünün özgün boyutuna göre piksel XYXY’ye çevrildi. Model tahminlerinden etiket üretilmedi.
- Sonuç, testte yer alan sınıfların VOC all-point AP@IoU 0,50 ortalamasıdır. Model ve veri dosyaları yereldir; koşu sırasında indirme yapılmaz.

## Kaynaklar ve lisans
- Görüntüler: [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Fotoğrafçı, eser adı, özgün Flickr sayfası ve dosya özeti her görüntü için [kaynaklar.csv](kaynaklar.csv) içinde; özgün sayfalardaki lisans seçildiği tarihte kontrol edildi. JPEG ek üstverisi (EXIF/GPS dahil) çıkarıldı, piksel değerleri değişmedi. Okunabilir plaka veya tanınabilir kişi gördüğümüz adayları dahil etmedik.
- Kutular: Google LLC, Open Images, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); değişiklikler yalnız sınıf eşleme ve koordinat dönüşümüdür. Bu üçüncü taraf görüntü ve etiketler proje kodunun MIT lisansına dahil değildir.
