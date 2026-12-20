# SUBÜ ASTO Flymind

Flymind, çift kamera görüntülerinden su şişesini tespit eder ve kameraya uzaklığını tahmin eder.

## Problem ve kullanım senaryosu

Sınırlı işlem gücüne sahip cihazlarda nesne tespiti ve mesafe tahmini için meyve sineğinin görme devrelerinden esinlenen iki küçük sinir ağını araştırıyoruz.

## Donanım düzeneği

Hedef platform T3 Gemstone O1. İki kamera aynı sahneyi farklı açılardan görüntüler.

## Kurulum ve çalıştırma

Bu ilk sürüm proje özeti ve demo bağlantısını içerir. Çalıştırma kodu, modeller ve test seti henüz bu klasöre eklenmedi.

## Model

- FlyBottleConnectomeNet, 79.803 parametreyle su şişesinin görüntüdeki konumunu belirler.
- FlyStereoDepthV3, 4.361 parametreyle stereo görüntülerden mesafe tahmini yapar.

## Sonuçlar

Geliştirme bilgisayarındaki ön testlerde tespit kutusunun etiketle örtüşmesini ölçen IoU değeri 0,704 oldu. Mesafe hatasını fiziksel birimle ifade etmek için ortalama mutlak hatayı kullandık. 0,55–6,5 m aralığındaki sentetik verilerde hata 5,9 cm oldu. Ayrı tutulan 50 gerçek karede StereoSGBM referansına göre ortalama mutlak fark 1,42 m oldu.

## Demo videosu

[SUBÜ ASTO Flymind demosunu YouTube’da izle](https://youtu.be/oFnM-DzEzNg)

## Bu yarışmadaki katkı

Su şişesi tespiti ve stereo mesafe tahmini için göreve özel iki ağ geliştirdik.

## Kullanılan yapay zekâ araçları

README metninin hazırlanmasında ChatGPT kullanıldı.

## Takım ve lisans

SUBÜ ASTO Flymind
