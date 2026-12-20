# Dedektör seçimi · 18 Aralık 2026

<a id="detector-decision--18-december-2026"></a>

**İlk deneyde geliştirme çalışmalarını Merkez512 ile sürdürmeye karar verdik.** Fusion4 BG025, Merkez512’ye göre öğretmen modelin ürettiği 560 kutuyu daha eşleştirdi. Buna karşılık eşleşmeyen tahmin sayısı 572 arttı. O1 işlem hattını değiştirmeden önce bu artışın nedenini araştırmak gerekiyor.

<a id="what-changed"></a>

## Izgara ve arka plan ağırlığı nasıl değişti?

Merkez512, 8 × 8 piksellik her hücre için bir merkez tahmin eder. Fusion4 yüzeysel ve derin katmanların özelliklerini birleştirir. Aynı hücre alanında dörder piksel aralıkla dört merkez tahmin eder. Daha sık örnekleme, merkezleri aynı hücreye düşen hayvanları ayırmaya yardımcı olabilir. Bununla birlikte arka plana denk gelen tahmin konumlarının sayısı da artar.

İki Fusion4 eğitimini de aynı Merkez512 kaydından başlattık. Eğitim kareleri, rastgelelik tohumu, veri artırma işlemleri ve yığın boyutu aynıydı. Her iki modele de 16 ek eğitim dönemi uyguladık. BG025’te yalnızca arka plan etiketiyle eğitilen hücrelerin sınıflandırma kaybı ağırlığını 1’den 0,25’e düşürdük. Pozitif hücrelerin, değerlendirme dışı bırakılan hücrelerin ve kutu regresyonunun kayıp terimleri sabit kaldı. İki Fusion4 sürümünü karşılaştırarak ağırlık değişikliğinin etkisini ayırabiliyoruz. Merkez512 ile karşılaştırıldığında ek eğitimin etkisi de sonuca yansıyor.

<a id="training-agreement"></a>

## Otomatik eğitim etiketleriyle uyum

Öğretmen modelin 939 eğitim karesinde ürettiği 5.198 kutuyu referans aldık. Bunların 189’u kare alanının %1’inden azını kaplıyor. Üç dedektörü de 0,35 skor eşiğinde, kesişim alanının birleşim alanına oranı (IoU) en az 0,50 olan kutuları bire bir eşleştirerek inceledik. Bastırma işleminden sonra eşleşmeyen ve belirsiz bir bölgeyle IoU ≥ 0,50 düzeyinde örtüşen tahminleri hesap dışında bıraktık. Merkez512 demosunda skor eşiği 0,30 idi.

| Dedektör | Eşleşen | Eşleşmeyen | Kesinlik | Duyarlılık | Küçük kutu eşleşmeleri | Küçük kutularda duyarlılık |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Merkez512 | 2,001 | 930 | 68.27% | 38.50% | 56 | 29.63% |
| Fusion4 | 580 | 116 | 83.33% | 11.16% | 31 | 16.40% |
| Fusion4 BG025 | 2,561 | 1,502 | 63.03% | 49.27% | 81 | 42.86% |

İlk Fusion4 sürümünün kesinliği daha yüksekti ancak referans kutuların çoğunu kaçırdı. BG025, duyarlılığı yükseltti ve Merkez512’ye göre 25 küçük kutuyu daha eşleştirdi.

Doğrulama betiği, BG025 ile Merkez512 arasındaki farkları aşağıdaki özgün ifadelerle denetler.

| Ölçülen değişim | Betiğin aradığı ifade |
| --- | --- |
| Eşleşen öğretmen kutularındaki artış | `560 more teacher boxes` |
| Eşleşmeyen tahminlerdeki artış | `572 more unmatched predictions` |
| Eşleşen küçük kutulardaki artış | `25 additional small matches` |

Otomatik etiketlerde yer almayan gerçek hayvanlar, eşleşmeyen tahminlerin bir bölümünü açıklayabilir. Bu ölçümlerden saha doğruluğu, gerçek alarm sıklığı veya acil durum tespit başarısı çıkarılamaz. Yeni tahmin başlıklarının ikisi için de O1 üzerinde uçtan uca süre ölçümü yok.

<a id="next-decision"></a>

## Sonraki deney

Diğer ayarları sabit tutarak arka plan ağırlığını 0,50 ile sınayacağız. Genel duyarlılık ve küçük kutu duyarlılığı Merkez512’nin üzerinde kalırken kesinliğin Merkez512 düzeyine yaklaşıp yaklaşmadığına bakacağız. Model değişikliği için kameraları eğitim ve değerlendirme kümeleri arasında ayırarak bağımsız ölçüm yapmak ve O1 işlem hattının tamamını bu deneydeki 500 ms P95 hedefine göre sınamak gerekiyor. Bu aşamada üretim modeli değişmedi.

Tablodaki hesapları ve karara dayanak olan farkları [toplu sayımlarla](fusion4-grid/evidence.json) karşılaştırmak için depo kökünde `python3 -B takimlar/izge/docs/fusion4-grid/verify.py` komutunu çalıştırın. Betik yalnızca aritmetiği doğrular. Eğitim verileri ve model dosyaları yerelde kalır.
