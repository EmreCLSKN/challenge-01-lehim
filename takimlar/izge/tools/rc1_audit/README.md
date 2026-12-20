# RC1 deney kayıtlarını doğrulama

**Kayıtlı görüntüleri oynatırken D3 kullanılsın.** Öğretmen modelin kısmi referansında iki dedektöre aynı asgari kesinlik koşulu uygulandı. Bu karşılaştırmada WS10, WS9’a göre dört küçük kutu daha buldu. Toplam eşleşme sayısı ise 89, yatan hayvanlardaki eşleşme sayısı 11 azaldı. Bu iki sonuç saha doğruluğunu belirlemeye yetmez. Araç, dedektörü, takip kodunu, maske seçimini veya resmî puanlama girişini değiştirmeden bu farkları denetler.

[20 Aralık kayıt özeti](evidence.json) toplu sayımları, model boyutlarını ve ölçüm özetlerini içerir. [Denetleyici](audit.py) bu sayımlardan türetilen oranları yeniden hesaplar ve toplamların tutarlılığını kontrol eder. Model dosyası, etiketli kutu, görüntü, ham günlük, ağ bağlantısı veya kart gerektirmez.

## Depo kökünden doğrulama

Python 3.10 veya daha yeni bir sürüm kullanın. Standart kütüphane yeterlidir. Görselleri üreten komut yeni bir çıktı dizini oluşturur. Aynı adlı dizin zaten varsa üzerine yazmadan durur.

```sh
python3 -B takimlar/izge/tools/rc1_audit/test_audit.py
python3 -B takimlar/izge/tools/rc1_audit/audit.py
python3 -B takimlar/izge/tools/rc1_audit/audit.py --json
python3 -B takimlar/izge/tools/rc1_audit/audit.py --figures rc1-figures
```

[Beş Türkçe görseli üreten kod](figures.py) mimariyi, kart sürelerini, dedektör karşılaştırmasını, eğitim geçmişini ve maskelerin zamanlamasını gösterir. Denetim, kayıtlardaki yüzdelik değerleri ve ortalama kesinliği (AP) raporlar. Bunları tekil model çıktılarından yeniden hesaplamak için özgün yerel kayıtlar gerekir.

## Hangi ölçümler birlikte yorumlanabilir?

| Girdi ve yöntem | Soru | Sonuç |
|---|---|---|
| 76 kayıtlı kare, yedi klip, her CPU koşusunda aynı sıra | İki sistemin tüm işlem adımları ne kadar sürdü? | P95, D3 için 597,632 ms ve WS5 için 963,362 ms oldu. |
| 482 doğrulama karesi ve öğretmen modelin kısmi referansındaki 2.685 kutu | Dedektör kaç referans kutusunu buldu? | Ortak alt sınırda WS9 için 2.177, WS10 için 2.088 eşleşme elde edildi. |
| Aynı 76 giriş konumundaki kayıtlı maske adayları, sabit izler | Altı bölgeye ayrılan işlem hakkı yeniden dağıtıldığında ne değişti? | 4+2 dağılımı, iki oynatmada da koşulları sağlayan iki saniyelik pencerelerin tümünü korudu. |
| 67 kare (yerel oynatma alt kümesi) | Önbellek tamamlandığında gözlenen her izin dış sınırı var mı? | Yerelde 287 ek hesaplama yapıldı. D3 için 981/981, WS5 için 652/652 gözlemde dış sınır elde edildi. |

Tek iz birçok gözleme katkı verebilir. Kaçırılan bir hayvanın ise hiç izi oluşmayabilir. Tüm gözlemlere dış sınır çizilmesi tespit duyarlılığını, kimlik doğruluğunu veya sınırların IoU değerini ölçmez. Tüm gözlemleri kapsayan bu işlem için kart üzerinde süre ölçülmedi.

## Kartta işlem süreleri

D3, E22 dedektörünü 0,30 eşiğinde kullandı. Karşılaştırmada WS5 dedektörü 0,25 eşiğinde çalıştı. İki koşuda da ONNX Runtime, O1 işlemcisinde dedektör için dört iş parçacığı kullandı. Kare süresine PNG okuma ve doğrulama, tespit, takip, C5W ile duruş sınıflandırması ve en fazla altı SEG18 maskesinin üretimi dahildir. Her izin duruşu o adımda yeniden puanlandı. Oturum açılışı, veri aktarımı ve gösterim bu sürenin dışında tutuldu. Bu ölçümleri, duruşu önbelleğe alan veya kare atlayan eski koşularla birleştirmeyin.

| Ölçüm | D3 | WS5 |
|---|---:|---:|
| Toplam P50 / P95 / en yüksek süre, ms | 541,003 / 597,632 / 609,716 | 923,379 / 963,362 / 983,006 |
| İşlem süresi 500 / 1.000 ms’yi aşan kare sayısı | 62 / 0 | 76 / 0 |
| Dedektör P95, ms | 118,340 | 590,546 |
| Duruş P95, ms | 305,305 | 209,723 |
| Doğrulanmış izlere ait gözlemler | 1.111 | 750 |
| Güven puanı 0,85’in altında kaldığı için duruşu bilinmeyenler | 488 | 366 |
| Maske çağrısı / kabul edilen dış sınır | 414 / 414 | 414 / 414 |
| Çalışan sürecin en yüksek fiziksel bellek kullanımı (RSS), MiB | 84,94 | 140,28 |

Her sıfırlamadan sonraki ilk karede işleme uygun iz yoktu. Kalan 69 karenin her birinde altı hakkın tamamı kullanıldı. Aşama yüzdelikleri toplanamaz. Toplam P95 için karelerin toplam süreleri sıralandı. Sıra numarası sıfırdan başlatılarak `0.95 × (76 − 1)` konumunda ara değerleme yapıldı. Sonuçlar kayıtlı girdiyle yapılan iki ayrı koşuya aittir. 500 ve 1.000 ms karşılaştırma için kullanılan dönemlerdir. Başarı koşulu sayılmazlar ve kameranın kesintisiz çalıştığını göstermezler.

## Doğrulama ve hataların nedenleri

S1’in 2. katında tahminler puana göre sıralanır ve IoU ≥ 0,50 koşuluyla bire bir eşleştirilir. Eşleşmeyen bir tahmin, değerlendirme dışı bir bölgeyle IoU > 0,30 düzeyinde örtüşüyorsa çıkarılır. Geriye kalan eşleşmemiş tahminler karara bağlanmamış sayılır. Kesinlik için kullanılan yaklaşık ölçüt `proxy = matched / (matched + unjudged)` biçiminde hesaplanır. Burada `matched` eşleşen, `unjudged` ise karara bağlanmamış tahminlerin sayısıdır. Bu temkinli hesap her kararsız tahmini maliyet olarak sayar. Referans eksiktir ve hata da içerebilir.

Sabit 0,25 eşiğindeki karşılaştırma ile ortak alt sınır taraması ayrı sonuçlar verir. Taramada eşit puanlar birlikte işlenir. `3644 × matched ≥ 2024 × (matched + unjudged)` koşulunu sağlayan en fazla eşleşme seçilir. Seçim ve raporlama aynı veri katında yapıldığı için bu noktalar hata incelemesinde kullanılır. Bağımsız bir kümedeki başarıyı göstermezler.

| Model | 0,25’te eşleşme | Ortak alt sınırda seçilen eşik | Bu eşikte eşleşme | Küçük / 135 | Yatan / 346 | AP50 |
|---|---:|---:|---:|---:|---:|---:|
| WS5 | 2.024 | 0,249963 | 2.025 | 19 | 251 | 0,62837 |
| WS7 | 2.176 | 0,327787 | 1.994 | 28 | 249 | 0,61531 |
| WS8 | 1.887 | 0,167282 | 2.112 | 42 | 263 | 0,63105 |
| WS9 | 1.904 | 0,147183 | 2.177 | 45 | 253 | 0,65980 |
| WS10 | 1.844 | 0,167120 | 2.088 | 49 | 242 | 0,63917 |

Görüntünün %1’inden azını kaplayan kutular küçük sayılır. Küçük kutular ile yatan hayvanlara ait kutular kesişebilir. WS10, 0,25 eşiğinde 135 küçük kutunun 35’ini eşleştirdi. Kalanlarda 97 düşük puan, iki konum hatası ve bir atama çakışması görüldü. E22 için bu neden ayrımı yoktu. Ölçülmemiş alanlar `null` olarak bırakılır.

Dedektör grafiğindeki her eğri, referansa göre duyarlılık ile yaklaşık kesinliğin birlikte örneklendiği 41 noktadan oluşur. Kare işaretler tam taramadan gelir. Örneklenmiş noktalardan AP’yi yeniden hesaplamayın. Eğitim tablosunda arşivlenen ilk on dönemin her biri için dönem numarası, eğitim ve doğrulama kutu kayıpları ile eğitim yazılımının mAP50 değeri tutulur. Eğitim yazılımı ve bağımsız referans değerlendirmesi farklı ölçüm yöntemleri kullanır.

## Maske seçimi ve kapsama

`4+2` dağılımında önce süreklilik için en çok dört hak ayrılır. Kalan haklar örtüşmeye göre dağıtılır. Kesişim alanının küçük kutunun alanına oranı ≥ 0,40 ise örtüşme yüksek sayılır. Bir gözlemin uygun sayılması için güven puanı ≥ 0,40 olmalı ve örtüşme bu sınırın altında kalmalıdır. İki gözlemi bağlamak için zaman akışı kesintisiz olmalı, iz kimliği aynı kalmalı, IoU ≥ 0,30 olmalı ve en güçlü alternatifle fark ≥ 0,10 olmalıdır. Tam bir pencere, aralarında 0,5 saniyelik dört adım bulunan beş kabul edilmiş gözlem içerir. Komşu pencereler aynı gözlemleri paylaşabilir.

6+0 dağılımında D3 uygun ardışık çiftlerin 72/72’sini, WS5 ise 138/139’unu korudu. 4+2 dağılımında bu sayılar sırasıyla 71 ve 134’e düştü. Buna rağmen D3’teki 18 ve WS5’teki 65 uygun pencerenin tamamı eksiksiz kaldı. Yalnız örtüşmeye öncelik veren 0+6 dağılımında koşulları eksiksiz karşılayan pencere kalmadı. Sonuç seçilen kalite süzgecine bağlıdır. Kalabalık bölgelerde maskelerin başarısız olduğunu göstermez.

Araç kayıtlı seçenekleri karşılaştırır ve çalışan sistemin ayarlarını değiştirmez. Tüm izleri gösteren yerel görünüm, eksik önbellek kayıtlarını Mac üzerinde tamamlar. Tüm izlerin O1 üzerinde işlendiği bir koşunun süresi bu yolla ölçülemez. Bir modeli sonraki aşamaya geçirmeden önce ayrı tutulan bir kümede kaçırılan hayvanların, kimliklerin ve dış sınırların insanlarca incelendiği bir karşılaştırma gerekir.
