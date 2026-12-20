# Fusion4 LR48 için eğitim süresi

<a id="fusion4-lr48-training-duration"></a>

**Bir sonraki eğitim karşılaştırmasında 48 dönem kullanacağız.** Daha uzun eğitimle eşleşme sayısı toplamda 326 arttı. Küçük kutularda net kazanım on eşleşmeydi. Eşleşmeyen tahminleri azaltma hedefi açık kaldı.

<a id="controlled-change"></a>

## Hangi ayarları değiştirdik?

LR48 adı, önceki modelden devralınan özellik katmanlarının 0,00048 olan başlangıç öğrenme oranını ifade eder. İki eğitimi de aynı Merkez512 kaydından başlattık. Eğitim süresini ve öğrenme oranının kosinüs eğrisini izlediği süreyi birlikte 32 dönemden 48 döneme çıkardık. Her iki eğitimde son dönem kaydını kullanacağımızı baştan belirledik. Rastgelelik tohumunu 1813, yığın boyutunu 16, tahmin başlığının öğrenme oranını 0,0018 olarak sabitledik. Veri artırma, kayıp fonksiyonu ve model mimarisi aynı kaldı.

Her iki eğitimde de 939 kare ve otomatik üretilmiş 5.198 referans kutu kullandık. Kutuların 189’u kare alanının %1’inden azını kaplıyordu. Skoru en az 0,35 olan tahminleri sırayla ele aldık. Her tahmini daha önce kullanılmamış bir referansla IoU ≥ 0,50 koşulunda eşleştirdik. Kalan tahminlerden belirsiz bölgelerle IoU ≥ 0,50 düzeyinde örtüşenleri dışarıda bıraktık. Kesinliği hesaplarken eşleşme sayısını eşleşen ve eşleşmeyen tahminlerin toplamına, duyarlılığı hesaplarken de ilgili referans sayısına böldük.

<a id="results"></a>

## Sonuçlar

| Dönem | Eşleşen | Eşleşmeyen | Dışarıda bırakılan | Kesinlik | Duyarlılık | Küçük kutu eşleşmeleri | Küçük kutularda duyarlılık |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 3,025 | 1,624 | 1,755 | 65.07% | 58.20% | 113 | 59.79% |
| 48 | 3,351 | 1,745 | 1,979 | 65.76% | 64.47% | 123 | 65.08% |

48 dönemlik eğitimde kesinlik 3.025 / 4.649 eşiğini aştı. Toplamda en az 3.025, küçük kutularda en az 113 eşleşme koşulu da sağlandı. 32 dönemlik eğitimde eşleşen referansların 2.881’i yeniden eşleşti, 144’ü kaybedildi. Daha uzun eğitim 470 yeni eşleşme getirdi. Küçük kutularda 104 eşleşme korundu, dokuzu kaybedildi ve 19 yeni eşleşme sağlandı.

Eğitimdeki on kamera grubunun tümünde eşleşme sayısı arttı. Kesinlik yedi grupta yükseldi, üçünde düştü. Küçük kutu bulunan yedi grubun dördünde bu kutulara ilişkin duyarlılık arttı, birinde düştü ve ikisinde değişmedi. Özellik katmanlarının başlangıç öğrenme oranını 0,00012’den (E32) 0,00048’e (LR48) yükselttiğimiz önceki deneyde dört grubun kesinliği düşmüştü. Daha uzun eğitimle bu dört grubun ikisinde kesinlik yükseldi. Bir grup E32 düzeyine ulaştı veya bu düzeyi aştı.

Eşleşmeyen tahminlerin sayısı 121 arttı. Herhangi bir referansla en yüksek IoU değeri 0,25’in altında kalan tahminler 125 arttı. En yüksek IoU değeri 0,25 ve üzerinde, 0,50’nin altında kalan tahminlerin sayısı yedi arttı. Önceden eşleşmiş bir kutuyla en az 0,50 düzeyinde örtüşen yinelenen tahminler 11 azaldı.

<a id="limits-and-next-test"></a>

## Sınırlar ve sonraki deney

Bu karşılaştırma, tek bir rastgelelik tohumuyla otomatik eğitim etiketlerine uyumu ölçüyor. Aynı sahnelerin tekrarı, eksik etiketler ve aşırı öğrenme sonuçların yorumunu sınırlıyor. Eşleşmeyen bir tahmin tek başına yanlış alarm kanıtı sayılmaz. Bu deney bağımsız doğruluğu, acil durum tespit başarısını veya O1 performansını ölçmüyor.

İki eğitim süresini ikinci bir rastgelelik tohumuyla yeniden karşılaştıracağız. Düşük örtüşmeli tahminleri ve kesinliği hâlâ önceki düzeyin altında kalan kamera gruplarını inceleyeceğiz. Sahada kullanımdan önce bağımsız doğruluk testleri ve O1 üzerinde uçtan uca hız ölçümü gerekiyor.

Tabloyu ve seçim kararını [toplu deney kayıtlarından](fusion4-duration/evidence.json) yeniden üretmek için depo kökünde `python3 -B takimlar/izge/docs/fusion4-duration/verify.py` komutunu çalıştırın. Kamera gruplarındaki değişim yönleri ve aynı referans üzerinden karşılaştırılan eşleşmeler ayrı ayrı kaydedildi. Bunlar yalnızca genel toplamlardan hesaplanamaz.
