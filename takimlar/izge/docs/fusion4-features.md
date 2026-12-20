# Sabit kameralarda Fusion4 ile ölçek ve özellik öğrenimi

<a id="fusion4-on-fixed-cameras--scale-and-feature-learning"></a>

<a id="why-test-two-alternatives"></a>

## İki değişikliği neden ayrı sınadık?

Fusion4, merkezleri dört piksel aralıklı bir ızgarada tahmin eder. E32’de arka plan kaybının ağırlığı 0,25’tir. LR48 adı, 0,00048 olan başlangıç öğrenme oranından gelir. Bu karşılaştırmadaki üç eğitim de 32 dönem sürdü.

32 dönemlik E32 deneyinde duyarlılık artarken eşleşmeyen tahmin sayısı da 14 artmıştı. Ölçek aralığının ve özellik katmanlarının öğrenme hızının bu sonuca etkisini ayrı ayrı araştırdık. Her eğitimde aynı başlangıç kaydını kullandık ve iki seçeneği de E32 ile karşılaştırdık.

- **S10** ile temel ölçek aralığını 0,73–1,39’dan 0,90–1,10’a daralttık. Bu sayede daha az kırpma ve kenar dolgusu gerekti ancak ölçek çeşitliliği azaldı. Eşleşme sayısı 172, eşleşmeyen tahmin sayısı ise 174 arttı. Eğitimdeki on kamera grubunun dokuzunda kesinlik düştüğü için bu değişiklikten vazgeçtik.
- **LR48** ile E32’nin özgün ölçek aralığına döndük. Önceki modelden devralınan özellik katmanlarının başlangıç öğrenme oranını 0,00012’den 0,00048’e çıkardık. Tahmin başlığının öğrenme oranı 0,0018’de kaldı. Bu katmanların daha hızlı uyum sağlamasının kutu konumlarını iyileştirip karışıklığı azaltıp azaltmayacağını sınadık.

<a id="comparison-rule"></a>

## Karşılaştırma ölçütleri

Üç deneyde mimari, 512 × 288 piksellik gri tonlu girdi, rastgelelik tohumu, yığın boyutu, eğitim kareleri ve kosinüs eğrisine göre ayarlanan öğrenme oranının takvimi aynıydı. Son eğitim dönemi olan 32. dönemin kaydını kullanacağımızı baştan belirledik. Her deneyde 939 kare ve otomatik üretilmiş 5.198 eğitim referansı kullandık. Bunların 189’u kare alanının %1’inden azını kaplayan küçük kutulardı.

Skor eşiği 0,35 iken her tahmin, daha önce kullanılmamış bir referansla IoU ≥ 0,50 koşulunda eşleşebilir. Kalan tahminlerden belirsiz bölgelerle IoU ≥ 0,50 düzeyinde örtüşenleri dışarıda bıraktık. Kesinliği hesaplarken eşleşme sayısını eşleşen ve eşleşmeyen tahminlerin toplamına böldük. Genel duyarlılık ve küçük kutu duyarlılığı için ilgili gruptaki referans sayısını payda olarak kullandık.

Sonraki eğitimlerde esas alacağımız adayın kesinliği 2.684 / 4.200 oranını aşmalıydı. Toplamda en az 2.684, küçük kutularda en az 91 eşleşme gerekiyordu. İkincil hedefimiz eşleşmeyen tahminleri 1.516’nın altına indirmekti. Doğrulama betiği yuvarlamadan önce tam sayılarla karşılaştırma yapar.

<a id="results"></a>

## Sonuçlar

| Deney | Eşleşen | Eşleşmeyen | Dışarıda bırakılan | Kesinlik | Duyarlılık | Küçük kutu eşleşmeleri | Küçük kutularda duyarlılık |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E32 | 2,684 | 1,516 | 1,464 | 63.90% | 51.64% | 91 | 48.15% |
| S10 | 2,856 | 1,690 | 1,588 | 62.82% | 54.94% | 94 | 49.74% |
| LR48 | 3,025 | 1,624 | 1,755 | 65.07% | 58.20% | 113 | 59.79% |

<a id="paired-matches-against-e32"></a>

### Aynı referans kutularda E32 ile karşılaştırma

Yalnızca adayın eşleştirdiği referansları kazanım, yalnızca E32’nin eşleştirdiklerini kayıp saydık. Aynı hayvan birden fazla karede görünebilir.

| Deney | Kapsam | Korunan | Kazanılan | Kaybedilen | İkisi de kaçırdı |
| --- | --- | ---: | ---: | ---: | ---: |
| S10 | Tüm kutular | 2,538 | 318 | 146 | 2,196 |
| S10 | Küçük kutular | 85 | 9 | 6 | 89 |
| LR48 | Tüm kutular | 2,483 | 542 | 201 | 1,972 |
| LR48 | Küçük kutular | 85 | 28 | 6 | 70 |

<a id="training-camera-groups"></a>

### Eğitimdeki kamera grupları

Tablo, her ölçütün E32’ye göre kaç kamera grubunda arttığını, azaldığını veya aynı kaldığını gösteriyor. Küçük referans kutusu bulunmayan gruplarda küçük kutu duyarlılığı tanımsızdır. Kamera gruplarının tamamı eğitim verisine dahildir.

| Deney | Ölçüt | Arttı | Azaldı | Değişmedi | Tanımsız |
| --- | --- | ---: | ---: | ---: | ---: |
| S10 | Kesinlik | 1 | 9 | 0 | 0 |
| S10 | Duyarlılık | 8 | 2 | 0 | 0 |
| S10 | Küçük kutularda duyarlılık | 3 | 2 | 2 | 3 |
| S10 | Eşleşmeyen tahmin sayısı | 9 | 1 | 0 | 0 |
| LR48 | Kesinlik | 6 | 4 | 0 | 0 |
| LR48 | Duyarlılık | 9 | 0 | 1 | 0 |
| LR48 | Küçük kutularda duyarlılık | 5 | 0 | 2 | 3 |
| LR48 | Eşleşmeyen tahmin sayısı | 8 | 2 | 0 | 0 |

<a id="decision"></a>

## Karar

**Sonraki eğitimleri LR48 ile karşılaştıracağız.** LR48 üç ana koşulu da sağladı. Eşleşme sayısı dokuz kamera grubunda arttı, birinde değişmedi. Kesinlik altı grupta arttı, dördünde düştü. Küçük kutularda altı eşleşme kaybedilirken 28 yeni eşleşme sağlandı. Net artış 22 oldu.

İkincil hedefe ulaşamadık. Eşleşmeyen tahmin sayısı 108 arttı. En yüksek referans IoU değeri 0,25’in altında kalan tahminlerde net artış 107 idi. IoU değeri 0,25 ve üzerinde, 0,50’nin altında kalan tahminlerin sayısı bir azaldı. Önceden eşleşmiş bir referansla IoU ≥ 0,50 düzeyinde örtüşen yinelenen tahminlerin sayısı iki arttı. Eşleşmeler, eşleşmeyen tahminlerden daha hızlı arttığı için kesinlik yükseldi.

<a id="limitations-and-next-test"></a>

## Sınırlar ve sonraki deney

Bu karşılaştırma tek bir rastgelelik tohumuyla eğitim kümesinin kendi otomatik etiketleri üzerinde yapıldı. Öğretmen modelin kaçırdığı hayvanlar eşleşmeyen tahmin sayısını artırabilir. Saha doğruluğu, riskli olayların tespiti ve O1’de işlem süresi için bu deneyden bağımsız bir sonuç çıkarılamaz. Üretim modeli değişmedi.

Öğrenme oranının etkisinin başka eğitimlerde de sürüp sürmediğini anlamak için E32 ile LR48’i farklı bir rastgelelik tohumuyla yeniden karşılaştıracağız. Düşük örtüşmeli tahminleri ve kesinliğin düştüğü dört kamera grubunu izleyeceğiz. Sahada kullanımdan önce bağımsız doğruluk ölçümleri ve O1 üzerinde uçtan uca bir deneme gerekiyor.

Oranları ve kararı [toplu deney kayıtlarından](fusion4-features/evidence.json) yeniden üretmek için depo kökünde `python3 -B takimlar/izge/docs/fusion4-features/verify.py` komutunu çalıştırın. Kamera gruplarındaki değişimin yönü her grup için ayrıca kaydedildi. Yalnızca genel toplamlara bakarak bu yönler belirlenemez.
