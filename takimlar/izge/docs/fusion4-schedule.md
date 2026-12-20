# Sabit skor eşiğinde Fusion4 kesinliği ve duyarlılığı

<a id="fusion4-precision-and-recall-at-a-fixed-score"></a>

<a id="why-change-the-experiment"></a>

## Arka plan ağırlığını ve eğitim süresini neden sınadık?

Fusion4, merkezleri dört piksel aralıklı bir ızgarada tahmin eder. BG025 ve BG050 adları, arka plan kaybına verilen iki farklı ağırlığı gösterir. E32, BG025’in ağırlığını korur ve eğitim süresini 16 dönemden 32 döneme çıkarır.

İlk Fusion4 deneyinde, arka plan etiketiyle eğitilen hücrelerin ağırlığını 0,25’e ayarladığımızda duyarlılık arttı. Bu ağırlığı iki katına çıkarıp 0,50 yaptığımızda eğitimdeki on kamera grubunun tümünde eşleşme sayısı düştü. BG050 ile eşleşmeyen tahmin sayısı 1.030 azaldı ancak toplam 1.167 eşleşme kaybedildi. Bunların 29’u küçük kutulardı. Bu nedenle ağırlık artışından vazgeçip ilk ağırlıkla daha uzun bir eğitimi denedik.

<a id="protocol"></a>

## Deney düzeni

Tüm eğitimleri aynı model kaydından başlattık. Dedektörün adım uzunluğu dört pikseldi. 512 × 288 piksellik gri tonlu girdiler, rastgelelik tohumu, yığın boyutu, veri artırma, regresyon kaybı ve çıktıların çözümleme yöntemi aynı kaldı. E32’de eğitim süresini ve öğrenme oranının kosinüs eğrisini izlediği süreyi birlikte uzattık. Son dönem kaydını kullanacağımızı baştan belirledik. Mimari ve dışa aktarılan tensörlerin boyutları değişmedi.

939 eğitim karesinde otomatik üretilmiş 5.198 referans kutu vardı. Bunların 189’u kare alanının %1’inden azını kaplıyordu. Skoru en az 0,35 olan tahminleri sırayla daha önce kullanılmamış referanslarla IoU ≥ 0,50 koşulunda eşleştirdik. Kalan tahminlerden belirsiz bölgelerle IoU ≥ 0,50 düzeyinde örtüşenleri dışarıda bıraktık. Kesinliği hesaplarken eşleşme sayısını eşleşen ve eşleşmeyen tahminlerin toplamına, duyarlılığı hesaplarken ise referans sayısına böldük.

Sonraki eğitimlerde BG025’in yerini alacak sürümün kesinliği 2.561 / 4.063 oranını aşmalıydı. Ayrıca toplamda en az 2.561, küçük kutularda en az 81 eşleşme gerekiyordu. Kararı yuvarlama öncesindeki tam sayılarla verdik.

<a id="results"></a>

## Sonuçlar

| Deney | Arka plan ağırlığı | Dönem | Eşleşen | Eşleşmeyen | Kesinlik | Duyarlılık | Küçük kutu eşleşmeleri | Küçük kutularda duyarlılık |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BG025 | 0.25 | 16 | 2,561 | 1,502 | 63.03% | 49.27% | 81 | 42.86% |
| BG050 | 0.50 | 16 | 1,394 | 472 | 74.71% | 26.82% | 52 | 27.51% |
| E32 | 0.25 | 32 | 2,684 | 1,516 | 63.90% | 51.64% | 91 | 48.15% |

<a id="where-predictions-went-unmatched"></a>

### Hangi tahminler eşleşmedi?

Her tahmini referans kutularla ulaştığı en yüksek IoU değerine göre sınıflandırdık. Daha önce eşleşmiş bir kutuyla en az 0,50 düzeyinde örtüşen tahmini yineleme saydık. IoU değeri 0,25 ve üzerinde, 0,50’nin altında kalan tahminler eşleşme eşiğine yakındı. Düşük örtüşme grubunda otomatik etiketlerin atladığı hayvanlar da bulunabilir. Dışarıda bırakılan tahminler kesinlik hesabının paydasına girmez.

| Deney | Yinelenen | Eşiğe yakın | Düşük örtüşme | Dışarıda bırakılan |
| --- | ---: | ---: | ---: | ---: |
| BG025 | 144 | 484 | 874 | 1,376 |
| BG050 | 32 | 153 | 287 | 630 |
| E32 | 126 | 479 | 911 | 1,464 |

<a id="same-reference-boxes-bg025-to-e32"></a>

### Aynı referans kutularda BG025’ten E32’ye geçiş

Yalnız E32’nin eşleştirdiği kutular kazanım, yalnız BG025’in eşleştirdiği kutular kayıp sayıldı. Her kutu tek bir kareye aittir. Bu sayılardan hayvan kimliği çıkarılamaz.

| Kapsam | İkisi de eşleştirdi | Kazanılan | Kaybedilen | İkisi de kaçırdı |
| --- | ---: | ---: | ---: | ---: |
| Tüm kutular | 2,413 | 271 | 148 | 2,366 |
| Küçük kutular | 76 | 15 | 5 | 93 |

E32 ile eşleşme sayısı 9 kamera grubunda arttı ve 1 grupta değişmedi. Düşüş görülen grup sayısı 0 oldu. Tüm gruplar aynı eğitim dağılımından geliyor.

<a id="decision"></a>

## Karar

**Sonraki eğitimleri E32 ile karşılaştıracağız.** E32 üç koşulu da sağladı. Eşleşme sayısı 123, eşleşmeyen tahmin sayısı 14 arttı. Eşleşmeler daha hızlı arttığı için kesinlik yükseldi. E32, daha önce eşleşen beş küçük kutuyu kaybetti ve 15 yeni küçük kutu kazandı. Yinelemeler ve eşiğe yakın tahminler azalırken düşük örtüşmeli tahminlerin 37 artması ayrıca incelenmeli.

Bu sonuçlar, tek bir rastgelelik tohumuyla otomatik eğitim etiketlerine uyumu gösteriyor. Eksik etiketler ve aşırı öğrenme sayımları etkileyebilir. Bağımsız doğruluk, alarm kalitesi ve O1 gecikmesi bu deneyde ölçülmedi. Üretim modeli değişmedi.

İki eğitim süresini başka bir rastgelelik tohumuyla yeniden karşılaştıracağız. Kesinlikle birlikte eşleşmeyen tahminlerin toplam sayısını da izleyeceğiz. Model değişikliği öncesinde bağımsız doğruluk kontrolleri ve O1 üzerinde uçtan uca ölçüm gerekiyor.

[Toplu sayımları](fusion4-schedule/evidence.json) kontrol etmek, yüzdeleri yeniden hesaplamak ve kararı doğrulamak için depo kökünde `python3 -B takimlar/izge/docs/fusion4-schedule/verify.py` komutunu çalıştırın. Betik yalnızca toplu verilerle çalışır.
