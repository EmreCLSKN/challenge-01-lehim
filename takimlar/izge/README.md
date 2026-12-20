# İZGE · Gemstone O1 üzerinde sığır duruşu, tespiti ve takibi

İZGE, kalabalık bir ahırda hayvanların konumunu izler ve görünür durumdaki her hayvanın ayakta mı yoksa yatıyor mu olduğunu tahmin eder.

**Jüri bu depodan Conv4 duruş sınıflandırıcısını çalıştırabilir.** Konumu önceden belirlenmiş 500 sığır görüntüsünde iki O1 kartı da **%81,758 dengeli doğruluk** ve **0,8245 makro F1** verdi. [Kurulum ve çalıştırma](#kurulum-ve-çalıştırma) bölümünde bu sonucu yeniden üretmek için gereken adımlar var.

| Ölçülen soru | Girdi ve yöntem | O1 CPU sonucu |
|---|---|---|
| Konumu bilinen hayvanın duruşu doğru bulunuyor mu? | Açık test kümesindeki 500 kırpım, Conv4 | 418 doğru tahmin, %81,758 dengeli doğruluk |
| Kart tam ahır görüntüsünü işleyip takip sonuçlarını ekrana iletebiliyor mu? | Kayıtlı görüntü, D3 yapılandırmasında Student E22 ve C5W | 280 işlenmiş kare, P95 332,74 ms, 499 atlanan kaynak karesi |

İkinci satır [19 Aralık tarihli ayrı bir deneyi](#demo-videosu) özetler. Bu deneyde özel görüntü ve iki ayrı model kullanıldı. Süre tespit ve takibi de kapsar. Kırpımlardan hesaplanan doğruluk, bu işlemlerin başarısını göstermez.

[Sistem adımları](docs/system.md) · [Bir hayvanı dört adımda izleme](docs/system.md#one-track-over-four-steps) · [Jüri puanını doğrulama](docs/system.md#how-to-audit-the-score)

## Problem ve kullanım senaryosu

Yatan bir hayvanı dedektör kaçırırsa sınıflandırıcıya o hayvanın görüntüsü ulaşmaz. Hayvanlar birbirini örttüğünde takip kimlikleri de karışabilir. Bu nedenle izleme ekranında üç bilgiyi ayrı okumak gerekir. Kutu tespiti, numara ardışık gözlemler arasındaki bağlantıyı, duruş etiketi de kutunun içindeki görüntünün sınıfını gösterir. Kayıp iz veya düşük güven, sahnenin bir kişi tarafından incelenmesi için işaret olabilir.

Duruş testinde hata yönü önemlidir. Model, yatan 222 hayvanın 77’sini ayakta, ayakta duran 278 hayvanın 5’ini yatıyor olarak sınıflandırdı. Bu farkı göstermek için sonuçlarda genel puanla birlikte her sınıfın duyarlılığı da verildi.

Çıkarımın kartta çalışması, karar üretmek için görüntünün bir bulut hizmetine gönderilmesi gereğini ortadan kaldırır. Böylece bağlantı yokken de yerel görüntüler işlenebilir.

## Donanım düzeneği

Hedef kart **T3 Gemstone O1 (AM67A)**. Hem çevrimdışı jüri testinde hem kayıtlı D3 deneyinde ONNX Runtime ve `CPUExecutionProvider` kullanıldı. Bu ölçümlerde tüm katmanlar CPU’da çalıştı. TIDL hızlandırıcısına katman aktarılmadı, hızlandırıcı kazancı ölçülmedi.

| Bileşen | Kartta yapılan işlem | Tekrar çalıştırma koşulu |
|---|---|---|
| Conv4 jüri testi | Gri tonlu tek bir PNG’den iki sınıf skoru ve duruş kararı üretir. | Ağırlıklar, ARM64 bağımlılıkları ve test kümesi depoda bulunur. |
| A0 referansı | Tek karede YOLOX ve Merkez kutularını birleştirip her kırpımı Conv4 ile sınıflandırır. | Dedektör dosyaları ayrıca gerekir. |
| D3 deneyi | Videoyu okur, Student E22 ile tespit ve takip yapar, C5W ile duruşu günceller ve deneysel kuralları uygular. | Kullanılan özel görüntü ve model ağırlıkları bu depoya dahil edilmedi. |

19 Aralık deneyinde kamera girdisi önceden kaydedilmiş ahır videosuydu. O1 bu görüntüleri gösterim sırasında işledi. Mac yalnızca uzak sonuçları görüntüledi ve ekranı kaydetti. Canlı kamera bağlantısının gecikmesi bu deneyde ölçülmedi.

## Kurulum ve çalıştırma

### O1 üzerinde resmî değerlendirme

Referans ortam T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0 paketidir. Komutları deponun kök dizininde çalıştırın.

```sh
python3 -B olcum/kontrol.py --takim izge
sudo python3 -B olcum/calistir.py --takim izge
```

İlk komut takım klasörünün yapısını denetler. İkinci komut takımın geçici bir kopyasını hazırlayıp kurulumu ve ağ erişimi kapalı değerlendirmeyi yürütür. Linux ARM64 ve CPython 3.10 ortamında [kurulum betiği](kurulum.sh) depodaki NumPy 1.26.4 ve ONNX Runtime 1.18.1 paketlerinin SHA-256 özetlerini doğrular ve paketleri bu kopyaya açar. Jüri testi OpenCV gerektirmez. Başka bir platformda uyumlu NumPy ve ONNX Runtime kurulumları gerekir.

### Jüri betiğini doğrudan sınama

Bu bağımlılıkların hazır olduğu bir makinede aşağıdaki komutlar aynı değerlendirme betiğini çalıştırır ve sonuçları yeni bir geçici dizine yazar.

```sh
export TAKIM_DIZINI="$PWD/takimlar/izge"
export TEST_SETI="$TAKIM_DIZINI/test-seti"
export CIKTI_DIZINI="$(mktemp -d)"
"$TAKIM_DIZINI/degerlendir.sh"
cat "$CIKTI_DIZINI/sonuc.json"
cat "$CIKTI_DIZINI/denetim.json"
```

`sonuc.json` içinde `ornek_sayisi = 500` ve `metrik_degeri = 0.81758` beklenir. `denetim.json` içindeki çalıştırma sağlayıcılarını ve karışıklık matrisini inceleyin. Süreler donanıma göre değişir. Ağırlık özeti uyuşmazsa çıkarım başlamadan işlem durur. Yeniden çalıştırmadan önce dosyayı [model kayıtlarıyla](model/README.md) karşılaştırın.

### İsteğe bağlı A0 deneyi

A0 ve ilgili testler OpenCV gerektirir. Son komuttan önce `A0_MODELLER` değişkenine kullanım izniniz bulunan [dedektör dosyalarının](model/README.md) dizinini, `KARE` değişkenine de kullanıma uygun tek bir görüntünün yolunu atayın.

```sh
python3 -B -m unittest discover -s takimlar/izge/src/tests -v
python3 -B takimlar/izge/src/a0.py --help
python3 -B takimlar/izge/src/a0.py --model-dir "$A0_MODELLER" "$KARE"
```

## Model

<a id="public-posture-classifier"></a>

### Açık duruş sınıflandırıcısı

![Conv4 eğitimi, sabit test kümesinde ölçüm ve karışıklık matrisi](docs/jury-flow.svg)

*Şekil 1. Model seçimi doğrulama kümesiyle yapılır. Sabit jüri kümesindeki sınıf sayımları, seçilen modelin ayakta ve yatan hayvanları ne sıklıkta karıştırdığını gösterir.*

Verinin kaynağı [Zenodo’daki süt sığırı davranış veri kümesidir](https://doi.org/10.5281/zenodo.20426189). Görüntüler kamera oturumlarına göre gruplandı, birbirine çok benzeyen örnekler elendi ve kaynak etiketlerindeki hayvan kutuları kırpıldı. Etiketlerin her birinin ayrıca insan tarafından doğrulanıp doğrulanmadığı bilinmiyor.

| Veri bölümü | Ayakta | Yatıyor | Toplam |
|---|---:|---:|---:|
| Eğitim, 7 oturum grubu | 1.344 | 941 | 2.285 |
| Doğrulama, 2 oturum grubu | 131 | 268 | 399 |
| Ayrı tutulan test havuzu | 530 | 449 | 979 |
| Test havuzundan seçilen jüri alt kümesi | 278 | 222 | 500 |

[Jüri kümesi](test-seti/README.md) puanlama öncesinde, 17 sabit tohumu ve dosya özetlerine dayalı sıralamayla 979 test kırpımından seçildi. Son satır test havuzunun içindedir.

[Conv4](training/README.md) dört evrişim katmanı, ortalama havuzlama ve iki çıkışlı doğrusal katmandan oluşur. Toplam 26.366 parametre vardır. Eğitim PyTorch 2.7.1 ve Apple MPS üzerinde AdamW ile sekiz dönem sürdü. Grup büyüklüğü 64, öğrenme oranı 0,002, ağırlık azaltma katsayısı 0,0005 idi. Dönem kayıtlarında eğitim ve doğrulama sürelerinin toplamı 18,619 saniyedir. Bu süre veri hazırlama, ağırlıkları kaydetme ve dışa aktarmayı kapsamaz. Doğrulamada en yüksek dengeli doğruluğa (%92,893) ulaşan dördüncü dönemin modeli ONNX biçimine aktarıldı.

[PNG çözücüsü](src/gray_png.py) 8 bit gri tonlu, geçişmesiz görüntüleri okur. Girdi boyutu 80 × 80 pikseldir. Her değer `(pixel - 127.5) / 127.5` ile ölçeklenir. Olasılığı en yüksek sınıf seçilir. Sınıf sırası `ayakta`, `yatiyor` olarak sabittir.

<a id="from-a-frame-to-a-posture-prediction"></a>

[Sekiz dönemin kayıp ve doğrulama grafikleri](training/README.md) dördüncü dönemin neden seçildiğini gösterir.

### Tam kareden duruş tahminine

![D3 deneyinde O1 üzerinde işleme, izlerin güncellenmesi ve uzak görüntüleme](docs/o1-flow.svg)

*Şekil 2. D3 deneyinde kutuyu Student E22 üretir. Takip kimliği, C5W’nin hangi adımda yeniden çalışacağını belirler. Mac karttan gelen sonuçları ilgili karede gösterir.*

**D3** yeni doğrulanmış bir iz için duruşu hemen hesaplar. Sonraki hesaplamaları iz kimliğine göre üç işleme adımına dağıtır. Güven değeri 0,85’in altındaysa ekran duruşu belirsiz olarak işaretler. Takip numarasının yanında duruş ve tahminden beri geçen işleme adımı sayısı görünür. Bu nedenle yeni bir karede önceki duruş tahmini görülebilir.

**[A0 referansı](src/README.md)** YOLOX tespitlerini korur. Merkez önerisi, her bir YOLOX kutusuyla kesişim alanının birleşim alanına oranı (IoU) 0,50’nin altındaysa eklenir. Kırpımın en boy oranı korunur ve 80 × 80 pikselde boş kalan alan 127 gri değeriyle doldurulur. A0 dedektör kıyaslarında temel alınır. Jüri testi doğrudan hazırlanmış kırpımlarla başlar.

## Sonuçlar

<a id="offline-evaluation-on-two-boards"></a>

### İki kartta çevrimdışı değerlendirme

İki kartta da 500 kırpımın 418’i doğru sınıflandırıldı. Genel doğruluk %83,6, makro F1 0,8245 oldu. Satırlar kaynak etiketlerini, sütunlar model kararlarını gösterir.

| Kaynak etiket | Ayakta tahmini | Yatıyor tahmini | Duyarlılık |
|---|---:|---:|---:|
| Ayakta | 273 | 5 | %98,20 |
| Yatıyor | 77 | 145 | %65,32 |

82 hatanın 77’sinde yatan hayvan ayakta, 5’inde ayakta duran hayvan yatıyor olarak sınıflandırıldı. Yatan hayvanlar için duyarlılık %65,32 olduğu için bu model tek başına dinlenme süresini eksik tahmin edebilir.

Sınıfların örnek sayıları ve hata oranları farklı olduğu için **dengeli doğruluk** kullanıldı. Bu metrik iki sınıfın duyarlılığına eşit ağırlık verir. `(273/278 + 145/222) / 2` hesabı beş ondalık basamağa yuvarlandığında `0.81758` elde edilir.

| O1 CPU ölçümü | Kırpım | Dengeli doğruluk | Kırpım/sn | Ortalama gecikme | P95 gecikme |
|---|---:|---:|---:|---:|---:|
| İlk kart | 500 | %81,758 | 69,306 | 14,356 ms | 14,62 ms |
| İkinci kart | 500 | %81,758 | 69,166 | 14,385 ms | 14,68 ms |

[Ölçüm döngüsü](src/posture.py) tek kırpımın gecikmesini PNG okumasından tahminin tamamlanmasına kadar ölçer. ONNX oturumu sayaç başlamadan oluşturulur. P95, işlemlerin yaklaşık %95’inin tamamlandığı süreyi gösterir.

İkinci kartta aynı 500 örneğin kullanılması sonucun tekrar üretilebildiğini sınar. Örnek sayısı 500 olarak kalır. Bu ölçüm hayvanın yerini bulma, takip, başka bir çiftliğe genelleme veya acil durumları yakalama başarısını göstermez.

<a id="detector-experiments"></a>

### Dedektör deneyleri

[Izgara](docs/fusion4-grid.md), [eğitim planı](docs/fusion4-schedule.md), [özellikler](docs/fusion4-features.md) ve [süre](docs/fusion4-duration.md) deneylerinde otomatik eğitim referanslarıyla uyum ölçüldü. LR48 eğitimini 32 dönemden 48 döneme uzatmak 326 ek kutu eşleşmesi ve 121 ek eşleşmeyen tahmin getirdi. Referanslar eksik olduğu için eşleşmeyen her tahminin hatalı olduğu söylenemez. Bu deneyler sonraki kıyaslara yön verdi. Aşağıdaki kayıtlı gösterimde Student E22 ve C5W kullanıldı.

[RC1 denetimi](tools/rc1_audit/README.md) ise dedektör değişikliklerinin küçük ve yatan hayvanlar üzerindeki etkisini inceler.

## Demo videosu

Yarışma videosunun bağlantısı henüz yayımlanmadı.

### 19 Aralık 2026 tarihli ayrı D3 deneyi

77,8 saniyelik, 1920 × 1080 çözünürlüklü kesintisiz ekran kaydı, görüntü kullanım izinleri doğrulanana kadar yerel olarak saklanıyor.

O1, saniyede 10 karelik kayıtlı ahır videosunu okuyup çıkarımı gösterim sırasında yaptı. Kart sonuçları kare numarasıyla Mac’e iletti. Görüntüleyici, kendi video kopyasındaki ilgili kareye kutuları ve etiketleri çizdi ve ekranı saniyede 10 kareyle kaydetti. İşlem geride kaldığında kart, o anki oynatma zamanına karşılık gelen kareye ilerledi. Sıfırdan başlayan 778 numaralı kaynak karesine kadar 280 kare işlendi ve 499 kare atlandı. Ekran kaydındaki 778 karede 278 farklı panel güncellemesi görüldü.

| Ölçüm | Değer |
|---|---:|
| 78,09 saniyede kartın ortalama hızı | 3,59 işlenmiş kare/sn |
| Kart işlem süresi P50 / P95 / P99 | 271,56 / 332,74 / 378,48 ms |
| İşlenen en yavaş kare | 440,62 ms |
| 500 ms üzerindeki işlenmiş kareler | 0 / 280 |

Kart sayacı video okuyucu ilerletilmeden önce başlar ve karenin kararı hazır olduğunda durur. Yüzdelikler işlenen 280 karenin sıralı sürelerinden en yakın sıra yöntemiyle hesaplandı. Aktarım ve görüntüleme süreleri ölçümün dışındadır. Atlanan karelerin gecikmesi bilinmez. Kısa bir olay bu karelerde gerçekleşmiş olabilir.

Hayvanlar birbirini örttüğünde numaralı bir kutunun hangi hayvanı izlediğini kontrol edin. Duruş etiketini ve kaç adım önce hesaplandığını okuyun. İşlem süresiyle atlanan kare sayısını birlikte değerlendirin. Test sinyali kapalıydı ve alarm oluşmadı. Bu kayıtta doğrulanmış bir acil durum bulunmadığı için acil durum duyarlılığı, saat başına yanlış alarm veya müdahale süresi hesaplanamaz.

<a id="earlier-o1-demonstration-and-failed-jury-run--18-december-2026"></a>

### 18 Aralık 2026 tarihli önceki O1 deneyi ve başarısız jüri denemesi

Önceki geliştirme deneyinde O1 CPU’su **80,18 saniyede 314 kare** işledi. Öğrenci dedektörün sonuçları takip modülüne aktarıldı. C5W doğrulanan her yeni izi sınıflandırdı ve duruşu üç işleme adımında bir yeniledi. Öğrenci modelin ve C5W’nin ağırlıkları bu depoda dağıtılmıyor. Alarm yolu bir kez yapay TEST sinyaliyle sınandı. Başka alarm oluşmadı. Bu ölçümle 19 Aralık D3 ölçümü ayrı işlem kayıtlarından gelir.

| 18 Aralık hesap yöntemi | Örneklem | P50 | P95 | P99 |
|---|---|---:|---:|---:|
| En yakın sıra, sıralı dizide `ceil(p × n) − 1` | 314 karenin tamamı | 251,1 ms | 297,0 ms | 324,6 ms |
| Kart özeti, doğrusal ara değer hesabı | Son 200 kare | 250,7 ms | 291,5 ms | 311,7 ms |

İlk tam milisaniye raporunda sıfırdan başlayan dizide `round(p × (n − 1))` konumu kullanıldı. Eşit uzaklıktaki değerler çift sayıya yuvarlandı. P50 251 ms, P95 294 ms, P99 325 ms ve en uzun süre 445 ms olarak raporlandı. P95’e karşılık gelen ham ölçüm 294,5 ms idi. Kart son 200 ölçümü sakladı. İki tarihi karşılaştırırken tüm karelerde aynı en yakın sıra yöntemini kullanın ve işlem adımlarının farklı olduğunu hesaba katın. 500 ms, o dönemdeki 2 Hz örnekleme aralığını gösterir.

**Bileşen süreleri.** Dört CPU iş parçacığıyla yapılan ayrı deneyde 20 kare üzerinden ortanca dedektör süresi öğrenci modelde 113,4 ms, YOLOX INT8’de 1.315,7 ms, YOLOX FP32’de 2.487,2 ms oldu. Duruş tahmini için kırpım başına ortanca süre C5W’de 16,71 ms ve B0’da 4,78 ms idi. Bir karede birden çok kırpım bulunabileceğinden bu iki süre doğrudan karşılaştırılamaz.

**Referans kalitesi.** 40 kareden alınan 951 aday kutuda iki yapay zekâ etiketleme turunun kategori uyumu %90,01 oldu. Bu otomatik referansta A0 için kesinlik 0,8830 ve duyarlılık 0,5768, öğrenci model için kesinlik 0,7951 ve duyarlılık 0,4275 ölçüldü. 559 referans kırpımında C5W’nin dengeli doğruluğu 0,7441, B0’ınki 0,4742 idi. İnsan tarafından doğrulanmış saha başarısı bu sayılardan çıkarılamaz.

**Hata ve düzeltme.** 18 Aralık’taki jüri denemesi kartta OpenCV bulunmadığı için `calistirma_hatasi` ile durdu. Sonraki çevrimdışı değerlendirici, depoyla gelen çalışma ortamını ve ayrı Conv4 sınıflandırıcısını kullanıyor. [İki kartta da aynı puan](#offline-evaluation-on-two-boards) 500 açık kırpımla yeniden elde edildi. İsteğe bağlı A0 deneyi hâlâ OpenCV gerektirir.

## Bu yarışmadaki katkı

İZGE bu yarışma için geliştirildi. Merkez’in kutu önerileri, kutu birleştirme kuralı, Conv4 sınıflandırıcısı ve çevrimdışı ölçüm paketi bu çalışmanın parçalarıdır. Kartta çıkarım ile ekranda kayıt birbirinden ayrıldı. Atlanan kareler izleyicinin görebileceği bir sayaçta tutuldu. [Mimari geçmişi](docs/README.md) önceki CPU tasarımlarında hız ve doğruluk arasında yapılan seçimleri açıklar.

## Kullanılan yapay zekâ araçları

Uygulama, test, analiz ve belgeleme çalışmalarında OpenAI Codex ve Anthropic Claude kullanıldı. Dedektör deneylerinde otomatik referans etiketlerinden yararlanıldı. Jüri puanı, kaynak veri kümesinin duruş etiketlerine göre hesaplandı.

## Takım ve lisans

- **Takım** İZGE, bireysel katılım.
- **Takım Kaptanı** `sevketugurel`.
- **Üyeler** `sevketugurel`, tek üye.
- **Danışman** Yok.
- **Lisans** İZGE kodu referans depodaki [MIT lisansına](LICENSE) tabidir.
- **Veri** [Açık test kümesi ve kaynak atfı](test-seti/README.md) CC BY 4.0 kapsamındadır.
- **Modeller** [Ağırlık kayıtları](model/README.md) dosya özetlerini ve ayrı lisans gerektiren bileşenleri belirtir. İsteğe bağlı TI YOLOX-S Lite modeli Texas Instruments Edge AI Model Zoo’dan gelir. Ağırlıklarının yeniden dağıtım izni doğrulanmamıştır. Özel görüntüler, Student E22 ve C5W ağırlıkları da bu depodan paylaşılmaz.
- **Kütüphaneler** NumPy 1.26.4 paketinin BSD-3-Clause lisansı ile bileşen bildirimleri `numpy-1.26.4.dist-info/LICENSE.txt` içinde yer alır. ONNX Runtime 1.18.1 paketinin MIT lisansı ve üçüncü taraf bildirimleri `onnxruntime/LICENSE` ve `onnxruntime/ThirdPartyNotices.txt` dosyalarındadır. İsteğe bağlı OpenCV 4.10, Apache-2.0 lisansıyla ayrıca dağıtılır.
