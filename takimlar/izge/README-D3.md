# İZGE | T3 Gemstone O1 üzerinde sığır duruşu ve takibi

İZGE, kaydedilmiş ahır görüntülerinde sığırları bulur, kareler arasında izler ve her doğrulanmış iz için duruş tahmini üretir. O1 üzerindeki **D3** sistemi, örtüşen hayvanlara öncelik vererek kare başına en çok altı bölgenin maskesini çıkarır.

[Tam kare çalıştırma](#d3-ile-tam-kare-işleme) · [Jüri testi](#resmî-jüri-testi) · [O1 performansı](#kayıtlı-o1-gösterimi) · [Deneyler](#araştırma-bulguları) · [Demo videosu](#demo-videosu) (henüz yayımlanmadı)

| | Ana gösterim · D3 | Jüri ölçümü · Conv4 |
|---|---|---|
| Soru | Görüntüde hangi hayvanlar var ve nasıl duruyorlar? | Konumu bilinen hayvan ayakta mı, yatıyor mu? |
| Girdi | 7 kesitten 76 tam kare, 960 × 540 | 500 tek hayvan kırpımı |
| Mimari | E22 → IoU takibi → C5W ve seçili bölgelerde SEG18 | Conv4 → iki duruş sınıfı |
| O1 CPU · P95 | [597,632 ms / kare](#kayıtlı-o1-gösterimi) | [14,684678 ms / kırpım](#sonuçlar) |
| Bulgular | 1.111 iz gözlemi, 488 belirsiz duruş. Uçtan uca doğruluk ölçülmedi. | 418 doğru · **%81,758 dengeli doğruluk** · 0,82450 makro F1 |
| Depodan doğrulama | [Çıkarım kodu](tools/d3/run.py), sentetik test ve toplu ölçümler. Gerçek çıkarım için ayrıca izinli ağırlıklar gerekir. | Model, test kümesi ve değerlendirme betiği dahildir. |

**Jüri betiği neden Conv4 çalıştırıyor?** [Resmî çalıştırıcı](../../olcum/README.md) takımın değerlendirme betiğini çağırır. İZGE için tek hayvan kırpımlarını biz seçtik. Böylece her tahmini bilinen bir duruş etiketiyle karşılaştırabiliyoruz. D3’te dedektörün kaçırdığı hayvan sınıflandırıcıya hiç ulaşmaz. Conv4 puanı bu kayıpları, iz sürekliliğini veya maske kalitesini kapsamaz. İki sütundaki süreler farklı işleri ölçer.

## Problem ve kullanım senaryosu

Yatan bir sığırın önünden başka bir hayvan geçtiğinde yalnızca başı ve sırtı görünebilir. Tam karede dedektör hayvanı kaçırırsa duruş tahmini de kaybolur. Hazır kırpımlarla yapılan jüri testi bu iki hatayı ayırır.

**En sık hata yatan hayvanın ayakta sanılması.** Yatan 222 örneğin 77’si, ayaktaki 278 örneğin ise 5’i yanlış sınıflandırıldı. Bu hata yönü, dinlenme süresini tahmin eden bir uygulamada önemlidir.

![Conv4 karışıklık matrisi. Ayakta 273 doğru, 5 hata. Yatıyor 145 doğru, 77 hata.](https://raw.githubusercontent.com/sevketugurel/challenge-01/8d92575a2292502c8da2def5a66f5bdd261ef1da/takimlar/izge/figures/result-01.svg)

*Şekil 1. Her satır bir kaynak sınıfını gösterir. Ayakta sınıfının duyarlılığı %98,20 iken yatıyor sınıfında %65,32’ye düşer. Bu nedenle iki sınıfa eşit ağırlık veriyoruz.*

İşlemler kartta yürüdüğü için çıkarım sırasında internet gerekmez. Ham görüntüler yerelde kalabilir. Bir iz numarası yalnızca birbirini izleyen kareleri bağlar. Hayvanın kalıcı kimliğini veya sağlık durumunu belirlemez.

## Donanım düzeneği

**T3 Gemstone O1** · [TI AM67A](https://www.ti.com/product/AM67A) · dört Arm Cortex-A53 çekirdeği · ARM64 Linux. Referans ortam T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0 paketidir.

```mermaid
flowchart TB
    subgraph J["Jüri testi"]
      A["Tek hayvan · 80 × 80"] --> B["Conv4 · duruş"]
      B --> C["Kaynak etiketle karşılaştır"]
      C --> D["Dengeli doğruluk"]
    end
    subgraph F["Tam kare gösterimi"]
      E["Kayıtlı kare · 960 × 540"] --> G["E22 · tespit ve takip"]
      G --> H["C5W · duruş"]
      G --> I["SEG18 · seçili maske"]
      H --> K["Mac · görüntüleme"]
      I --> K
    end
    classDef input fill:#EEF2F7,stroke:#64748B,color:#172D46
    classDef net fill:#E0EDFF,stroke:#3767A8,color:#133D74
    classDef result fill:#D7F4EC,stroke:#16816B,color:#064E43
    class A,E input
    class B,G,H,I net
    class D,K result
    style J fill:#F8FAFE,stroke:#91ABCA,color:#172D46
    style F fill:#F8FAFE,stroke:#91ABCA,color:#172D46
```

*Şekil 2. Bir jüri girdisi tek karar üretir. Tam kare yolunda aynı görüntüden birden çok iz çıkar. Yalnızca ilk yol jüri puanını üretir.*

Her iki ölçümde de ONNX Runtime `CPUExecutionProvider` kullandı. Jüri modelinin tüm katmanları bir CPU iş parçacığında çalıştı. Tam kare deneyinde dedektör ve maske modeli dörder, duruş modeli bir iş parçacığı kullandı. Jüri paketinde derlenmiş TIDL modeli yok. Hızlandırıcıyla bir hız kazanımı ölçülmedi.

Tam kare girdisi kayıtlı ahır görüntülerinden alınan PNG dosyalarıdır. Kart sonuçları SSH üzerinden Mac’e iletir. Görüntüleyici sonuçları kare numarasıyla eşleştirir. Bu ölçümde O1’e doğrudan bağlı kamera veya canlı sensör kullanılmadı.

## Kurulum ve çalıştırma

### D3 ile tam kare işleme

Bu isteğe bağlı araç, tek bir kayıt kesitini sırayla işler. [E22 çözümleyicisi](tools/d3/detector.py) ve [takip, duruş ve maske kodu](tools/d3/run.py) CPU üzerinde çalışır. Jüri ortamı ayrı kalır. Aşağıdaki komutları bu sürümün depo kökünde, Python 3.10 veya 3.11 ile çalıştırın.

**Ağırlık olmadan doğrulama.** İlk komut kayıtlı deneylerin tutarlılığını denetler. Ardından [sentetik test](tools/d3/test_run.py) iki isabetle iz doğrulamayı, belirsiz duruş kararını ve altı maske sınırını kontrol eder. Bu test doğruluk veya hız ölçmez.

```bash
python3 -B takimlar/izge/tools/rc1_audit/audit.py
python3 -m venv .venv-d3
.venv-d3/bin/python -m pip install numpy==1.26.4 onnxruntime==1.22.0 opencv-python-headless==4.11.0.86
.venv-d3/bin/python -B takimlar/izge/tools/d3/test_run.py
```

**İzinli modellerle çıkarım.** Yerel model dizinine E22 (`student.onnx`, eşik üstverisi 0,30), C5W (`durus_c5w.onnx`) ve SEG18 (`mask.onnx`) dosyalarını koyun. Tek kesitten 0,5 saniye aralıklarla alınmış en az iki 960 × 540 PNG kullanın. Dosyaları `000000.png`, `000001.png` şeklinde kesintisiz numaralandırın. Her kesit için komutu yeniden başlatın.

```bash
.venv-d3/bin/python -B takimlar/izge/tools/d3/run.py \
  --models "$HOME/izge-yerel/modeller" --frames "$HOME/izge-yerel/kareler"
```

Her satır bir JSON kaydıdır. `detections` bastırma sonrası kutu sayısını, `objects` o karede eşleşmiş doğrulanmış izleri verir. İlk karede iz listesi boştur. Kutular normalize edilmiş köşe koordinatlarıdır. `posture` alanı `standing`, `lying` veya `unknown` değerini alır. `mask_status` seçilmeyen, çok küçük, reddedilen ve kabul edilen bölgeleri ayırır. Çıktıları yerelde tutun. Bu komut ekran çizimini ve kart ölçüm düzenini yeniden oluşturmaz.

### Resmî jüri testi

Temiz kurulum için referans O1 ortamında depoyu klonlayıp [takım denetimini](../../olcum/README.md) çalıştırın.

```bash
git clone https://github.com/sevketugurel/challenge-01.git
cd challenge-01
python3 olcum/kontrol.py --takim izge
```

[Model](model/README.md), [test kümesi](test-seti/README.md) ve ARM64 paketleri depoda bulunur. Kurulum aşamasında ağ erişimine izin verilir. [Kurulum betiği](kurulum.sh) CPython 3.10 için depodaki NumPy 1.26.4 ve ONNX Runtime 1.18.1 paketlerinin SHA-256 özetlerini doğrular ve paketleri geçici takım kopyasına açar. Ek ağırlık indirmesi gerekmez.

Yetkili O1 kartında [resmî çalıştırıcı](../../olcum/calistir.py) kurulumu ve ardından ağ erişimi kapalı değerlendirmeyi yürütür.

```bash
sudo python3 olcum/calistir.py --takim izge
```

Varsayılan sonuç dizini `sonuclar/YYYYMMDD-HHMMSS/izge/` altında oluşur. `durum.json` içinde `durum` alanı `basarili` olmalıdır. Betiğin yazdığı `$CIKTI_DIZINI/sonuc.json` burada `cikti/sonuc.json` olarak saklanır. `cikti/denetim.json` sağlayıcıyı ve karışıklık matrisini içerir. Hata durumunda `kurulum.log` ve `calistirma.log` dosyalarını inceleyin.

<details>
<summary><strong>Takım betiğini doğrudan çalıştırma ve çıktıyı inceleme</strong></summary>

NumPy ve ONNX Runtime kurulu bir ortamda aşağıdaki komutlar yalnızca takımın [giriş betiğini](degerlendir.sh) çalıştırır. Çıktı dizini her çalıştırmada yeniden oluşturulur.

```bash
export TAKIM_DIZINI="$PWD/takimlar/izge"
export TEST_SETI="$TAKIM_DIZINI/test-seti"
export CIKTI_DIZINI="$(mktemp -d)"
"$TAKIM_DIZINI/degerlendir.sh"
cat "$CIKTI_DIZINI/sonuc.json"
cat "$CIKTI_DIZINI/denetim.json"
```

</details>

## Model

### Jüri modeli · Conv4

[Değerlendirici](src/evaluate.py) önce `model/durus.onnx` dosyasının [SHA-256 değerini](model/README.md) doğrular. [PNG okuyucusu](src/gray_png.py) 8 bit gri görüntüyü açar. [Ön işleme](src/preprocessing.py) her pikseli `(x − 127,5) / 127,5` ile ölçekler.

![Conv4 blokları ve gerçek ONNX çıkış boyutları](https://raw.githubusercontent.com/sevketugurel/challenge-01/8d92575a2292502c8da2def5a66f5bdd261ef1da/takimlar/izge/figures/conv4.svg)

*Şekil 3. Dört 3 × 3 evrişimin her biri adım 2 ve ReLU kullanır. Uzamsal çözünürlük 80’den 5’e düşerken kanal sayısı 12’den 48’e çıkar. 5 × 5 ortalama havuzlama ve doğrusal katman iki skor üretir.*

Girdi `1 × 1 × 80 × 80`, çıktı `1 × 2` boyutundadır. Tensör sırası örnek, kanal, yükseklik ve genişliktir.

[Sınıflandırıcı](src/posture.py) softmax sonrasında yüksek skorlu sınıfı seçer. [Sınıf sırası](test-seti/siniflar.txt) `0 = ayakta`, `1 = yatiyor`. Jüri testinde her kırpıma bir sınıf atanır.

**Veri ayrımı.** [Zenodo veri kümesindeki](https://doi.org/10.5281/zenodo.20426189) kutular ve duruş etiketleri yayıncıdan gelir. Kayıt oturumlarını ayırdık, birbirine çok benzeyen tekrarları eledik. Sayım birimi görüntü kırpımıdır. Aynı hayvan farklı karelerde görülebilir.

| Veri bölümü | Ayakta | Yatıyor | Toplam |
|---|---:|---:|---:|
| Eğitim · 7 oturum grubu | 1.344 | 941 | 2.285 |
| Doğrulama · 2 grup | 131 | 268 | 399 |
| Ayrılmış test havuzu · 2 grup | 530 | 449 | 979 |
| Jüri testi · bu havuzun alt kümesi | 278 | 222 | 500 |

Jüri örnekleri puanlama öncesinde sabit tohumla (17) seçildi. 500 örneğin tamamı test havuzunda bulundu. Eğitim ve doğrulamada aynı piksel ve sınıf çiftine rastlanmadı.

**Eğitim ve seçim.** Conv4’ü PyTorch 2.7.1 ile Apple MPS üzerinde sekiz dönem eğittik. AdamW, 64 örneklik gruplar, 0,002 öğrenme oranı ve 0,0005 ağırlık azalması kullandık. Eğitim ve doğrulama toplam 18,619 saniye sürdü. [Kayıp ve doğrulama grafikleri](training/README.md#sekiz-dönemde-model-seçimi) en düşük eğitim kaybının son dönemde, en yüksek doğrulama puanının ise dördüncü dönemde olduğunu gösterir. %92,893 doğrulama puanı alan dördüncü dönemi ONNX opset 13 biçimine aktardık.

### Tam kare sistemi · D3

D3, tespit, takip, duruş ve seçili bölge maskelerini birlikte çalıştıran yapılandırmadır. Aşağıdaki [model boyutları](tools/rc1_audit/evidence.json) 76 karelik karşılaştırmaya aittir.

![E22 ve WS5 dedektörleri, C5W duruş ağı ve SEG18 maske kodlayıcısı](https://raw.githubusercontent.com/sevketugurel/challenge-01/8d92575a2292502c8da2def5a66f5bdd261ef1da/takimlar/izge/figures/rc1-pipeline.svg)

*Şekil 4. E22 kutuları tek ızgaradan çıkarır. Alternatif WS5 dedektörü üç ölçeği birleştirir. Her iki yolda da C5W doğrulanmış izleri sınıflandırır. SEG18, seçilen kutuların içindeki pikselleri ayırır.*

| Aşama | Girdi ve karar |
|---|---|
| Tespit · E22 | 512 × 288 gri görüntüden 36 × 64 ızgarada merkez skoru, iki konum farkı ve iki kutu boyutu üretir. Skor eşiği 0,30. |
| Takip | Kutular, tahmin edilen izlerle kesişim/birleşim oranı (IoU) en az 0,20 olduğunda bire bir eşleştirilir. En az iki isabet alan ve o karede eşleşen izler duruşa geçer. |
| Duruş · C5W | Oranı korunarak 80 × 80 boyutuna getirilen gri kırpımı beş evrişimle işler. En yüksek sınıf puanı 0,85’in altındaysa sonuç **belirsiz** kalır. |
| Bölütleme · SEG18 | Örtüşen kutulara öncelik verir. Kare başına en çok altı bölge için 64 × 64 gri girdiden ikili maske üretir. |

Üç model de ONNX biçimindedir. Gri pikseller −1 ile 1 arasına ölçeklenir. E22 için referans dedektörün kutuları, C5W için öğretmen modelin duruş etiketleri, SEG18 için öğretmen modelin yüksek güvenli pikselleri kullanıldı. Bu otomatik etiketler insan doğrulaması sayılmaz. Özel görüntüler ve D3 ağırlıkları açık pakette bulunmaz. Depodan [toplu deney sonuçları](tools/rc1_audit/README.md) denetlenebilir.

## Sonuçlar

### Jüri testi · 500 tek hayvan kırpımı

19 Aralık 2026 tarihinde O1 CPU üzerinde, ağ erişimi kapalı [jüri çalıştırıcısıyla](../../olcum/calistir.py) alınan tek koşunun `sonuc.json` değerleri aşağıdadır. Çalıştırılan sürümün model, giriş dosyaları ve değerlendirme kodu bu depodakilerle aynıdır.

| Alan | Ölçüm |
|---|---:|
| `metrik_adi` | Kırpılmış sığır duruşu dengeli doğruluk |
| `metrik_degeri` | **0,81758** |
| `ornek_sayisi` | 500 |
| `fps` | 69,166 kırpım/sn |
| `gecikme_ort_ms` | 14,385333 ms |
| `gecikme_p95_ms` | 14,684678 ms |

Süre, PNG dosyasının okunmasından sınıf seçimine kadar ölçülür. Model oturumunun açılması bu süreye dahil değildir. Aynı koşuda genel doğruluk **%83,60** (418/500), makro F1 **0,82450** oldu.

**Karışıklık matrisi** · Satırlar kaynak etiketini, sütunlar modelin kararını gösterir.

| Kaynak etiket | Ayakta tahmini | Yatıyor tahmini | Sınıf duyarlılığı |
|---|---:|---:|---:|
| Ayakta | **273** | 5 | %98,20 |
| Yatıyor | 77 | **145** | %65,32 |

82 hatanın 77’sinde yatan hayvan ayakta sanıldı. Daha az örneği olan *yatıyor* sınıfına da eşit ağırlık vermek için **dengeli doğruluk** kullanıyoruz. [Hesap](src/posture.py) iki duyarlılığın ortalamasıdır, `(273/278 + 145/222) / 2 = 0,81758` (beş ondalık).

**Hata örneği.** [Açık test kümesindeki bu kırpımın](test-seti/goruntuler/yatiyor/z1-00005-009.png) kaynak etiketi *yatıyor*. Aynı Conv4 dosyasıyla yerel CPU tekrarında *ayakta* skoru 0,9976 çıktı. Tek başına yüksek softmax skoru doğru karar garantisi vermez.

### Kayıtlı O1 gösterimi

**İki O1 kaydının kapsamı farklı.** [Önceki video deneyinde](https://github.com/sevketugurel/challenge-01/blob/9d889e4120df100e7f0309d45c6fbae5e62e6b01/takimlar/izge/README.md) kart 280 kareyi işledi, 499 kaynak karesini atladı. P95 yalnızca işlenen karelerde 332,74 ms idi. Aşağıdaki deneyde her iki sistem aynı 76 PNG’yi işledi ve süreye maske üretimi de dahil edildi. İki deney arasındaki süre farkını tek başına model değişikliğine bağlayamayız.

Yedi kayıtlı kesitten aynı sırayla seçilmiş **76 tam kare** üzerinde iki yapılandırma karşılaştırıldı. D3, E22 dedektörünü 0,30 eşiğinde kullanır. Alternatif sistem WS5, 640 × 384 RGB girdiyle 0,25 eşiğinde çalışır. İki koşuda da kart her uygun iz için duruşu yeniden hesapladı.

![O1 üzerinde D3 ve WS5 aşamalarının P95 işlem süreleri](https://raw.githubusercontent.com/sevketugurel/challenge-01/8d92575a2292502c8da2def5a66f5bdd261ef1da/takimlar/izge/figures/rc1-o1.svg)

*Şekil 5. D3’te en uzun aşama, her iz için tekrarlanan duruş çıkarımıdır (305,305 ms). WS5’te dedektör tek başına 590,546 ms sürer. Toplam P95, tek tek aşama yüzdeliklerinin toplamından hesaplanamaz.*

| O1 CPU · 76 kare | D3 | WS5 |
|---|---:|---:|
| Toplam işlem P95 | **597,632 ms** | 963,362 ms |
| Kartta işleme hızı | 1,815 kare/sn | 1,095 kare/sn |
| 500 ms içinde tamamlanan kare | 14/76 | 0/76 |
| 1.000 ms içinde tamamlanan kare | 76/76 | 76/76 |

Kart süresi PNG okuma ve doğrulama, tespit, takip, duruş ve maske üretimini kapsar. Oturum açılışı, aktarım ve ekran çizimi hariçtir. 500 ms bu deneyin karşılaştırma noktasıdır. Her iki sistem de ölçülen kareleri bir saniye içinde işledi. D3 gösterim için daha kısa süre sağladı. Bu süreler iki dedektörün doğruluğunu sıralamaz.

<details>
<summary><strong>Aşama sürelerini karşılaştır ve ölçümü denetle</strong></summary>

```mermaid
xychart-beta horizontal
    x-axis ["D3 · tespit", "D3 · duruş", "D3 · toplam", "WS5 · tespit", "WS5 · duruş", "WS5 · toplam"]
    y-axis "P95 süre (ms)" 0 --> 1000
    bar [118.340, 305.305, 597.632, 590.546, 209.723, 963.362]
```

*Her çubuk ilgili aşamanın 76 karedeki 95. yüzdeliğini gösterir. D3’te tespit, WS5’e göre daha kısa sürerken duruşa daha çok süre ayrılır.*

[Toplu ölçümler](tools/rc1_audit/evidence.json) · [Hesaplama yöntemi](tools/rc1_audit/README.md)

```bash
python3 -B takimlar/izge/tools/rc1_audit/audit.py
```

</details>

### Araştırma bulguları

**Etiket kalitesi ve model seçimi.** Aynı hayvana ait iki kutunun eşleşmesi, duruş kararının da doğru olduğunu göstermez. Bu nedenle aşağıdaki iki kontrolü başarı puanlarından ayrı tutuyoruz.

| Deney | Gözlem | Mühendislik kararı |
|---|---|---|
| [Kör kalibrasyon · PR #13](tools/calibration18/README.md) | Dört kontrolde eşleşen 59 çiftin 55’inde bütün işaretler aynıydı. İlk turda 4, kör turda 11 kutu karşılıksız kaldı. | Eşleşmeyen alanları arka plan saymadık. Bu kontrollerden üretim kümesine kare eklemedik. |
| [Duruş karşılaştırması](tools/posture_pairs/README.md) · [PR #3 deney kaydı](https://github.com/sevketugurel/challenge-01/blob/984b610ca931ab19e80645e8b767ba8449d2a2df/takimlar/izge/tools/posture_pairs/README.md) | 3.147 eğitim kırpımının 1.952’sinde RegNetX ve RegNetY iki eğitim sırasında da B0’dan farklı karar verdi. | Hangi modelin doğru olduğunu belirleyen bağımsız etiket yoktu. Bu deneyde B0’ı koruduk. |


**Dedektör seçimi.** 482 karedeki 2.685 kutu kısmi öğretmen referansıdır. Eşleşmeyen tahminler arasında etiketi eksik gerçek hayvanlar da bulunabilir. Aşağıdaki sayılar bağımsız saha doğruluğunu ölçmez.

![Beş dedektörün eşik taraması, küçük ve yatan hayvan eşleşmeleri](https://raw.githubusercontent.com/sevketugurel/challenge-01/8d92575a2292502c8da2def5a66f5bdd261ef1da/takimlar/izge/figures/rc1-detectors.svg)

*Şekil 6. WS10, WS9’a göre dört küçük kutu daha bulurken toplamda 89, yatan hayvanlarda 11 eşleşme kaybediyor. Yalnızca küçük kutulardaki kazanım model değişikliğini desteklemiyor.*

| Aday | Seçilen eşik | Eşleşen / 2.685 | Küçük / 135 | Yatan / 346 | AP50 |
|---|---:|---:|---:|---:|---:|
| WS5 | 0,249963 | 2.025 | 19 | 251 | 0,62837 |
| WS8 | 0,167282 | 2.112 | 42 | **263** | 0,63105 |
| WS9 | 0,147183 | **2.177** | 45 | 253 | **0,65980** |
| WS10 | 0,167120 | 2.088 | **49** | 242 | 0,63917 |

Her aday için [aynı asgari oranı sağlayan eşik](tools/rc1_audit/README.md) seçildi. Eşikler bu bölümde tarandığı için başka bir kamerada doğrulama gerekir. AP50 tüm eşik taramasını özetler. Karttaki WS5 zamanlaması ise sabit 0,25 eşiğine aittir.

<details>
<summary><strong>Eğitim eğrileri ve MLflow · Kayıp azalırken doğruluk ne oluyor?</strong></summary>

![YOLO11n eğitiminde on dönemlik kutu kaybı ve mAP50](https://raw.githubusercontent.com/sevketugurel/challenge-01/8d92575a2292502c8da2def5a66f5bdd261ef1da/takimlar/izge/figures/rc1-training.svg)

*Şekil 7a. YOLO11n kutu kaybı 1,42724’ten 0,96304’e geriledi. Üçüncü dönemde mAP50 0,18591’e düştü. Bu eğri dedektör eğitimine aittir. Conv4 için sekiz dönemlik ayrı kayıt kullanılır.*

![Merkez kutu regresyonunda ilk üç dönemin Smooth L1 kaybı](tools/positive_boxes/metrics.png)

*Şekil 7b. Merkez modelinde omurga ve skor çıkışı sabitken 136 karedeki 818 kutuyla çalışıldı. Üç dönemde Smooth L1 kaybı 0,329986’dan 0,243568’e indi.*

![MLflow MEDBOX-18-01 eğitim kaydı](tools/positive_boxes/mlflow.png)

*Şekil 7c. Aynı deneyde tek tek adımların kaybı dalgalanıyor. Dönem ortalaması bu değişkenliği gizler. Bu ölçümden tespit doğruluğu çıkarılamaz.*

[Pozitif kutu deneyi](tools/positive_boxes/README.md) · [Conv4 eğitim kaydı](training/README.md)

</details>

<details>
<summary><strong>Başarısız deney · Öğretmen güveniyle ağırlıklandırma</strong></summary>

![MobileNetV3 Small için ağırlıksız ve öğretmen ağırlıklı ortak eğitim kaybı](tools/teacher_support/metrics.png)

*Şekil 8. Ayrı bir MobileNetV3 Small deneyinde 3.147 kırpım üzerinde ortak çapraz entropi 0,267621’den 0,276865’e yükseldi. Dördüncü dönem karşılaştırmasında öğretmen ağırlığı bu ölçütü iyileştirmedi.*

[Öğretmen ağırlıklarının hesabı ve sınırları](tools/teacher_support/README.md)

</details>

### Takip, segmentasyon ve davranış

**Ardışık karelerde duruş tutarlılığı.** Yedi kesitin her birinde, 0,5 saniye arayla aynı iz numarasını taşıyan gözlemleri eşleştirdik. 916 çiftin 496’sında iki karar da belirliydi ve aynı duruşu gösterdi. Diğer 420 çiftte en az bir karar belirsizdi. Yanlış bir tahmin de tekrarlanabilir. Bu sayılar duruş doğruluğunu veya kimlik değişimlerini ölçmez.

İnsan onaylı tam kare referansı olmadan tespit kesinliği, duyarlılık, F1, IDF1, kimlik değişimi sayısı, maske IoU ve tam kare duruş hata oranı bu 76 kare için raporlanamıyor.

D3’te 1.111 iz gözleminin 389’u ayakta, 234’ü yatıyor, 488’i belirsiz olarak işaretlendi. Bir hayvan birçok karede gözlenebilir. 69 karede altışar maske üretildi. **414 / 1.111 = %37,26** maske kapsamıdır. İnsan referansı olmadan maske IoU’su veya kimlik takibi için IDF1 ve HOTA puanı raporlamıyoruz.

<details>
<summary><strong>Maske seçimi ve takip hataları · Altı bölgeyi nasıl seçmeli?</strong></summary>

![Altı maske hakkının süreklilik ve örtüşmeye ayrılması](https://raw.githubusercontent.com/sevketugurel/challenge-01/8d92575a2292502c8da2def5a66f5bdd261ef1da/takimlar/izge/figures/rc1-selection.svg)

*Şekil 9a. Sabit izler üzerinde yerel tekrarda dört seçim sürekliliğe, iki seçim örtüşmeye ayrıldığında D3’te 18, WS5’te 65 uygun pencerenin tamamı korundu. Pencereler birbiriyle örtüşebilir.*

![Sentetik takip kopması deneyinde karışan hareket geçmişleri](tools/cue_continuity/metrics.png)

*Şekil 9b. Örtüşme görüldüğünde hareket geçmişini sıfırlamak karışan çağrı sayısını altıdan sıfıra indirdi. İkinci hayvan saptanmadığında altı hata da sürdü.*

[Hareket geçmişi deneyi](tools/cue_continuity/README.md)

</details>

Duruş ve kısa süreli hareket birlikte incelenebilir. Boğulma ve dolanma için gerçek olay başarısı ölçülmedi. Bu çıktılar doğrulanmış bir alarm olarak kullanılamaz.

## Demo videosu

Yarışma videosunun bağlantısı henüz yayımlanmadı.

Gösterimde O1, kaydedilmiş görüntüler üzerinde çıkarımı çalıştırır. Mac, karttan gelen izleri, duruşları ve maskeleri görüntüler. [Kayıtlı kare ölçümlerini inceleyin](#kayıtlı-o1-gösterimi).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

- **Duruş sınıflandırması.** Conv4’ü açık, oturumlara göre ayrılmış veriyle eğittik. Hazır kırpımlar, duruş hatalarının tespit hatalarından ayrı ölçülmesini sağlıyor.
- **Çevrimdışı çalışma.** PNG okuyucusu ve ARM64 bağımlılıklarını paketledik. Jüri testi OpenCV kurmadan ve ağ erişimi olmadan 500 tahmini tamamladı.
- **Tam kare çıkarımı.** E22, kısa süreli takip, C5W ve seçili maske üretimini kart üzerinde birleştirdik. Aynı 76 karedeki [aşama ölçümleri](tools/rc1_audit/README.md) hangi işlemin hız sınırını belirlediğini gösteriyor.

## Kullanılan yapay zekâ araçları

OpenAI Codex ve Anthropic Claude kod geliştirme, test, deney kayıtlarını inceleme ve teknik belgelemede kullanıldı. Tam kare modelleri için referans dedektör kutu önerileri, YOLO11s-seg maske önerileri üretti. Jüri testinde veri yayıncısının etiketleri kullanıldı. Her etiketin ayrıca bir insan tarafından incelendiği doğrulanmadı.

## Takım ve lisans

- **Takım** İZGE, bireysel katılım.
- **Takım Kaptanı** `sevketugurel`.
- **Üyeler** `sevketugurel`, tek üye.
- **Danışman** Yok.
- **Lisans** İZGE kodu referans deponun MIT lisansına tabidir. [LICENSE](LICENSE)

| Bileşen ve kaynak | Kullanım ve lisans |
|---|---|
| [Zenodo · süt sığırı davranış veri kümesi](https://doi.org/10.5281/zenodo.20426189) | Eğitim ve jüri kırpımları · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Atıf ve dönüşümler](test-seti/README.md) |
| [NumPy 1.26.4](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt) ve [ONNX Runtime 1.18.1](https://github.com/microsoft/onnxruntime/blob/v1.18.1/LICENSE) | Jüri çalışma ortamı · sırasıyla BSD-3-Clause ve MIT. Ek bileşen bildirimleri dağıtım paketlerindedir. |
| [PyTorch 2.7.1](https://github.com/pytorch/pytorch/blob/v2.7.1/LICENSE) ve [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) | Eğitim ve model aktarımı · sırasıyla BSD-3-Clause ve Apache-2.0 |
| [OpenCV 4.10](https://github.com/opencv/opencv/blob/4.10.0/LICENSE) | Kartta görüntü işleme · Apache-2.0 |
| Yerel D3 aracı | NumPy 1.26.4 (BSD-3-Clause), ONNX Runtime 1.22.0 (MIT), OpenCV 4.11 (Apache-2.0) · Jüri paketinden ayrı kurulur. |
| [TI Edge AI Model Zoo](https://github.com/TexasInstruments/edgeai-modelzoo) · YOLOX-S Lite | İsteğe bağlı [A0 referansı](model/README.md). ONR-OD-8220 ağırlıklarının yeniden dağıtım izni doğrulanmadı. |
| [Ultralytics YOLO11](https://www.ultralytics.com/license) | Araştırma ve otomatik maske önerileri · AGPL-3.0 veya ticari lisans. Özel model ağırlıkları için dağıtım izni bu depoda belgelenmiş değildir. |
