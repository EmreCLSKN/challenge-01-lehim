# İZGE | O1 üzerinde sığır tespiti, takip ve duruş analizi

İZGE, ahır görüntüsünde sığırları bulur, ardışık karelerde aynı hayvanı izler ve görünen gövdenin sınırını çıkarır. **WS24 + P28 + SEG18** ile denediğimiz değişiklik, ilk altı bölgeden sonra kalan uygun izleri de maskelemekti. O1 kaydında bu ek adım 268 maske daha üretti. Kare başına ortalama maliyeti 132,2 ms oldu.

[Model mimarisi](#model) · [O1 karşılaştırması](#sonuçlar) · [Jüri testini çalıştırma](#kurulum-ve-çalıştırma) · [Önceki D3 rehberi](README-D3.md)

## Problem ve kullanım senaryosu

Bir sığır başka bir hayvanın arkasına geçtiğinde üç ayrı hata oluşabilir. Dedektör hayvanı kaçırabilir, takipçi komşu hayvanın izini devralabilir veya maske iki gövdeyi birleştirebilir. Bu yüzden her sonucun yanında hangi aşamanın ölçüldüğünü belirtiyoruz.

| İnceleme | Girdi ve çıktı | Ölçülen sonuç |
|---|---|---|
| **Tam kare gösterimi · WS24** | Kayıtlı görüntü → kutular, kısa süreli kimlikler, duruşlar ve konturlar | 67 karede 634 iz gözlemi ve 634 kabul edilen maske |
| **Karşılaştırma · D3** | Aynı kaynak zamanları → E22, takip, C5W ve en çok altı SEG18 çağrısı | 981 iz gözlemi ve 366 kabul edilen maske |
| **Jüri testi · Conv4** | Konumu bilinen tek hayvan → ayakta veya yatıyor | 500 kırpımda **%81,758 dengeli doğruluk** · C7x INT16 ve CPU |

Bir iz gözlemi tek karedeki bir kayıttır. Aynı hayvan birçok kez sayılabilir. Jüri puanı yalnızca Conv4’e aittir.

## Donanım düzeneği

**T3 Gemstone O1** · [TI AM67A](https://www.ti.com/product/AM67A) · dört Arm Cortex-A53 çekirdeği · ARM64 Linux. Referans ortam T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0 paketidir.

O1-02 kartında ONNX Runtime CPU sağlayıcısı kullanıldı. WS24 ve SEG18 oturumlarında işlem içi iş parçacığı sayısı dört, P28’de birdir. Kart kayıtlı PNG’leri işler. Mac sonuçları görüntüler. TIDL, DSP, MMA ve canlı kamera gecikmesi bu deneyde ölçülmedi.

![WS24 dedektöründen iki ayrı iz çıktısına giden veri akışı](docs/ws24-flow.svg)

*Şekil 1. Aynı iz kutusu iki farklı kırpımı belirler. P28 renkli bölgeleri toplu sınıflandırır. SEG18 gri bölgeleri tek tek işler. Dallar veri bağımlılığını gösterir. Kartta duruş aşaması maskeden önce çalışır.*

## Kurulum ve çalıştırma

Açık paket Conv4 değerlendirmesini yeniden üretir. [D3’ün sentetik testi ve izinli ağırlıklarla çalıştırılması](README-D3.md#d3-ile-tam-kare-işleme) ayrı bir yoldur. [WS24 video uygulaması ve kurulum kılavuzu](demo/README.md) yerel ONNX dosyalarıyla çalışır. Ağırlıksız işlev testi dahildir. Tam kare ağırlıkları ve özel kayıtlar dağıtılmadığı için yalnızca klonlama ile gerçek WS24 çıkarımı yapılamaz. Aşağıdaki komutlar WS24 gösterimini başlatmaz.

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

### WS24 · Çok ölçekli tespit

YOLO11n omurgası, en boy oranı korunarak kenarları doldurulmuş RGB görüntüyü işler. Özellik birleştirme katmanları derin katmanlardaki bağlamı yüksek çözünürlüklü ayrıntılarla birleştirir. Dikkat bloğunda iki matris çarpımı bulunur. Tespit başlığı üç ölçekte tek sınıf için kutu ve skor üretir.

| Özellik haritası | Adım | Aday sayısı |
|---|---:|---:|
| P3 · 48 × 80 | 8 | 3.840 |
| P4 · 24 × 40 | 16 | 960 |
| P5 · 12 × 20 | 32 | 240 |

Çıktı `1 × 5 × 5040` biçimindedir. Her sütunda merkez, genişlik, yükseklik ve skor vardır. Kod dolguyu geri alır, 0,01 ön eleme ve 0,60 IoU ile NMS uygular, en çok 100 adayı tutar ve 0,25 skor eşiğiyle geometrik kontrolleri uygular.

### Takip · Kimlik ne kadar süre geçerli?

Takipçi geçen süre ve hıza göre yeni konumu tahmin eder. IoU değeri en az 0,20 olan çiftleri yüksek örtüşmeden başlayarak bire bir eşleştirir. O karede eşleşen ve en az iki isabet alan izler sonraki aşamalara geçer. Kayıp izler konuma göre yeniden eşleştirilebilir. Zaman boşluğunda veya kesit değişince izleyici sıfırlanır. Öğrenilmiş bir ReID modeli bulunmadığından kimlikler kalıcı hayvan numarası olarak kullanılamaz.

### P28 ve SEG18 · Aynı kutudan iki çıktı

**Duruş.** MobileNetV3-Small tabanlı P28, kanal başına evrişim ve kanal ağırlıklandırma blokları kullanır. Kart kodu oranı korunmuş BGR kırpımları `N × 3 × 112 × 112` biçiminde toplar. İki logite softmax uygulanır. En yüksek olasılık 0,85’in altındaysa sonuç belirsiz kalır.

**Maske.** SEG18’in kodlayıcısı iki kez maksimum havuzlama yapar. Çözücü iki kez büyütüp önceki katmanların özellikleriyle birleştirir. 64 × 64 logit haritası bölge boyutuna taşınır ve sıfırda eşiklenir. Alan oranı %12 ile %96 arasında olmalı, logit mutlak değeri en az bir olan pikseller %55’i aşmalıdır. Kaçırılan kutulara maske üretilemez. Küçük bölgelerde baş ve bacak sınırları belirsizleşebilir.

| Kart grafiği | Girdi | ONNX Conv işlemi | Kayıtlı tensör elemanı |
|---|---|---:|---:|
| YOLO11n WS24 | 1 × 3 × 384 × 640 | 88 | 2.582.347 |
| MobileNetV3 P28 | N × 3 × 112 × 112 | 52 | 1.513.856 |
| SEG18 | 1 × 1 × 64 × 64 | 11 | 29.617 |
| **Toplam** | | **151** | **4.125.820** |

Sayılar üç ONNX grafiğindeki `initializer` tensörlerinin boyut çarpımlarının toplamıdır. Sabitler de bulunabileceğinden eğitimde güncellenen parametre sayısı farklı olabilir.

### Jüri modeli · Conv4

[Değerlendirici](src/evaluate.py) önce `model/durus.onnx` dosyasının [SHA-256 değerini](model/README.md) doğrular. [PNG okuyucusu](src/gray_png.py) 8 bit gri görüntüyü açar. [Ön işleme](src/preprocessing.py) her pikseli `(x − 127,5) / 127,5` ile ölçekler.

![Conv4 blokları ve gerçek ONNX çıkış boyutları](https://raw.githubusercontent.com/sevketugurel/challenge-01/8d92575a2292502c8da2def5a66f5bdd261ef1da/takimlar/izge/figures/conv4.svg)

*Şekil 2. Dört 3 × 3 evrişimin her biri adım 2 ve ReLU kullanır. Uzamsal çözünürlük 80’den 5’e düşerken kanal sayısı 12’den 48’e çıkar. 5 × 5 ortalama havuzlama ve doğrusal katman iki skor üretir.*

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

## Sonuçlar

### Aynı 67 karede O1 karşılaştırması

Yedi kayıt kesitinde işlenen 76 konumdan ilk kesitin dokuz konumu insan incelemesine ayrıldı. Kalan 67 konum iki ayrı kart koşusunda kaynak zamanına göre eşleştirildi. Önceki [76 karelik D3 ve WS5 deneyi](README-D3.md#kayıtlı-o1-gösterimi) farklı bir karşılaştırmadır.

![D3 ve WS24 için aynı 67 karede aşama ve toplam P95 gecikmeleri](docs/ws24-latency.svg)

*Şekil 3. WS24’ün en uzun aşaması tespittir (582,2 ms). D3’te duruş öne çıkar (303,8 ms). Toplam P95 her karenin toplam süresinden hesaplanır. Aşama yüzdelikleri toplanamaz.*

| Ölçüm | D3 · E22 + C5W | WS24 · YOLO11n + P28 |
|---|---:|---:|
| Kutu sayısı | 1119 | 714 |
| İz gözlemi | 981 | 634 |
| Kabul edilen maske | 366 | 634 |
| İlk altı bölgeden kabul edilen | 366 | 366 |
| Ek bölgelerden kabul edilen | 0 | 268 |
| Maskeli iz oranı | %37,3 | %100,0 |
| Belirsiz duruş | 442 | 38 |
| Dedektör P95 | 122,9 ms | 582,2 ms |
| Takip ve gri dönüşüm P95 | 6,4 ms | 5,0 ms |
| Duruş P95 | 303,8 ms | 423,1 ms |
| SEG18 P95 | 120,5 ms | 315,6 ms |
| Toplam P50 | 537,6 ms | 1232,7 ms |
| Toplam P95 | 611,3 ms | 1367,7 ms |
| Toplam P99 | 683,9 ms | 1449,8 ms |
| En uzun işlem | 757,1 ms | 1487,7 ms |
| İşleme hızı (kare/sn) | 1,94 | 0,83 |
| 500 ms üzeri | 55/67 | 67/67 |
| Süreç RSS üst değeri | 86,5 MiB | 167,3 MiB |

Dosya okuma ve çözme, tespit, takip, duruş, maske ve sonuç hazırlama süreye dahildir. SSH, sıra bekleme ve çizim hariçtir. İşleme hızı kare sayısının toplam işlem süresine bölümüdür. Oynatma hızı kartın işlem hızını göstermez.

**Maske kapsamı.** WS24 kendi 634 iz gözleminin tamamında maske üretti. Ancak D3’e göre 347 daha az iz gözlemi var. 634/634 oranı görünür tüm hayvanların bulunduğu anlamına gelmez. Dedektör, duruş ağı ve maske bütçesi birlikte değişti. 268 ek maske WS24 koşusunun kendi içindeki sayımdır.

**Duruş ve kimlik.** P28 çıktılarının 413’ü ayakta, 183’ü yatıyor ve 38’i belirsizdi. Bağımsız insan referansı olmadan tespit duyarlılığı, maske IoU, kimlik değişimi ve duruş doğruluğu hesaplanamadı. D3 daha hızlıdır. WS24’ün doğruluk üstünlüğü gösterilmedi.

### Conv4 · O1 üzerinde C7x hızlandırma

20 Aralık 2026’da O1-02 üzerinde ağ erişimi kapalıyken takımın `degerlendir.sh` betiğini çalıştırdık. TI ONNX Runtime 1.15.0 ve AM67A araçları 11_00_06_00 kullanıldı. Conv4’ün **11 işlemi tek TIDL alt grafına** derlendi. Her kırpımda artan zaman damgasını ve sıfırdan büyük alt grafik süresini denetledik. [Ölçüm özeti](docs/conv4-o1.json)

| Çalışma biçimi | Dengeli doğruluk | Doğru | P95 · PNG okumadan karara | P95 · TIDL alt grafı |
|---|---:|---:|---:|---:|
| CPU · önceki jüri koşusu | %81,758 | 418/500 | 14,685 ms | — |
| C7x · INT16 | %81,758 | 418/500 | 12,766 ms | 0,509 ms |

[Resmî çalıştırıcıyla ayrı kontrol](docs/conv4-jury.json) · O1-02 üzerinde `olcum/calistir.py --takim izge` sonucu **basarili**. 500 TIDL çağrısında 79,739 kırpım/sn, uçtan uca P95 12,676 ms, alt grafik P95 0,535 ms. TI bileşenleri kartın sistem paketleri değiştirilmeden geçici dizinden yüklendi. Çalıştırıcı Edge AI paket kaydı ve `/opt/t3-edgeai-env` bulunamadığı uyarılarını verdi. Bu koşu referans imajla birebir eşdeğerlik garantisi vermez.

CPU ve C7x ölçümleri ayrı oturumlarda alındı. İki koşuda da hata matrisi aynıydı. Alt grafik süresi görüntü okumayı, CPU ön işlemesini ve sınıf seçimini dışarıda bırakır. Bu sonuç yalnızca **tek hayvan duruşu** için geçerlidir. WS24 videosu CPU üzerinde çalıştı.

**Derleme ve seçim.** Orijinal ONNX ağırlıkları korundu. Derleme kopyasında ara tensör boyutları ONNX ile çıkarıldı. Kalibrasyon için yalnız eğitim kümesinden 32 kırpım kullanıldı. İlk INT8 emülasyonu 500 kırpımda 417 doğru verdi. Bu sonucu gördükten sonra daha yüksek hassasiyetli INT16’yı denedik. Ayrı 399 doğrulama örneğinde CPU ile INT16 emülasyonunun hata matrisleri eşleşti. Bu nedenle 500 örneklik karşılaştırma kör bir model seçimi deneyi değildir.

**Çalıştırma.** Jüri komutu değişmedi. Sistem Python’unda TI sağlayıcısı ve süre sayaçları varsa betik önce INT16 yolunu dener. Donanım yolu çalışmazsa test baştan CPU’da çalışır. `denetim.json` içindeki `providers` ve `metrics.tidl.calls` alanlarıyla gerçekten kullanılan yolu kontrol edin. 500 donanım çağrısı beklenir. TI çalışma ortamı ve firmware repoya dahil değildir.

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

![Conv4 karışıklık matrisi. Ayakta 273 doğru, 5 hata. Yatıyor 145 doğru, 77 hata.](https://raw.githubusercontent.com/sevketugurel/challenge-01/8d92575a2292502c8da2def5a66f5bdd261ef1da/takimlar/izge/figures/result-01.svg)

*Şekil 4. Her satır bir kaynak sınıfını gösterir. Ayakta sınıfının duyarlılığı %98,20 iken yatıyor sınıfında %65,32’ye düşer. Bu nedenle iki sınıfa eşit ağırlık veriyoruz.*

### Araştırma ve başarısız deneyler

[Dedektör karşılaştırmaları, eğitim eğrileri ve hata analizi](README-D3.md#araştırma-bulguları) önceki deneylerin kendi veri bölümlerini kullanır. Kısmi öğretmen referansında WS10, WS9’a göre dört küçük kutu daha bulurken toplam 89 eşleşme kaybetti. Ayrı bir MobileNetV3 deneyinde öğretmen güveniyle ağırlıklandırma ortak kaybı 0,267621’den 0,276865’e yükseltti. Bu deneylerden WS24 veya P28 için saha puanı türetmedik.

## Demo videosu

[İZGE yarışma demosunu YouTube’da izleyin](https://youtu.be/E7hfipG1nS8)

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

- Tam kare akışında çok ölçekli tespiti, kısa süreli takibi, toplu duruş çıkarımını ve bölge maskelerini O1 CPU üzerinde birleştirdik.
- Aynı kaynak zamanlarını eşleştirerek maske kapsamı, hız ve bellek kullanımını karşılaştırdık.
- Jüri değerlendirmesi için açık kırpımlar, sabit model ve çevrimdışı ARM64 kurulumunu ayrı paketledik.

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
| [Ultralytics YOLO11](https://www.ultralytics.com/license) | WS24 tespiti, araştırma ve otomatik maske önerileri · AGPL-3.0 veya ticari lisans. Özel model ağırlıkları için dağıtım izni bu depoda belgelenmiş değildir. |
