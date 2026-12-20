# Yerli Yerinde deney kaydı

Bir kiti kontrol etmek için önce referans, sonra yeni bir görüntü gerekir. Değerlendirme birimi bu ikilidir. Uygulama bellekte sakladığı referansı tekrar kullanır. Ölçümde ise her çift için iki görüntü de sıfırdan işlenir.

## Deneyi çalıştırma

Proje klasöründe aşağıdaki komutlar kameraya ve internete gerek duymaz. Modelin ve test setinin yeniden üretilmesi gerekmez.

```bash
python3 src/evaluate.py --backend opencv --test-seti test-seti --sonuc cikti/sonuc.json
python3 tests/sonuc_kontrolu.py cikti --motor opencv --birebir
python3 -m unittest discover -s tests -v
python3 training/compile_tidl.py --dry-run --frames 50
```

[Kaydedilen bilgisayar sonucu](olcum-pc/sonuc.json) ve [tahminler](olcum-pc/ayrinti.json) Windows, Python 3.13.7, NumPy 2.5.1 ve OpenCV 5.0.0 ile üretildi. Kartın Python 3.10 ortamı için çalışma bağımlılıkları ayrıca sabitlendi. ONNX SHA256 değeri `2055544e5d202aefe54167c19bc0b02bbfc76ccea6d04a68c0aed12f40909dc3`.

[TIDL emülasyon kaydı](olcum-pc/tidl-emulasyon.json) derleme seçeneklerini ve CPU ile karşılaştırmayı içerir. [C7x derlemesi](TIDL.md) için üç ardışık havuzlama katmanına geçildi. Önceki tahminlerle tüm 3.456 göz eşleşti.

Fiziksel T3 Gemstone O1 (`Linux/aarch64`, `J722S`, `Ubuntu 22.04.5 LTS`, `t3-gem-o1-edgeai 11.0-3`, temiz `faba859` sürümü) üzerindeki 3 seri turluk doğrulama [olcum-o1/ozet.json](olcum-o1/ozet.json) altındadır. Aynı 288 sabit çift (3.456 göz) üzerinde zorunlu soğuma veya sıcaklık/güç kaydı olmadan seri koşulan 3 turda O1 CPU medyan `83,75` ms (`83,11–85,27`), O1 `TIDL EP` medyan `55,63` ms (`55,52–56,31`, `1,51×` hızlanma) ve yerel kartta internetsiz `olcum/calistir.py` medyan `55,69` ms (`55,67–56,12`, `basarili`, jüri kararı değildir) ölçüldü; tüm 3 turda CPU, TIDL, resmî betik ve PC kaydı arasında `0 / 3.456` göz farkı korundu. Güncel temiz `bcefdda` sürümünün ayrı tek-tur 288 ölçümü (`0 / 3.456` fark, CPU `85,42` ms, TIDL `55,59` ms [`1,54×`], internetsiz resmî `56,34` ms) ile gerçek O1 `240+24` kör sentetik kamera doğrulaması (`0,999234` F1, `239/240` tam, `0/266` yanlış tekil öneri, `24/24` red, aynı kartta `0/2.880` fark) [olcum-o1/BCEFDDA-OZET.md](olcum-o1/BCEFDDA-OZET.md) altındadır. `bcefdda` canlı O1 `TIDL EP` tünelinde basılı A4 altlık ve gerçek parçalarla yapılan kullanıcı gözleminde eksik göz ve takas/taşıma teyit edilse de bağımsız sayısal saha doğruluk kaydı ve yayınlanmış kesintisiz demo videosu henüz yoktur.

## Ölçüm tasarımı

- Dosya yükleme ve JPEG çözme bittikten sonra sayaç başlar. İki görüntünün beyaz dengesi, iki ağ çalıştırması, vektörlerin normalizasyonu ve sınıf kararı ölçülür. İlk beş ısınma geçişi, disk işlemleri, kamera hizalama, arayüz ve düzeltme cümleleri süreye girmez.
- `fps` alanı saniyede işlenen çift sayısıdır. Kamera kare hızı olarak kullanılmamalıdır. Canlı uygulamadaki gönderim sıklığı ve işlem süresi farklıdır.
- Her hata sınıfı için F1, doğru pozitiflerin iki katının tahmin edilen ve gerçek örnek sayıları toplamına bölünmesidir. Ana ölçüt eksik, fazla ve yanlış sınıflarının F1 ortalamasıdır. Normal gözlerle dolu bir kit böylece skoru tek başına belirleyemez.
- Kit düzeyinde en az bir hata varken tüm gözlere normal denirse kaçırılmış kit sayılır. Sağlam bir kitin herhangi bir gözü işaretlenirse yanlış alarm sayılır. Tam eşleşme tüm 12 sınıfın aynı anda doğru bulunmasıdır.
- Piksel karşılaştırması aynı beyaz dengesini kullanır. Ortalama koyulukla doluluğu, ortalama mutlak RGB farkıyla değişimi ölçer. Piksel tabanlı yöntemde yenilenen doğrulama setinin seçtiği doluluk eşiği 0,030, değişim eşiği 0,115’tir. Testte %73,31 makro F1 elde edilir. Önceki 0,035 doluluk eşiği %72,25 F1 vermişti.
- Karşılıklı en yakın eş olan iki parçanın gerçekten takas edildiğine güçlü kanıt varsa gözler ayrıca yanlış olarak işaretlenir. Çapraz uzaklık en fazla 0,08 olmalı ve ikinci en iyi komşu uzaklığı 3 katından en az 0,03 daha yüksek olmalıdır. Birden fazla adayda taşınacak parçayı tahmin etmeye zorlanmaz.

## İlk model ve eşik seçimi

Aşağıdaki tablo ilk deneyin tarihsel kaydıdır. Doğrulama setinin farklı dosya adları taşıyan aynı kareler içerdiğini daha sonra tespit ettik. Yenilenen ayrımdaki sonuçlar bir sonraki bölümde.

96 çizim ve 48 fotoğraf bileşiminden oluşan doğrulama bölümünde her çift hem özgün hem de gölgeli, düşük çözünürlüklü JPEG biçiminde değerlendirildi. Bu yüzden 144 farklı çift için toplam 288 karşılaştırma var. Aynı çiftten gelen iki görünüm bağımsız örnek sayılmaz.

| Aday | En iyi F1 | Kullanım eşiği | Bu eşikte F1 | Kaçan / 216 | Yanlış alarm / 72 |
|---|---:|---:|---:|---:|---:|
| 3.600 adım | %99,06 | 0,20 | %98,63 | 4 | 1 |
| 7.200 adım, ek JPEG ve gölge eğitimi | %98,94 | 0,14 | %98,52 | 4 | 0 |

Atölye senaryosunda hatalı kitin uyarısız geçmesi öncelikli risk olarak kabul edildi. Doğrulamada en çok bir yanlış alarma izin veren eşikler arasından önce kaçırma sayısı en düşük, ardından hata makro F1 değeri en yüksek seçenek seçildi. Bu eşik doğrulama başarımına göre sabitlendi. 3.600 adımlık modelde 0,28 en yüksek F1'i verse de altı kiti kaçırıyordu. Seçilen 0,20 eşiği iki ek hatalı kiti yakaladı. İki adayın farkı küçük, istatistiksel üstünlük iddiası yok.

## Kaynak görüntüsü denetimi

Gray3 arşivindeki 1.734 dosya 1.702 benzersiz gri piksel dizisi içerir. İlk sürüm dosya kimliklerini ayırmıştı. Buna rağmen kullanılan fotoğraflardan sekizinin piksel dizisi hem doğrulama hem test bileşimlerinde yer alıyordu. Temel ağın eğitimi yalnızca prosedürel parçalardan oluştu. Bu sorun eşik seçiminin bağımsızlığını etkiliyordu.

Testteki 288 görüntüyü ve etiketlerini değiştirmeden doğrulama bileşimlerini yeniden ürettik. Doğrulamada kullanılan 456 ve testte kullanılan 912 kaynak dosya arasında aynı piksel dizisi sayısı şimdi **0**. Her özet, çözülmüş 30×30 görüntünün ham baytları üzerinden SHA256 ile hesaplanır. Kaynak dosyanın değişmemesi için arşivin tamamı ayrıca doğrulanır. Farklı açıdan çekilmiş aynı fiziksel parçayı piksel özetiyle ayırmak mümkün değildir.

| Yenilenen doğrulama · 288 karşılaştırma | Eşik | Hata makro F1 | Kaçan / 216 | Yanlış alarm / 72 |
|---|---:|---:|---:|---:|
| İlk sabit 3.600 adımlık model | 0,20 | %98,50 | 6 | 2 |
| 3.600 adım, en fazla bir yanlış alarmla | 0,26 | %98,83 | 7 | 1 |
| 7.200 adım, en fazla bir yanlış alarmla | 0,14 | %98,28 | 6 | 1 |

Sabit modelin sonuçları önceki deneyi tekrar edebilmek için ayrıca tutuldu. İlk hata oranları, görülmemiş saha verisindeki başarı olarak yorumlanmamalıdır. Ayrım denetimi için `python3 -m unittest discover -s tests -p test_kaynaklar.py` komutu aynı piksellerin farklı adlarla tekrarlanmasını ve yetersiz kaynak durumunu sınar.

## Sonuçların okunması

| Gerçek / Tahmin | Uygun | Eksik | Fazla | Yanlış |
|---|---:|---:|---:|---:|
| Uygun | 3096 | 0 | 0 | 0 |
| Eksik | 0 | 108 | 0 | 0 |
| Fazla | 0 | 0 | 108 | 0 |
| Yanlış | 6 | 0 | 0 | 138 |

192 çizim çiftinde 186, 96 fotoğraf bileşiminde 96 tam eşleşme elde edildi. Kaçan üç kit `k069_wrong`, `k117_wrong` ve `k189_wrong`. Diğer üç hatalı göz, birden çok kusur içeren kitlerdeydi. Önceki modelin köşe ve merkez arasında aynı parçayı bazen farklı görmesi, eğitimde eşleri farklı konumlara dağıtmaya ve beyaz kâğıdı sıfıra eşlemeye yol açtı. Aynı test seti ilk sürümde de raporlandı. Geliştirme sonrası yeni ve bağımsız saha verisiyle ayrıca sınanmalıdır.

Düşük çözünürlük, sert gölge ve JPEG sıkıştırma stres sınaması ([olcum-pc/stres.json](olcum-pc/stres.json), `python3 tests/holdout.py --split stress`, 120 çift) güncel beyaz dengesiyle %98,62 hata makro F1, 115/120 tam eşleşme, 1/90 kaçan kit ve 0/30 yanlış alarm verdi.

İlk stres denemesinde 30 sağlam kitten 18'i için yanlış alarm oluştu. Büyütürken doğrusal örnekleme ve dört kenardan aydınlatma düzeltmesi eklendi. Yukarıdaki stres seti bu iyileştirmede kullanıldı. Ardından ağırlıklar ve eşik sabit tutuldu. Yeni parça ve ışık tohumlarıyla oluşturulan [ayrı 120 çift](olcum-pc/ayri-test.json) için `python3 tests/holdout.py --split final` komutu %98,04 hata makro F1, 113/120 tam eşleşme, 2/90 kaçan kit ve 3/30 yanlış alarm verdi. Aynı üreticiyi kullanan bu iki sınama laboratuvar simülasyonudur.

Ayrı bir geometri sınaması için Poppler yüklüyken `python3 tests/optics.py` çalıştırın. Gerçek PDF görüntüsü üzerinde sentetik prova kitleri 640, 800, 1024 ve 1280 piksel genişlikte perspektif, aydınlatma, renk ve JPEG değişimleriyle sınanır. 96 çiftte hizalama sonrası sınıflar doğrudan prova görüntüsüyle aynı kaldı. Bir işareti örtülen 96 kare reddedildi. Bu bir tutarlılık sınamasıdır. Kamera başarısı olarak yorumlanmamalıdır.

Eğitim ve 288 çift verisinden bağımsız 240 özgün prosedürel çift ile 24 olumsuz kontrolde CPU ve TI SDK 11.0 INT16 emülasyonunu karşılaştıran ek kayıt [kör sentetik kamera sınaması raporundadır](kor-kamera/RAPOR.md). Doğrudan taşıma ve takas önerisi eşleştirme kuralının (ikinci nesil `compare()`) bozulma dayanıklılığı ve ayrı 240 çiftlik eylem kıyaslamaları [eylem raporunda](EYLEM.md) ve [eylem-v2.json](olcum-pc/eylem-v2.json) dosyasında kayıtlıdır.

## Eğitim ve testin ayrımı

| Bölüm | Kaynak | Kapsam |
|---|---|---|
| Eğitim | `training/shapes.py` | 0–5999 tohumlu 6000 parça. Geometri, renk, gölge, bulanıklık, dönme, konum ve gürültü çeşitlendirmesi |
| Eşik seçimi | `training/bench.py` ve `training/photo_pairs.py` | 96 çizim ve 48 fotoğraf bileşimi |
| Test | Farklı tohumlar ve kaynak dosyalar | 192 çizim, 96 fotoğraf bileşimi |
| Prova | `model/prova` | Sabit bir kit ve altı senaryo. İstatistiklere katılmaz |

Çizimlerde eğitim ve ölçüm farklı çizim kodu kullanır. Doğrulama için 72–311, test için 336–815 aralığındaki kimlikler kullanılır. Geometrik aileler ve renkler tekrarlanabilir. Bunların tamamı benzersiz ticari ürünler değildir.

Fotoğraflar [Electronics Parts Dataset](https://github.com/praneelchand10/Electronics-Parts-Dataset) içindeki [Gray3.zip](https://github.com/praneelchand10/Electronics-Parts-Dataset/blob/main/Gray3.zip) arşivinden gelir. [Lisans CC0 1.0](https://github.com/praneelchand10/Electronics-Parts-Dataset/blob/main/LICENSE). 1.734 gri tonlu 30×30 dosya üç grupta sıralanır. Grup başına 578 dosya sabit tohumla karıştırılır. İlk 384 konum her sınıfın sabit test havuzudur. Kalan fotoğraflar doğrulama için adaydır. `split_sources`, ham piksel özetleriyle test havuzundaki her fotoğrafı ve tekrarlı adayları dışarıda tutar. Her sınıf için 144 ana fotoğraf ve gerektiğinde kullanılacak 18 ek fotoğraf ayırır. Fiziksel olarak aynı parçanın farklı fotoğraflarının kaynak arşivde bulunması mümkündür. Doğru eşlerde aynı fotoğrafın farklı dönüşümleri kullanılır. Yeni parçanın yeni kamera çekimindeki genellemesi ölçülmez. Bileşimler gerçek kit çekimi değildir.

## Yeniden üretim

Python 3.13 ve ayrı bir eğitim ortamında `python -m pip install -r training/requirements.txt` kullanın. Eğitimde CUDA destekli PyTorch 2.11.0 kullanıldı. Yeniden eğitim ve dışa aktarım donanım, yazıcı ve kütüphane sürümlerine göre küçük farklılıklar gösterebilir. Bu örnek mevcut dosyaları korur. İndirilen kaynak ZIP dosyasını proje klasörü dışında tutun. Örnekteki `/veri/Gray3.zip` yerine kendi dosyanızın yolunu yazın.

```bash
python training/train.py --steps 3600 --output cikti/deney/yerli-yerinde.onnx
python training/train.py --steps 7200 --camera-aug --output cikti/deney/ad_kamera.onnx
python training/bench.py val --out cikti/deney/dogrulama
python training/photo_pairs.py /veri/Gray3.zip cikti/deney/dogrulama val
python training/calibrate.py cikti/deney/dogrulama
python training/calibrate.py cikti/deney/dogrulama --model cikti/deney/ad_kamera.onnx
python training/bench.py test --out cikti/deney/test
python training/photo_pairs.py /veri/Gray3.zip cikti/deney/test test
python src/evaluate.py --test-seti cikti/deney/test --sonuc cikti/deney/sonuc.json
```

Kalibrasyon ve ölçüm varsayılan olarak teslim edilen `model/yerli-yerinde.onnx` ağını kullanır. Yeniden eğitimi karşılaştırmak için ölçüm komutuna `--backend opencv --model cikti/deney/yerli-yerinde.onnx` ekleyip ayrı bir sonuç dizini seçin. TIDL derlemesi aynı ağırlıklardan yapılmalıdır.

Aynı tohum ve eğitim komutuyla 3.600 adım bir kez daha çalıştırıldı. CUDA üzerinde ortaya çıkan dosyanın SHA256 özeti farklıydı. Aynı 0,20 eşiğiyle 281/288 tam eşleşme ve %99,17 hata makro F1 ölçüldü. Bu nedenle yarışmada ağı baştan eğitmeden paket içindeki sabit ağırlıkları kullanın.

## Aynı sınıftan farklı parçalar

Bir kiti belirli bir örnekle karşılaştırmakla bir sınıfın tüm örneklerini eşdeğer kabul etmek farklı ölçütlerdir. İkinci durumu sınamak için [ek deney](../tests/farkli_kare.py) hazırlandı. Bu deneye ait 72 bileşim, 288 çiftlik ana ölçüme katılmadı. Kaynak havuzu ortaktır.

- Gray3 test havuzundan her sınıf için 360 benzersiz piksel dizisi ayrılır. Bir fotoğraf bu ek deneyde en fazla bir kez kullanılır.
- Her kitte altı dolu göz ve altı boş göz vardır. Referansta her sınıftan iki parça yer alır. Aynı sınıfı gösteren iki farklı fotoğraf, görünümleri farklı olsa bile doğru eş kabul edilir.
- [Deney sonucunda](olcum-pc/farkli-kare.json) hata makro F1 değeri %72,95 oldu. Hatalı 54 kitin hepsi uyarı aldı. Sağlam 18 kitin tamamında en az bir yanlış alarm çıktı. Bir kit için bile 12 gözün tümü doğru sınıflandırılamadı.

Bu nedenle bir gözde farklı kasa veya boyutları kabul eden bir üretim hattında her çeşidi aynı referansla denetlemeyin. Operatöre yanlış `KİT TAMAM` vermemek için karar eşiği (`0,20`) gevşetilmez; her üretim varyantı için ayrı referans alın ve [saha protokolüyle](SAHA.md) gerçek alarm oranını ölçün. Bu deneme yalnızca görsel eşleştirme sınırını gösterir. Bileşenin elektriksel değerini belirlemez.

Çalıştırmak için yukarıda bağlantısı verilen Gray3 arşivini kullanın.

```bash
python3 tests/farkli_kare.py /veri/Gray3.zip
```

## Saha sınırları

Bir gözde bir parça, mat açık zemin ve göz sınırından uzakta parça yerleşimi beklenir. Aynı kasadaki iki bileşenin elektriksel değerini veya iç arızasını tanımaz. Benzer renk ve şekiller, yansıma, saydam nesneler ve üst üste parçalar hata oluşturabilir. Görsel karar operatöre öneridir. [Saha ölçümü](SAHA.md) için yeni ve kişisel veri içermeyen çekimler kullanın.
