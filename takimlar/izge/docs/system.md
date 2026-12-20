# Bir ahır görüntüsü İZGE’de nasıl işlenir?

[Takım ve proje](../README.md) · [Kurulum ve çalıştırma](../README.md#kurulum-ve-çalıştırma) · [Model dosyaları ve özetleri](../model/README.md)

Ekrandaki kutu hayvanın konumunu, numara son karelerde hangi izin takip edildiğini, duruş etiketi ise kutunun içindeki hayvanın nasıl göründüğünü gösterir. İki hayvan birbirini örttüğünde takip sistemi numaraları karıştırabilir. Böyle bir durumda doğru bir duruş tahmini bile yanlış hayvanla ilişkilendirilebilir.

<a id="two-ways-into-the-system"></a>

## İki ayrı ölçüm neyi gösteriyor?

| Girdi | Ölçülen özellik | Kanıt ve sınırlar |
|---|---|---|
| Kayıtlı ahır videosu | O1, video oynarken görüntüleri işleyip sonuç gönderebiliyor mu? | D3 gösteriminin kare sayıları, işlem süreleri ve ekran güncellemeleri incelenebilir. Kaynak kayıt ile Student E22 ve C5W ağırlıkları özeldir. |
| Açık veri kümesinden 80 × 80 piksellik kırpımlar | Hayvanın yeri bilindiğinde sınıflandırıcı ayakta duran ve yatan hayvanları ayırt edebiliyor mu? | [500 kırpım](../test-seti/README.md), Conv4 ağırlıkları, [değerlendirme kodu](../src/evaluate.py) ve karışıklık matrisi kullanılarak jüri puanı yeniden hesaplanabilir. |

İsteğe bağlı [A0 deneyi](../src/README.md) tek görüntüde YOLOX ile Merkez’in kutu önerilerini birleştirir. Conv4 bu kutulardan kırpılan görüntüleri sınıflandırır. Bu üçüncü deney ek model dosyaları gerektirir. Dedektörün işlem süreleri [önceki CPU çalışmasında](README.md) yer alır.

<a id="what-happens-on-the-board"></a>

## O1 kartı görüntüyü nasıl işler?

![O1 üzerinde kayıtlı bir kareden Student E22 ile tespite, iz eşleştirmeye ve C5W ile duruş güncellemelerine uzanan işlem sırası. Mac sonuçları ekrana çizer.](o1-flow.svg)

*Şekil 1. D3 gösteriminde kutu, iz ve duruş bilgilerini O1 hesaplar. Mac aynı kayıt üzerindeki ilgili kareyi seçip sonuçları gösterir. Kart süresi ağ aktarımı ve çizimden önce sona erer.*

1. **Kareyi seçme.** O1, saniyede 10 kare içeren kayıtta o anki oynatma zamanına ilerler. Bir işlem uzadığında aradaki kareler atlanabilir. Böylece gösterge paneli oynatma zamanına yakın kalır, ancak kısa olaylar gözden kaçabilir.
2. **Hayvanları bulma.** Student E22, 512 × 288 piksellik gri tonlu görüntüyü işler. Çıktıdaki 64 × 36 hücreli ızgarada bir güven kanalı ve kutu için dört kanal bulunur. Kod, puanı en az 0,30 olan adayların merkezlerini ve boyutlarını hesaplar, ardından yinelenen kutuları eler. Bir hayvanın kutusu bulunamazsa duruş sınıflandırıcısına uygun bir kırpım ulaşmayabilir.
3. **Kutuları izlerle eşleştirme.** Takip sistemi her izin hızından yararlanarak sonraki kutusunu tahmin eder. Kutu çiftlerini kesişim alanının birleşim alanına oranına (IoU) göre sıralar. İlk geçişte, kalan adaylar arasından IoU değeri en yüksek ve en az 0,20 olan çifti seçer. Her kutu ve iz en fazla bir eşleşmeye katılır. Duruş aşamasına geçmek için iz toplamda en az iki kez tespitle eşleşmiş ve o anki karede de görülmüş olmalıdır. İz numaraları geçicidir.
4. **Duruşu tahmin etme.** C5W, uzun kenarı 80 piksele sığdırılmış gri tonlu kırpımı alır. Kırpım 80 × 80 piksellik alanda ortalanır, boşluklar 127 değeriyle doldurulur. Kart, yeni doğrulanan izin duruşunu hemen hesaplar. Bir süre görünmeyen iz geri döndüğünde D3 önce eski duruşu ve geçmişi siler, sonra yeni tahmin üretir. Diğer izlerin güncellemelerini işlenen üç kareye dağıtır.
5. **İz geçmişini güncelleme.** Duruş tahmininin güveni 0,85'in altındaysa kart gözlemi belirsiz olarak işaretler. Bu eşik ekrandaki etiketi belirler. Deneysel hareket kuralı için tutulan iz geçmişi daha düşük güvenli gözlemleri de içerebilir.
6. **Sonucu gösterme.** O1, kaynak kare numarasını ve sonuçları gönderir. Mac, kaydın kendi kopyasından ilgili kareyi okur ve kutuları, iz numaralarını, duruş etiketlerini ve ölçümleri çizer. O1'de süre ölçümü okuyucu ilerlemeden önce başlar ve kareye ilişkin karar verildiğinde biter. Veri aktarımı ve çizim bundan sonra gerçekleşir. Bu gösterimde ONNX Runtime’ın CPU sağlayıcısı kullanıldı.

<a id="what-crosses-the-device-boundary"></a>

### Karttan ekrana hangi bilgiler aktarılır?

Kart ve görüntüleyici aynı kaynak kaydı ve çalışma ortamı bildirimini kontrol eder. Görüntüleyici, güncellemeleri kabul etmeden önce kartın bildirdiği çalıştırma sağlayıcısını, kaynağı ve akış sürümünü doğrular. Her sonuçta artan bir kaynak kare numarası, zaman bilgisi, izlerin durumu ve süre ölçümleri bulunur. Sonuç akışında görüntü pikselleri taşınmaz. Ardışık iki işlem arasında çok sayıda kare atlansa bile görüntüleyici bu numara sayesinde kutuyu doğru kare üzerine çizebilir.

| Sayaç | Birim | Nasıl ilerler? |
|---|---|---|
| Kaynak kare numarası | Girdi karesi | Oynatma zamanına bağlıdır. Bir adımda birden fazla kare ilerleyebilir. |
| İşlem adımı | Tamamlanan kart işlemi | D3 bir kareyi işlediğinde bir artar. |
| Duruş tahmininin yaşı | İşlem adımı | Önceki puan yeniden kullanıldığında bir artar. C5W yeni tahmin ürettiğinde sıfırlanır. |

Kaynak zamanı ilerlemezse veya iki gözlem arasındaki fark yarım saniyeyi aşarsa yeni bir gözlem dizisi başlar. Bu kayıtta kart tek bir dizide kaldı. Kaynak karesi güncel olsa bile ekrandaki duruş daha önceki bir adımdan gelebilir.

<a id="one-track-over-four-steps"></a>

### Bir hayvanı dört adımda izleme

**Açıklayıcı örnek.** Buradaki puanlar zamanlamayı anlatmak için seçildi. Gerçek deney ölçümleri aşağıdaki ayrı bölümde veriliyor. İşlem adımları sıfırdan başlar ve sayaç işlem sonunda artar. 7 numaralı iz ilk kez 2. adımda görülsün. 3. adımda ikinci kez eşleşince iz doğrulanır. Sonraki güncellemeleri `track_id % 3 == step % 3` koşulu belirler.

| İşlem adımı | Güncelleme nedeni | Duruş bilgisi | Ekran etiketi |
|---:|---|---|---|
| 3 | Daha önce puan hesaplanmadı | Yeni tahmin, ayakta, 0,82 | Belirsiz |
| 4 | 7 ve 4 sayılarının 3 ile bölümünden kalan 1 | Yeni tahmin, yatıyor, 0,91 | Yatıyor |
| 5 | Kalanlar farklı | 4. adımdaki tahmin | Yatıyor |
| 6 | Kalanlar farklı | 4. adımdaki tahmin | Yatıyor |

Sıradaki güncelleme 7. adımdadır. Bu sırada kutu hareket edebilir ve duruş tahmini önbellekten gelebilir. Görüntüleyici tahminin yaşını işlem adımı cinsinden gösterir. Atlanan kaynak kareleri güncelleme sırasını ilerletmez.

<a id="how-the-recorded-run-used-the-cache"></a>

### Gösterimde önbellek nasıl kullanıldı?

Görünür ve doğrulanmış her iz, işlendiği her karede bir gözlem oluşturur. Kart, 280 karede 4.449 iz gözlemi kaydetti.

| Duruş bilgisinin kaynağı | Gözlem sayısı | Dağılım |
|---|---:|---|
| Yeni C5W hesabı | 1.710 | 333 yeni veya geri dönen iz, 1.377 zamanlanmış güncelleme |
| Önbellekten alınan tahmin | 2.739 | 1.444 tahmin bir adım, 1.295 tahmin iki adım önce hesaplandı |

Aynı hayvan birden fazla gözlem oluşturabilir. Bu toplamı hayvan sayısı veya bağımsız etiketli örnek sayısı olarak kullanmak örneklem büyüklüğünü olduğundan fazla gösterir.

<a id="why-the-counters-differ"></a>

### Kart ve ekran sayaçları neden farklı?

Kaynak kareleri sıfırdan başladı ve son kare numarası 778 oldu. Kart bu 779 konumun 280'ini işledi, 499'unu atladı. 78,09 saniyelik kart süresinde saniyede ortalama 3,59 kare işledi. Alıcı 280 sonucun tamamını aldı. 77,8 saniyelik ekran kaydındaki 778 karede 278 farklı güncelleme görüldü. Saniyede 10 kare değeri ekran kaydının örnekleme hızını ifade eder.

İşlenen 280 kareyi kart süresine göre küçükten büyüğe sıraladığımızda 266. değer 332,74 ms oldu. Bu değer 95. yüzdeliği (P95) verir. En uzun işlem 440,62 ms sürdü ve 500 ms'nin altında kaldı. Atlanan karelerin işlem süresi ölçülmedi. Doğrulanmış bir acil durum örneği yoktu ve test sinyali kapalıydı. Bu gösterimden acil durum yakalama veya yanlış alarm oranı çıkarılamaz.

<a id="how-to-audit-the-score"></a>

## Jüri puanını doğrulama

![Conv4 model seçimi, girdi tensörü ve her gerçek sınıf ile tahmin çifti için örnek sayıları](jury-flow.svg)

*Şekil 2. Model seçimi doğrulama kümesinde yapılır. Sabit ağırlıklarla gerçekleştirilen jüri testi 500 kırpımı sınıflandırır. Matrisin her satırı bir gerçek sınıfa, her sütunu bir tahmine karşılık gelir.*

**Model seçimi.** [Eğitim kaydı](../training/README.md) oturumların nasıl ayrıldığını ve yakın tekrarların nasıl elendiğini açıklar. 26.366 parametreli Conv4, AdamW ve 64 örneklik gruplarla sekiz dönem eğitildi. Doğrulamadaki dengeli doğruluğa göre dördüncü dönem seçildi ve model ONNX opset 13 biçimine aktarıldı. Değerlendirme sırasında ağırlıklar sabit kalır.

**Girdi ve karar.** [Çalıştırma betiği](../degerlendir.sh) değerlendirme kodunu başlatır. Kod, puanlamadan önce model dosyasının özetini doğrular. [PNG okuyucu](../src/gray_png.py) 8 bitlik gri tonlu kırpımları okur. [Ön işleme](../src/preprocessing.py) her `x` piksel değerini `(x - 127.5) / 127.5` ile normalleştirir. Modelin girdi tensörü `[1, 1, 80, 80]` boyutundadır. [Sınıflandırma kodu](../src/posture.py) iki ham puanın da sonlu olduğunu doğrular, softmax uygular ve en büyük olasılığa karşılık gelen sınıfı seçer. Sınıf sırası `ayakta` ve `yatiyor` şeklindedir. Jüri testinde her örnek için bir sınıf seçilir.

**Çıktılar.** [Doğrudan değerlendirme adımlarını](../README.md#kurulum-ve-çalıştırma) boş bir çıktı dizininde çalıştırın. Yeni bir ölçümü karşılaştırmadan önce şu değerleri kontrol edin.

| Dosya | Beklenen değer | Anlamı |
|---|---|---|
| `sonuc.json` | `ornek_sayisi = 500`, `metrik_degeri = 0.81758` | İki sınıfın duyarlılıklarının eşit ağırlıklı ortalaması, beş ondalık basamağa yuvarlanmış |
| `denetim.json` | `metrics.confusion = [[273, 5], [77, 145]]` | Satırlar gerçek sınıfları, sütunlar tahminleri gösterir |
| `denetim.json` | `metrics.macro_f1 = 0.8245` | İki sınıfın F1 puanlarının ortalaması |

**Hataların yorumu.** Sınıflandırıcı 500 kırpımın 418'inde doğru tahmin üretti. Ayakta duran 278 hayvanın 273'ünü, yatan 222 hayvanın 145'ini doğru sınıflandırdı. Dengeli doğruluk `(273/278 + 145/222) / 2` ile hesaplanır. Toplam 82 hatanın 77'sinde model, yatan hayvanı ayakta olarak sınıflandırdı. Saha değerlendirmesinde tam karede kaçırılan hayvanlar ve bulunmuş hayvanların duruş hataları ayrı sayılmalıdır.

İki O1 kartı aynı 500 girdide aynı sınıf sayılarını verdi. Kırpım başına P95 süreleri sırasıyla 14,62 ve 14,68 ms idi. Bu süreler PNG dosyasının okunmasından sınıf seçimine kadar geçen zamanı kapsar. Oturum oluşturma süresi ölçüme girmez. D3'te ise okuyucu, dedektör, takip ve kare kararı birlikte ölçülür. Bu yüzden iki süreyi doğrudan karşılaştırmak yanıltıcı olur.
