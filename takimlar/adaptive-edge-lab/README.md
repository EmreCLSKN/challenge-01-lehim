# Adaptive Edge Intelligence

T3 Gemstone O1 üzerinde kayıtlı trafik videosundan araç tespiti, komutla hedef seçimi ve örtülme sonrası takip.

## Problem ve kullanım senaryosu

Bir tespit kutusu yalnızca o kareyi anlatır. Bir araç ağacın arkasından çıktığında ise komutun hangi araca ait olduğunu korumak gerekir. Sistem, detektörün gözlemlerinden takip kimliği üretir. Hedef kısa süre görünmezse kutu uydurmaz; yakın çevredeki gerçek adayları görünüm, konum ve hareket bakımından karşılaştırır. Aday belirsizse yeniden bağlamaz. İç takip kimliği değişebilir, seçilen hedefin kimliği ekranda ayrı tutulur.

## Donanım düzeneği

T3 Gemstone O1, TI AM67A (j722s), T3 Edge AI SDK 11_00_00 ve ONNX Runtime TIDL. Bu deneyde giriş, kartta çözülen kayıtlı videodur. Canlı kamera testi ya da harici GPU kullanılmadı. Kaynak 24 kare/sn; her dört kareden biri işlendi. Tespit her örnek karede tam görüntü ve iki kırpımda çalıştı.

## Kurulum ve çalıştırma

Kartta SDK ve yetkili TIDL çalışma ortamı hazır olmalıdır. C++ yardımcılarını derlemek için `g++`, kart üzerinde görüntü işleme için mevcut Python/OpenCV/NumPy gerekir. Jüri için E30 ONNX/TIDL çalışma zamanı `model/` altında yer alır. Demo için ayrıca aynı ham video ve manifestli kart paketi gerekir; bunlar jüri değerlendirmesi için gerekli değildir.

```bash
cd takimlar/adaptive-edge-lab/src
# Bu dosya örnek klibin birebir kopyası olmalı; runner SHA-256 doğrular.
cp /yol/marek_source.mp4 .
bash run-template-ab.sh /yol/Gemstone_VD02_Epoch30_AM67A.zip
```

`TREE_AB_RESULT` iki koşunun kart FPS’ini, takip karelerini ve yeniden eşleşmelerini bildirir. İki koşunun ham detektör sonuçları uyuşmazsa karşılaştırma başarısız sayılır. `DRAW_COMMAND` doğrulanmış kart kaydından videoyu ayrıca üretir; çizim ve MP4 yazımı hız ölçümüne dahil değildir.

Bu komut kart demosunu tekrarlar; iki komut demo klibindeki 7. ve 120. örnek karede önceden zamanlanmıştır. Tıklama ve sesli giriş henüz bağlı değildir. Komutun zamanı ve seçim bölgesi önceden tanımlıdır; tespit, hedef seçimi ve yeniden eşleşme kartta hesaplanır. Jüri için ayrı `degerlendir.sh` girişi, videoyu, demo komutlarını ve takip aşamasını kullanmadan bağımsız görüntüler üzerinde üç görünümlü tespiti ölçer. Her görüntüde gerçek ONNX/TIDL çıkarımıyla `sonuc.json` üretir. Kurulum koşulları için [model](model/README.md) ve [test seti](test-seti/README.md) belgelerine bakın. Bağımsız jüri ölçümü ile aşağıdaki kart demosu birbirinden ayrı deneylerdir.

## Model

- **Mimari:** YOLOX Nano Lite 416 × 416 tabanlı VD02 E30; dört araç sınıfı: otomobil, van, kamyon ve otobüs.
- **Model biçimi:** ONNX ve AM67A için derlenmiş TIDL INT8 çıktıları. Kartta çalışan ONNX’in SHA-256 değeri: `17c3485cc5d9271e8baa2d3e1c0e8086f9ff829708a593b58e8326d6d5ec4df1`.
- **Görev türü:** Nesne tespiti, seçili araç takibi, görüntü düzleminde nesne ilişkileri.
- **Başarım metriği ve gerekçesi:** Jüri betiği, test setinde bulunan sınıflar için IoU ≥ 0,50 eşiğinde VOC all-point AP ortalaması üretir; COCO mAP50–95 ya da takip doğruluğu değildir. Bu A/B testinin metriği, komut sonrası hedef gözlemi bulunan kare sayısıdır. Takip sürekliliğini karşılaştırır; bağımsız etiket olmadan kimlik doğruluğu, recall veya mAP ölçmez.
- **Eğitim verisi ve süreci:** TI YOLOX Nano Lite 416 tabanını [VisDrone](https://github.com/VisDrone/VisDrone-Dataset) üzerinde dört araç sınıfına (otomobil, van, kamyon, otobüs) göre ince ayarladık. Kartta kullandığımız kontrol noktası 30. epoch (VD02 E30). Eğitim ve INT8 kalibrasyon görüntülerini repoya koymadık.
- **Test verisi:** 55 saniyelik [Marek Nanz yol klibi](https://www.pexels.com/video/drone-footage-vehicles-on-country-road-7463503/), 330 örnek kare. Demoda kullanıldı; bağımsız etiketli jüri seti değildir. Demoda kullanılan yerel video kopyasının SHA-256 değeri: `931ff3617584ff53691fb55cb6c2d041232fc093bee05fd1f611fff3f8737baf`.
- **Hızlandırıcıya derleme:** TIDL tools 11_00_06_00. Tespit grafiği hızlandırıcıda; aday eşleme, takip, ilişki, komut ve küçük C++ görünüm şablonu O1 CPU’sunda.
- **Model dosyaları:** `model/Gemstone_VD02_Epoch30_AM67A.zip` yalnızca ONNX ve dört TIDL çalışma zamanı dosyasını içerir. ZIP SHA-256: `00191bee78c94312b356373c57fd23b1ffc18c29c51e93fe52b069497c913f8e`.

## Detektör geliştirme: Relay'den E30'a

İlk yolumuz kendi **Grid96 Relay‑416** detektör adayımızdı. Adayı geliştirip eğittik ve COCO val2017’nin 5.000 görüntüsünde ölçtük: FP32 ONNX için **35,08 AP@[.50:.95]**. Bu bir COCO detektör deneyi; aşağıdaki kart sonuçlarıyla aynı model, veri veya ölçüm değildir.

Relay’i AM67A’ya taşırken SiLU’nun **Conv → Sigmoid → Mul** örüntülerinde derleme ve çalışma zamanı sorunları gördük. Sonraki denemelerde bazı INT8 derlemeleri ve izole alt grafikler çalıştı, fakat tam Relay grafiğinin fiziksel kartta referans çıktısını koruduğunu doğrulayamadık. Relay’i araştırma hattında bıraktık; yarışma demosunda kartta doğruladığımız TI tabanını ince ayarlayıp E30’u kullandık. **272/272 offload Relay’e değil E30’a ait.**

## Değerlendirme metrikleri

| Ölçüm | Ne anlatıyor? |
|---|---|
| **AP@0.50 (jüri tespit testi)** | Bağımsız etiketli görüntülerde, IoU ≥ 0,50 ile eşleşen kutulardan testte bulunan sınıfların VOC all-point AP ortalaması. COCO AP@[.50:.95] ve takip doğruluğuyla doğrudan kıyaslanmaz. |
| **Komut sonrası takip gözlemi** | Aynı kart klibinde seçili hedef için takip çıktısı gelen kareler. Kimlik doğruluğu veya bağımsız recall değildir. |
| **FPS ve gecikme** | Uçtan uca örnek-kare işleme hızı ile belirli aşamaların gecikmesi ayrı raporlanır. Aşağıdaki FPS önizleme, çizim ve video yazımı olmadan ölçüldü. |
| **TIDL kapsaması** | Kart logundaki atanan/toplam detektör düğümü; doğruluk ölçüsü değildir. |

Jüri için ayrı [Open Images doğrulama alt kümesi](test-seti/README.md) repoda: **8 görüntü, 12 insan etiketli kutu**, dört sınıf. Küçük ve ağırlıklı olarak yer kamerası görüntüleridir; takip metriği veya geniş drone genellemesi değildir. Bu setle E30 CPU tanı çalışması 24 gerçek ONNX çağrısını tamamladı; **çevrimdışı O1 jüri AP skoru henüz ölçülmedi**.

## Sonuçlar

| Fiziksel O1, aynı klip ve aynı iki komut | Şablon kapalı | Şablon açık |
|---|---:|---:|
| İşleme hızı, çizim hariç | 11,997 FPS | 11,897 FPS |
| Komut sonrası takip gözlemi | 58 / 323 kare | 272 / 323 kare |
| TIDL çağrısı | 990 | 990 |
| TIDL’ye atanan model düğümü | 272 / 272 | 272 / 272 |

Şablon katmanı kartta ortalama **0,337 ms/kare** sürdü (p95: **1,694 ms**). İlk hedef 13,33 sn’de; 20,00 sn’de verilen ikinci komutun hedefi 22,33 sn’de gözlenen bir kutuyla yeniden eşleşti. İç izler sırasıyla 2→11 ve 10→16 olarak değişirken hedef kimlikleri 2 ve 10 kaldı. Şablon açık ayrı tekrarda **11,793 FPS** ve aynı **272/323** takip gözlemi elde ettik. Bunlar tek klibin kart A/B ölçümleridir; bağımsız jüri skoru değildir.

## Demo videosu ve proje sayfası

[T3 Gemstone O1 kesintisiz, sessiz ekran kaydı (YouTube)](https://youtu.be/1mjx-Fm2TYs)

[EMRET araştırma sayfası](https://gemstone-arastirma-vd02.iamrecan.chatgpt.site): tasarım kararları, deney geçmişi ve anlatımlı gösterim. Resmî kart demosu yukarıdaki sessiz kayıttır.

## Bu yarışmadaki katkı

Üç görünümlü tespiti, nesne belleğini, takip komutunu ve örtülme sonrası yeniden eşlemeyi tek kart üzerinde birleştirdik. C++ yardımcıları ve geometrik aday eleme, üç görünümden vazgeçmeden takip hattının maliyetini düşürür.

## Kullanılan yapay zekâ araçları

ChatGPT; tasarım tartışması, kod taslakları, test analizi ve dokümantasyonda kullanıldı.

## Takım ve lisans

- **Takım:** Adaptive-Edge-Lab
- **Takım kaptanı:** `iamrecan`
- **Lisans:** Proje kaynak kodu için [referans depo lisansı](LICENSE). Üçüncü taraf temel model, veri, SDK ve medya kendi lisanslarına tabidir. Modelin kökeni [TI Edge AI Model Zoo](https://github.com/TexasInstruments/edgeai-modelzoo#license), eğitim verisi yukarıdaki VisDrone bağlantısıdır. Demo videosunun kendisi ve eğitim/kalibrasyon görüntüleri repoda değildir.

Bu sürümdeki açık kontroller için [jüri ön kontrol notu](docs/juri-kontrol.md).
