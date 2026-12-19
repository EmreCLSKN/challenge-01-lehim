<p align="center">
  <img src="docs/gemstone-mimari.svg" width="960" alt="Kayıtlı trafik videosu, O1 üzerinde NPU nesne tespiti, CPU takibi ve ilişkileri, komut ve olay çıktısı">
</p>

# Adaptive Edge Intelligence

**Nesneyi bul, kimliğini koru, ilişkisini izle.** T3 Gemstone O1 üzerinde çalışan prototip, kayıtlı trafik videosunu takip kimliklerine ve zamansal ilişki olaylarına dönüştürür. Bir Türkçe takip komutu verildiğinde seçilen nesne ve komutun durumu çıktı videosunda görünür.

## Problem ve kullanım senaryosu

Bir nesne tespit modeli tek karede *ne var?* sorusuna yanıt verir. Trafik videosunda *aynı nesne hâlâ burada mı?* ve *bu iki nesne ne zaman yakınlaştı ya da ayrıldı?* soruları da önemlidir. Bu proje, tek karelik tespitlerden takip kimlikleri oluşturur ve nesne çiftlerinin durumunu kareler arasında taşır. Çıkarım ve kararlar kart üzerinde alınır; bulut hizmetine ihtiyaç duyulmaz.

| Katman | İşlev | Çalıştığı yer |
|---|---|---|
| Algılama | Nesne kutusu, sınıfı ve skoru | O1 hızlandırıcı, TIDL |
| Takip ve nesne belleği | Tespitleri kareler arasında eşler, kimlik ve son görülme bilgisini tutar | O1 CPU |
| İlişki ve olay | Görüntü düzlemindeki yakınlık durumunu izler; `NEAR` ve `SEPARATE` üretir | O1 CPU |
| Komut ve görselleştirme | `ID 2’yi takibe al` gibi tanımlı Türkçe komutları yorumlar; hedefi ve durumu gösterir | O1 CPU |

Örneğin hedef görünmez olduğunda ekrana **“Hedef görünmüyor”** yazılır; komut başka bir kimliğe otomatik aktarılmaz. Bu davranış, nesnenin uzun süreli örtülmeden sonra kesin olarak yeniden tanınacağı anlamına gelmez.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 · **SoC:** TI AM67A (j722s)
- **Çalışma ortamı:** T3 Edge AI, SDK 11_00_00; ONNX Runtime + TIDL
- **Gösterim girdisi:** Önceden kaydedilmiş trafik videosu. Video çözümü ve çıkarım O1 üzerinde gerçekleşir; ekran kaydı yalnızca gösterim içindir.
- **Görüntü boyutları:** Detektör girdisi **416 × 416**; gösterim videosu **480 piksel genişliğinde**. Bunlar ayrı ayarlardır.

## Kurulum ve çalıştırma

Doğrulanmış V10 paketinin ve uyumlu Edge AI ortamının hazır olduğu O1 kartında, V10 klasöründen:

```bash
bash run-o1.sh --frames 200 --stride 1 --dedup off \
  --overlay-width 480 --semantics --prefetch --async-writer \
  --command "ID 2'yi takibe al"
```

Komut, referans kayıt üzerinde çalışır. Başka bir kayıt için `--video /yol/klip.mp4` kullanılır. Konsol olayları, çıktı videosu ve kare bazlı semantik kayıt ayrı üretilir. Bu komut gösterim içindir; temiz kurulum ve jüri çalıştırıcısı henüz doğrulanmadı.

## Model

- **Algılayıcı:** TI Model Zoo YOLOX Nano Lite 416 × 416, ONNX; `ONR-OD-8200-yolox-nano-lite-mmdet-coco-416x416`. [TI AM67A Edge AI model belgeleri](https://software-dl.ti.com/jacinto7/esd/processor-sdk-linux-am67a/11_00_00/exports/edgeai-docs/common/inference_models.html)
- **Eğitim:** Hazır nesne tespit modeli kullanıldı; yeniden eğitim yapılmadı. Komut katmanı kural tabanlıdır, üretken dil modeli değildir.
- **Derleme ve çalışma:** Bu prototip, kart ortamındaki AM67A uyumlu hazır TIDL dosyalarını kullanır. Takip, ilişkiler ve komut ayrıştırma CPU’da kalır.
- **Başarım ölçümü:** Tespit için bağımsız etiketli örneklerde mAP@0.5; takip ve ilişki için kimlik değişimleri ile doğru, yanlış ve kaçırılan olaylar ayrı ölçülmelidir.
- **Veri ve lisans:** Gösterim klibi, jüri test seti veya eğitim verisi olarak sunulmaz. Ayrı test verisinin kaynağı ve hazır modelin dağıtım koşulları teslim paketinde ayrıca belgelenir.

## Sonuçlar

| Fiziksel O1 · V10 · Kayıtlı video | Ölçüm |
|---|---:|
| İşlenen kare | 200 |
| 480 px gösterim açıkken işleme döngüsü | 22,96 kare/sn |
| TIDL’ye atanan detektör düğümleri | 283 / 283 |
| Üretilen çift gözlemi / ilişki olayı | 566 / 12 |

Hız, video işleme döngüsüne aittir; oynatma hızı veya soğuk başlatma süresi değildir. Çift ve olay sayıları doğruluk metriği değildir. `NEAR`, görüntü düzleminde yakınlığı ifade eder; metre cinsinden mesafe ölçümü yapılmaz.

## Demo videosu

YouTube bağlantısı son ekran kaydı yüklendiğinde bu bölüme eklenecek. Gösterimde O1 üzerinde çalışan çıkarım, takip komutu, sarı hedef kutusu ve olay çıktısı yer alır.

## Bu yarışmadaki katkı

Hazır algılayıcıyı değiştirmek yerine, kutu ve sınıf çıktısından **takip edilebilir nesneler ve zamansal ilişkiler** üreten katman geliştirildi. Katkı; nesne belleği, çiftlerin durumunun kareler arasında izlenmesi, Türkçe komutun takip kimliğine bağlanması ve kararların videoda görünür olmasıdır.

## Kullanılan yapay zekâ araçları

ChatGPT; tasarım tartışması, kod taslakları, deney analizi ve dokümantasyon desteğinde kullanıldı.

## Takım ve lisans

- **Proje:** Adaptive Edge Intelligence
- **GitHub:** `iamrecan`
- **Lisans:** Proje kaynak kodu referans reponun lisans koşullarına tabidir; üçüncü taraf model, derlenmiş dosyalar ve medya kendi koşullarına tabidir.
