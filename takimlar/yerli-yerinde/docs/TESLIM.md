# Yerli Yerinde için teslim ve canlı gösterim

Bireysel başvuru · T3 Gemstone Challenge 2026–2027 · Tema 1, Edge AI

## Başvuru metni

**Yerli Yerinde — Tek örnekten montaj kontrolü**

Bir montaj kitindeki iki parça yer değiştirdiğinde kutudaki parça sayısı değişmez. Yerli Yerinde, doğru dizilimi bir kez görür. Sonraki kitlerde 12 gözü aynı anda denetler, hatalı gözleri işaretler ve eşleşme açıksa hangi parçaların yer değiştirmesi gerektiğini söyler. Bunun için sıfırdan eğitilen 35.936 parametreli bir ağ, bir kamera ve A4 altlık kullanılır. Hedef, hizalama ve çıkarımın tümünü T3 Gemstone O1 üzerinde çevrimdışı yürütmektir.

## Teslim sırası

**Son tarih 20 Aralık 2026 saat 23.59 TSİ.** Liste 14 Aralık tarihli v1.3 şartnamesini esas alır. [Resmî teslim bilgileri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation) ve [referans depo](https://github.com/t3gemstone/challenge-01) ile birlikte kontrol edin.

1. Bireysel başvuru için [forum](https://community.t3gemstone.org) profilini ve KYS kaydını tamamlayın. Forum profil bağlantısını form için hazırlayın. 18 yaşından küçük katılımcılar için veli onay formu gerekir.
2. Resmî fork içinde yalnızca `takimlar/yerli-yerinde/` yolundaki dosyaları değiştirin. Kod, ağırlıklar, test seti, lisanslar ve deney kaydı aynı dalda olmalı. Yerel verileri, kişi adlarını, erişim bilgilerini ve özel kamera kayıtlarını eklemeyin.
3. Repo kökünde `python3 olcum/kontrol.py --takim yerli-yerinde` çalıştırın. O1 üzerinde [referans ortamı](O1.md) doğrulayıp `sudo python3 olcum/calistir.py --takim yerli-yerinde` çalıştırın. Sonuçta `basarili` durumunu kontrol edin.
4. [Saha deneyi](SAHA.md) ile gerçek hata ve yanlış alarm sayılarını kaydedin. Kullanılan motoru ve varsa hızlandırılan katmanları kanıtlarıyla belirtin. [Proje sayfasına](../README.md) kart sonuçlarını ve video bağlantısını ekleyin.
5. **Ana depoya pull request (PR) açın.** Şartname v1.3, madde 4, sayfa 3 bu adımı değerlendirme için şart koşuyor. Kaynak dal kişisel fork’un `main` dalı, hedef `t3gemstone/challenge-01` deposunun `main` dalı olmalı. Değişiklik listesini, otomatik denetimi ve PR bağlantısını kontrol edin.
6. Fork ve YouTube bağlantılarını başvuru formuna ekleyerek teslimi tamamlayın. İstenen alanlar görünmüyorsa başlık alanını değiştirmeden organizasyona sorun. PR, form tesliminin yerine geçmez.

## Tek çekim için 65 saniyelik akış

Yeni parçalar seçin. Kamera kadrajını kişilerden, özel belgelerden ve oturum bilgilerinden arındırın. Eğitim, test ve demoda 18 yaş altına ait hiçbir kişisel veri kullanmayın (madde 8, sayfa 8). Görüntüyü kesmeden O1’i, kamerayı, basılı altlığı ve canlı sonucu birlikte gösterin. Önerilen cümleler gerçek uygulamanın verdiği sonuçlarla uyumlu olmalı.

| Süre | Yapılacak işlem | İzleyicinin kontrol edebileceği sonuç |
|---|---|---|
| 0–9 sn | “Sayı doğru. Peki her parça yerli yerinde mi?” Kartı, kamerayı ve dizili kiti gösterin. | Canlı USB kamera, kullanılan motor ve anlık süre görünür. |
| 9–18 sn | Bir gözü boş bırakıp **Referans Al** düğmesine basın. | Referans işaretlenir. Dizilim sabitken 12 göz uyumludur. |
| 18–31 sn | Görsel olarak farklı A2 ve B3 parçalarını değiştirin. | Toplam sayı sabit kalır. İki göz işaretlenir ve takas önerisi görünür. |
| 31–41 sn | Öneriyi uygulayın. | Hareket sırasında eski karar silinir. El çekilince kontrol yenilenir. |
| 41–54 sn | Dolu bir gözden parçayı alıp boş göze taşıyın. | Eksik ve fazla gözler birlikte belirir. |
| 54–65 sn | Parçayı geri koyup son kararı gösterin. | Yeni eğitime gerek kalmadan aynı referansla düzen tekrar kontrol edilir. |

[Şartnamede](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation) canlı çalışma için 30–90 saniyelik, kesintisiz ve kurgusuz bir YouTube videosu istenir. Video liste dışı veya herkese açık olabilir. Sentetik prova ve bilgisayar ölçümleri canlı kart gösteriminin yerini tutmaz.

## Uzaktan kart kullanımı

Uzaktan kart talebi için proje adını ve bireysel katılımı belirterek [destek adresine](mailto:support@t3gemstone.org) başvurun. Paylaşımlı kartta sistem paketlerini, imajı ve overlay ayarlarını değiştirmeyin. Adres, oturum bilgileri ve erişim anahtarları yalnızca katılımcıda kalmalıdır.

Şartname v1.3 sayfa 6 kendi düzeneğini gerektirir. [Organizasyonun forum yanıtı](https://community.t3gemstone.org/t/demo-videosu-hakkinda-sorum/1058) uygun projelerde uzaktan demoya izin veriyor. Kameradan SSH ile kare iletme düzeni için önceden yazılı teyit alın. En doğrudan gösterim kendi O1 kartınıza bağlı USB kamerayla yapılır. Final için kendi kartınız ve donanımınız gerekir.

## Final takvimi

Şartname v1.3, madde 2 ve 6 uyarınca 10 finalist 27 Aralık 2026’da açıklanır. Güncellenen proje 21 Ocak 2027 saat 23.59 TSİ’ye kadar teslim edilir. Final günü 23 Ocak 2027’dir. Türkçe sunumda gerçek O1 üzerinde canlı ve çevrimdışı gösterim gerekir.
