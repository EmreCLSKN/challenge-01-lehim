# SAM3'ü T3 Gemstone O1'e sığdırmak ve hızlandırmak

Bu belge, 860 milyon parametreli SAM3'ün kartta görüntü başına 22 saniyeden 1,2 saniyeye nasıl indiğini ve yolda karşılaşılan sınırları anlatır. Süreler ve doğruluklar gerçek kartta ölçüldü (TIDL 11.0.0, Ubuntu 22.04 Minimal); bilgisayarda ölçülenler belirtilmiştir.

## 1. Eğitimsiz küçültme

| Adım | Ne yapıldı | Neden kayıp az |
|---|---|---|
| Metin kodlayıcısı | Atıldı (353 M parametre) | "person" ve "vehicle" gömülümleri bir kez hesaplanıp sabit yazıldı |
| Video izleyici, kutu istemi kodlayıcısı, maske kolu | Atıldı | Tek karede metinle kutu aramada kullanılmıyorlar |
| Görüntü kodlayıcı | 32 katmandan 10'u atıldı | Katmanlar artık bağlantılıdır; orijinal SAM3'ün çıktısıyla uyumu en az bozanlar ölçülerek seçildi |
| DETR kodlayıcı / çözücü | 6 → 5 ve 6 → 4 katman | Aynı yöntem |
| Sorgular | 200 → 120 | Hiç tespit üretmeyen sorgular atıldı |
| Giriş | 1008 → 336 | Kaybın çoğu burada; konum hesaplarındaki yarım hücrelik kayma ve kutu payı düzeltildi |
| Niceleme | Çoğu 8 bit, ana akış ve normlar 16 bit | Hepsi 8 bit olunca görüntü kodlayıcı çöküyor |

## 2. Gerçek kartta çalışan eşdeğerler

TI'ın bilgisayar benzetiminde sorunsuz çalışan bazı parçalar kartta dondu ya da yüklenmedi. Bulunan kurallar ve çözümler (`training/donusum/kart_bloklari.py`):

- **Yatay eksenli softmax C7x'i donduruyor.** `QKᵀ` yerine `KQᵀ` hesaplanıp softmax dikey eksende alınır; sonuç aynıdır.
- **8 bit GELU kurulmuyor.** HardSwish'e dört sayılık uydurmayla (`a·HardSwish(s·x+c)+e`) çevrildi; sayılar komşu evrişimlerin ağırlığına katıldı, ek işlem yok.
- **16 bit softmax, satır sayısına bağlı bir olasılığın üstünü kesiyor** (576 satırda 0,448). Sonuç, sütun toplamına bölünerek düzeltilir.
- **1024×1024'lük evrişimin ağırlığı hızlı belleğe sığmıyor.** Dörde bölününce bir katman 54'ten 43 ms'ye indi.
- Doğrusal katmanlar 1×1 evrişim olarak yazıldı; MMA evrişimde çok daha verimli.

## 3. Parçaları hep yüklü tutmak

SAM3 tek parça olarak C7x'e sığmaz, 44 parçaya bölündü. İlk düzende her karede ~30 parça yeniden yükleniyordu ve hesap yüklemeyi bekliyordu. Parçaların hepsini yüklü tutmak şu engelleri aşmayı gerektirdi (`src/c7x_zincir.c`, `src/c7x_havuz.c`):

1. **C7x'in ara alanı (çekirdek başına 62 MB) 3 parçada doluyordu.** Bir parçanın tuttuğu ~18 MB'ın yalnız ilk 20 KB'ı ve ~1 KB'lık bir tablo kalıcıdır, gerisi hesap sırasında kullanılan geçici alandır. Parçalar aynı yere üst üste yüklenir; bu iki küçük kayıt ARM'da saklanır ve çalıştırmadan hemen önce yerine yazılır (0,07 ms). Yükleme ise ~50 ms sürüyordu.
2. **C7x bir parçayı yalnız adresi değişince etkinleştiriyor.** Art arda çalışan parçalar farklı yuvalara konur ve alanları çakıştırılmaz.
3. **TI yazılımının üç sabit sınırı:** öncelik başına 16 parça, 32 parça tutamacı, 96 veri nesnesi. Parçalar önceliklere dağıtılır; tutamaç ve nesne havuzları `LD_PRELOAD` ile genişletilir.
4. **512 MB'lık ortak bellek.** İki çekirdekte birden kullanılan parçaların ağ dosyası tek kopya tutulur.

Böylece ikinci çekirdek yükleme yerine hesaba ayrıldı: DETR kodlayıcı ve sorgu çözücü insan için birinci, araç için ikinci çekirdekte aynı anda çalışır.

**Doğrulama:** yeni düzenin 63 ara çıktısı, parçaları sırayla yükleyen düzenin çıktısıyla 120 karede bayt bayt karşılaştırıldı; fark yok. Karşılaştırma aracı motorun içindedir (`SAM3_DOKUM`, `SAM3_DENET`).

Bu düzen `/dev/mem` üzerinden C7x'e ayrılmış bellek bölgesine (Linux'un kullanmadığı, aygıt ağacında `no-map`) yazar ve root yetkisi ister. Açılamazsa uygulama kendiliğinden sıralı düzene (`src/yedek_motor`) geçer; sonuç birebir aynıdır, görüntü başına 1,44 sn sürer.

## 4. Bir karenin süresi

336×336 girişte, kartta (milisaniye):

| Bölüm | Süre |
|---|---|
| Ön işleme (ARM) | ~20 |
| Görüntü kodlayıcı, 22 katman × 42 | ~925 |
| Giriş ve çıkış katmanları | ~10 |
| DETR kodlayıcı, 5 katman (iki çekirdek birlikte) | ~130 |
| Sorgu çözücü, 4 katman (iki çekirdek birlikte) ve ARM'daki ara hesap | ~75 |
| Skor ve NMS (ARM) | ~10 |

## 5. Canlı görüntü

SAM3'ün sonucu geldiğinde kare 1,3-1,8 saniye eskidir. `src/takip.py`, SAM3 kareyi aldığı anda o kareden 220 öncü nokta seçer ve her yeni karede optik akışla taşır. Sonuç gelince kutular, içlerindeki noktaların hareketiyle beklemeden bugünkü yerine konur. Görüntü kenarında kesik görünen nesnenin kutusu, nesne kadraja girdikçe büyütülür.

## 6. Denenip bırakılanlar

- **Nöron budama:** ileri beslemeden %25 nöron çıkarmak kartta süre kazandırmadı, yakın insan doğruluğunu 94,8'den 92,3'e düşürdü.
- **280 ve 308 piksellik giriş:** tek görüntüde yakın insan AP'si 92'den 76'ya ve 86'ya düştü; canlıda da kazandırmadı.
- **Bir katmanı iki çekirdeğe bölmek:** katman 42'den 28 ms'ye indi, ama parça sayısı artınca C7x'in 64 MB'lık alanına ancak ~4 katman sığıyor.
- **672×336 giriş:** tek görüntüde uzak araçlarda daha iyi, ama 3,8 saniye sürdüğü için canlıda geride kalıyor.
