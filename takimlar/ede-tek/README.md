# Kart Üstü PCB Hata Tespiti

Hatasız örneklerle eğitilen denetimsiz bir anomali modeli (EfficientAD-S), baskılı devre kartı
görüntülerindeki hataları T3-GEM-O1'in TIDL hızlandırıcısında 8 bit çalışarak bulur ve hatanın yerini
gösteren bir harita üretir.

## Problem ve kullanım senaryosu

Küçük ve orta ölçekli elektronik üretiminde dizgi sonrası görsel kontrol çoğunlukla gözle yapılır;
eksik, ters ya da kaymış komponent, lehim hatası ve çizik gibi hatalar gözden kaçabilir. Hata türleri
önceden bilinmez ve hatalı örnek azdır, bu yüzden her hata türünü etiketlemeyi gerektiren denetimli bir
model yerine **yalnızca sağlam kartlarla eğitilen** bir anomali modeli kullanılır: sağlam karttan
farklı görünen her bölge hata adayı olarak işaretlenir.

Uçta çalışmanın gerekçesi:
- **Gecikme ve süreklilik:** hat üzerindeki her kart beklemeden denetlenmeli; ağ bağlantısına bağlı
  bir bulut servisinde gecikme ve kesinti riski var.
- **Veri gizliliği:** ürün görüntüleri üreticinin dışına çıkmaz.
- **Maliyet ve kurulum:** her istasyonda bir bilgisayar ya da GPU yerine düşük güçlü tek bir kart yeter.

## Donanım düzeneği

Jüri değerlendirmesi (`model/`, VisA pcb1) `test-seti/` içindeki görüntülerle yapılır; kamera gerekmez.
Canlı çalışma ve demo videosu için kurduğumuz düzenek (HC-SR04 kartları, `model_hcsr04/`):

- **Kart:** T3-GEM-O1 (AM67A), kameranın bağlı olduğu Wi-Fi ağında.
- **Kamera:** Android telefon (Redmi Note 10S), IP Webcam uygulaması. 1280×720 MJPEG akışı ağ üzerinden
  karta gelir (`src/canli.py --kaynak http://<telefon-ip>:8080/video`). Odak, pozlama (ISO 50, 4.05 ms),
  beyaz dengesi ve yakınlaştırma uygulamanın HTTP arayüzüyle el ile kilitlenir; otomatik ayarlar kapalı.
  İlk denenen USB web kamerası (Logitech C270) ince hatalar için yetersiz kaldı.
- **Işık:** USB ile beslenen sabit lamba ve ışık kutusu; perdeler ve oda ışıkları kapalı. Gün ışığı
  değiştikçe görüntü de değiştiği için ortam ışığı düzenekten çıkarıldı.
- **Konum:** kart açık gri kâğıt zemin üzerinde, telefon sabit bir tutucuda üstten bakıyor. Model karenin
  (262, 72) noktasından başlayan 755×576 bölgesini inceler.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: tek ek paket Pillow (numpy ve TIDL'li onnxruntime referans ortamda hazır).
# Model ve derlenmiş TIDL dosyaları repoda (model/); indirme ya da kartta derleme gerekmez.
pip install -r takimlar/ede-tek/requirements.txt

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim ede-tek

# Doğrudan çalıştırma (takım klasöründen); sonuç cikti/sonuc.json ve cikti/tahminler.csv
sudo bash -c 'source /opt/t3-edgeai-env && bash degerlendir.sh'

# Hızlandırıcısız karşılaştırma (aynı model, yalnız Arm CPU)
sudo bash -c 'source /opt/t3-edgeai-env && YALNIZ_CPU=1 CIKTI_DIZINI=cikti_cpu bash degerlendir.sh'

# Canlı demo: kameradan her karede ısı haritası + SAĞLAM/HATALI kararı; tarayıcıdan izlenir
# (http://<kart-ip>:8080). Kaynak: imx219 (CSI), /dev/videoN (USB), video dosyası ya da görüntü klasörü.
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kaynak /dev/video2'

# Kendi veri setimiz (HC-SR04): ayrı model ve test seti ile değerlendirme
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/degerlendir.py --test-seti test_hcsr04 \
    --model model_hcsr04 --sonuc cikti_hcsr04/sonuc.json'

# Demo videosundaki canlı çalışma: telefon akışı + HC-SR04 modeli + inceleme bölgesi
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kaynak http://<telefon-ip>:8080/video \
    --model model_hcsr04 --bolge 262,72,755,576'
```

## Model

- **Mimari:** EfficientAD-S (öğretmen–öğrenci + otokodlayıcı), giriş 256×256 RGB, çıkış 56×56 anomali
  haritası (256×256'ya büyütülür); görüntü skoru haritanın en büyük değeri. Otokodlayıcı TIDL için
  yeniden tasarlandı (aşağıda). Üç dal ve skor normalizasyonu tek bir ONNX grafiğinde birleştirildi.
- **Model biçimi:** ONNX (opset 11) + TIDL 11.00.06 ile derlenmiş 8 bit alt grafikler (C7x yazılımı 11.00.00).
- **Model dosyaları:** `model/model.onnx` (44 MB) ve `model/tidl_8bit/` (derlenmiş TIDL dosyaları, 15 MB).
- **Görev türü:** denetimsiz görsel anomali tespiti ve segmentasyonu.
- **Başarım metriği ve gerekçesi:** ana metrik **görüntü düzeyinde AUROC** (kart hatalı mı?), ek metrik
  **piksel düzeyinde AUROC** (hata nerede?). AUROC eşikten bağımsızdır: denetimsiz modelde eşik üretim
  hattının hata kaçırma / yanlış alarm tercihine göre sonradan seçilir, bu yüzden modeli tüm eşiklerde
  özetleyen bir ölçü gerekir. Sağlam ve hatalı örnek sayısı dengesiz olduğunda da anlamlıdır ve
  VisA/MVTec AD gibi anomali tespiti kıyaslarının standart ölçüsü olduğundan sonuçlar yayınlarla
  karşılaştırılabilir. Ayrıca FPS ve gecikme (ön işleme + model + harita büyütme, disk okuma hariç) ölçülür.
- **Eğitim verisi:** VisA (Amazon, CC BY 4.0) **pcb1** kategorisi, resmî tek sınıf bölünmesinin
  (`split_csv/1cls.csv`) eğitim kısmındaki **yalnızca sağlam** görüntüler: 814 eğitim + 90 doğrulama,
  256×256'ya küçültülmüş. Etiket kullanılmaz (denetimsiz). Veri `training/veri_indir.sh` ve
  `training/visa_hazirla.py` ile indirilip hazırlanır; repoya konmadı.
- **Test verisi:** `test-seti/`: aynı bölünmenin test kısmı, 100 sağlam + 100 hatalı (toplam 200),
  piksel maskeleriyle; segmentasyon biçimi (`goruntuler/` + `maskeler/`, 0 = sağlam, 1 = hata).
  Eğitim ve kalibrasyonda hiçbir test görüntüsü kullanılmadı. Ayrıntı: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** PC'de (RTX 4060 Laptop, WSL2 Ubuntu, PyTorch 2.5.1), 70 000 adım, toplu boyut 1,
  Adam (öğrenme oranı 1e-4, %95'ten sonra 1e-5), 46.9 dakika. Öğretmen ön-eğitimli ve dondurulmuş;
  öğrenci ve otokodlayıcı bu proje için sıfırdan eğitildi. Betikler `training/` altında; uçtan uca zincir
  `training/gece.sh` (veri → eğitim → ONNX → TIDL 8/16 bit → ölçüm).
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools 11_00_06_00 (AM67A) ile PC'de
  (`training/tidl_derle.py`): 8 bit, eğitim kümesinden 10 sağlam kare × 3 iterasyon kalibrasyon.
  Derlenmiş dosyalar `model/tidl_8bit/` altında; kartta onnxruntime'ın TIDL sağlayıcısıyla yüklenir.
- **Hızlandırıcıda / CPU'da çalışan kısım:** 61 düğümün **51'i C7x/MMA'da**, 3 alt grafik olarak
  (öğretmen, öğrenci ve otokodlayıcının evrişim, ReLU, havuzlama ve büyütme katmanları);
  **10'u Arm CPU'da**: üç haritanın birleştirilmesi (Concat), normalizasyon (Add, Add, Mul), 1×1
  toplayıcı evrişim, otokodlayıcının 8×8 darboğaz evrişimi (8×8 girişte tek çıkış, hafif) ve öğretmen ile
  öğrencinin son evrişimlerinden sonraki 4 kırpma (Slice). Ön işleme ve haritanın 256×256'ya
  büyütülmesi de Arm'da (numpy).
- **Hazır model kullanıldıysa:** yalnızca öğretmen ağı: EfficientAD-S'in ImageNet üzerinde damıtılmış
  öğretmen ağırlıkları (`teacher_small.pth`, [nelson1425/EfficientAD](https://github.com/nelson1425/EfficientAD), Apache-2.0).

### TIDL uyarlaması: neden ve nasıl

Özgün EfficientAD-S PC'de çok iyi çalıştı (FP32 görüntü AUROC 0.995), ama TIDL'e ilk derlemede 8 ve 16
bitte görüntü AUROC'u **0.5'e** (rastgele tahmin) düştü. Katman katman karşılaştırmayla iki neden bulundu:

1. **Dolgulu 4×4 evrişimler:** TIDL 11.00.06 dolgulu çift boyutlu çekirdeklerde kenar piksellerini yanlış
   hesaplıyor (kenar hatası içtekinin ~600 katı). Otokodlayıcı 3×3 çekirdekler ve yalnızca 2× büyütmelerle
   (1→2→…→64, ardından 56'ya orta kırpma) yeniden tasarlanıp yeniden eğitildi; FP32 başarımı korundu
   (0.9934). Yeni otokodlayıcının tamamı C7x'te çalışıyor (önce 6 alt grafik ve 13 CPU düğümü vardı).
2. **Çıkış tavanı:** kalibrasyon yalnızca sağlam karelerle yapıldığından son katmanların ölçeği sağlam
   skorlara göre ayarlanıyor; her hatalı görüntünün skoru aynı değerde (~0.13) kesiliyor ve görüntüler
   ayırt edilemiyordu. Skor katmanları (5 hafif eleman bazlı düğüm) Arm'a alındı; ağın gövdesi C7x'te kaldı.

Bu iki düzeltmeyle 8 bit TIDL, PC öykünmesinde FP32 ile aynı başarıma ulaştı. Karma hassasiyet ve
nicemleme farkındalıklı eğitim (QAT) bu nedenle gerekmedi.

### Kartta doğrulama: öykünme ile kart arasındaki fark

PC öykünmesinde 0.994 veren aynı derlenmiş dosyalar kartta görüntü AUROC **0.15** verdi. TIDL
seçeneklerini (C7x yazılım sürümü, 8/16 bit) değiştirmek sonucu düzeltmedi. Katman katman karşılaştırma
ve tek katmanlı mikro modellerle kartta ölçülen kural:

- Kartın TIDL çalışma zamanı (C7x yazılımı 11_00_00_00) **adım 1** evrişimleri yalnızca **tek boyutlu
  çekirdekte ve dolgu 0 ya da (k-1)/2** iken doğru hesaplıyor (1×1, 3×3 p0/p1, 5×5 p0/p2, 7×7 p3 doğru).
- 2×2, 4×4, 6×6, 8×8 adım 1 ile 5×5 p1, 3×3 p2 yanlış. Adım 2 çift çekirdekler (2×2, 4×4 p1) doğru.
- PC öykünmesi bu hatayı göstermiyor.

EfficientAD-S'in öğretmen ve öğrencisi dolgusuz 4×4 evrişimler kullanır. `training/kart_uyumlu.py`
bunları ağırlıkları değiştirmeden eşdeğer 5×5'lere çevirir:

1. 4×4 ağırlık 5×5'in sol-üst köşesine konur, kalan satır/sütun sıfırdır.
2. Dalın son evrişimi dolgu 2 ve ardından kırpma ile hesaplanır.
3. Otokodlayıcının 8×8 darboğazı ve kırpmalar Arm'da kalır.

Dönüştürülmüş model CPU'da özgünüyle **birebir** aynı sonucu verir (fark 0). Model yeniden
eğitilmedi; yalnızca katmanların biçimi değişti.

Dönüştürülmüş modelde 1'den fazla kalibrasyon karesi 11_00_06_00 derleyicisini çökertti (segfault).
Kalibrasyon 1 kare × 3 iterasyonla yapıldı; öykünmede başarım değişmedi.

## Sonuçlar

`test-seti/` (200 görüntü) üzerinde. Kart sütunu T3-GEM-O1'de jüri akışıyla (`olcum/calistir.py`,
internetsiz, repodaki `model/` ile) ölçüldü (3 Aralık 2026). Öykünme sütunu dönüşüm öncesi derlemeden.

| | FP32 (PC) | TIDL 8 bit (PC öykünmesi) | **TIDL 8 bit (kart, C7x)** |
|---|---|---|---|
| Görüntü AUROC | 0.9934 | 0.9938 | **0.9936** |
| Piksel AUROC | 0.9987 | 0.9986 | **0.9986** |
| FPS (uçtan uca, kart) | — | — | **5.78** |
| Gecikme ortalama / p95 (ms, kart) | — | — | **173.1 / 179.8** |

- Gecikme uçtan uca ölçüldü: görüntü okuma, ön işleme, model ve haritanın 256×256'ya büyütülmesi.
  Yalnız model 159 ms (p95 164 ms).
- Model yükleme 1.2 sn. Çıkarım sürecinin tepe belleği 392 MB; buna ek olarak TIDL paylaşımlı belleği
  40 MB.
- Aynı test seti kartta iki kez çalıştırıldı; 200 görüntü skoru birebir aynı çıktı.

**Üretim hattı kararı (eşikli):** eşik hiçbir hatalı örnek görmeden, yalnızca 90 sağlam doğrulama
görüntüsünün en büyük skoru olarak seçildi (0.293, `model/esik.json`, `training/esik_hesapla.py`;
teslim edilen derlenmiş dosyalarla hesaplandı). Bu eşikle kartta TIDL 8 bit, test setindeki **100 hatalı
kartın 100'ünü yakaladı** (kaçan hata 0); 100 sağlam karttan 6'sında yanlış alarm verdi. Doğruluk 0.970,
hassasiyet 0.943, duyarlılık 1.000, F1 0.971.
Denetimde kaçan hata yanlış alarmdan pahalı olduğu için eşik bu yönde seçildi; yanlış alarm veren kart
yalnızca ikinci bir göz kontrolüne gider.

**Genelleme: VisA'nın dört PCB kategorisi.** Aynı mimari ve aynı derleme ayarları (8 bit, kalibrasyon 10 × 3,
skor katmanları Arm'da) kategoriye özel hiçbir ayar yapılmadan pcb2–4'e de uygulandı (`training/kategoriler.sh`).
Her kategori kendi sağlam görüntüleriyle ayrı eğitildi (EfficientAD her ürün türü için ayrı model kullanır);
ölçümler PC'deki TIDL öykünmesinde, her kategorinin resmî test bölümünde (200–201 görüntü). Teslim edilen
model ve `test-seti/` pcb1'dir. Bu tablo kart uyumlu dönüşümden önceki derlemeyle elde edildi (54 C7x /
5 CPU düğüm); dönüşüm CPU'da birebir eşdeğer olduğundan FP32 sütunları değişmez. pcb1'de 8 bit sonuç öykünmede
0.9938, kartta 0.9936.

| Kategori | FP32 görüntü AUROC | **TIDL 8 bit görüntü AUROC** | FP32 piksel AUROC | TIDL 8 bit piksel AUROC | C7x / CPU düğüm |
|---|---|---|---|---|---|
| pcb1 | 0.9934 | **0.9938** | 0.9987 | 0.9986 | 54 / 5 |
| pcb2 | 0.9928 | **0.9923** | 0.9934 | 0.9933 | 54 / 5 |
| pcb3 | 0.9908 | **0.9825** | 0.9935 | 0.9932 | 54 / 5 |
| pcb4 | 0.9946 | **0.9950** | 0.9886 | 0.9897 | 54 / 5 |
| **Ortalama** | 0.9929 | **0.9909** | 0.9936 | 0.9937 | |

8 bit nicemleme dört kategoride ortalama görüntü AUROC'unu 0.002 düşürdü; en büyük kayıp pcb3'te (0.008).
Çok güçlü anomalilerde (ör. pcb4) 8 bit çıkış FP32'den düşük kalıyor (en büyük skor 6.3'e karşı 20.8), ama
bu değerler eşiğin çok üstünde olduğundan sağlam/hatalı ayrımını etkilemiyor.

TIDL düzeltmelerinin etkisi (8 bit, aynı test seti): ilk derleme 0.50 → 4×4 düzeltmesi 0.740 →
yeni otokodlayıcı + skor katmanları Arm'da **0.994**. 8 bit haritaların FP32 haritalarıyla ortalama
korelasyonu 0.964, görüntü skorlarının sıra korelasyonu 0.980.

### Kendi veri setimiz: HC-SR04 (demo videosundaki model)

Aynı yöntemi laboratuvar görüntüleri yerine gerçek bir düzenekte, kendi topladığımız veriyle denedik:
10 adet HC-SR04 ultrasonik sensör kartı, yukarıdaki düzenekte (`training/veri_topla.py`,
protokol `training/VERI_TOPLAMA.md`). Model ve derleme ayarları `model/` ile aynı; dosyalar `model_hcsr04/`.

- **Kart bazlı bölünme:** eğitim kart 1–6 (179 sağlam görüntü), doğrulama ve eşik kart 7 (30 sağlam),
  test kart 8–10 (60 sağlam + 90 hatalı: yabancı cisim, bükük pin, eksik parça; `test_hcsr04/`).
  Bir kartın görüntüleri hiçbir zaman iki bölüme birden girmez; model test kartlarını hiç görmedi.

| `test_hcsr04/` (150 görüntü) | FP32 (PC) | TIDL 8 bit (PC öykünmesi) | **TIDL 8 bit (kart, C7x)** |
|---|---|---|---|
| Görüntü AUROC | 0.9656 | 0.9704 | **0.9704** |
| Piksel AUROC | 0.8703 | 0.8723 | **0.8723** |
| FPS / gecikme ortalaması (kart) | — | — | **5.76 / 173.5 ms** |

Hata türüne göre görüntü AUROC (TIDL 8 bit): eksik parça 0.994, yabancı cisim 0.988, bükük pin 0.929
(en küçük hata). Kartta ölçüm 14 Aralık 2026.

**İlk denemedeki sorun ve çözümü.** İlk model (kart 1–7 ile eğitim, doğrulama aynı kartlardan rastgele
%10) testte yalnızca 0.711 verdi (TIDL 8 bit); net çekilmiş hatalarda 0.458'e (FP32, rastgele tahmin
düzeyi) düştü. Doğrulama görüntülerinin skorları en çok 0.28 iken test kartlarının sağlam görüntüleri
0.42–1.58 aldı: model yeni kartları baştan "farklı" buluyordu. Isı haritalarında en yüksek değerler
sensörlerin metal ızgarasındaydı. Izgara aralığı 256×256'da ~3 piksel, yani örnekleme sınırına çok yakın.
Kartın yarım piksellik yer değiştirmesi küçültülmüş görüntüdeki hare desenini tamamen değiştiriyor,
model de bunu hata sanıyordu. Üç değişiklik yapıldı:

1. **Yumuşatarak küçültme:** küçültmeden önce Gauss yumuşatması (σ = 0.8 × küçültme oranı,
   `src/on_isleme.py`); veri hazırlamada ve kartta aynı fonksiyon (`model_hcsr04/on_isleme.json`).
   Izgara deseninin kontrastı ~%75 azalır; pin ve parça boyutundaki ayrıntılar korunur.
2. **Yerleşim artırması:** eğitimde ±2° dönme, ±%2 kayma ve ölçek (`training/egit.py --artirma`);
   kart elle yerleştirildiği için.
3. **Kart bazlı doğrulama:** eşik ve harita normalizasyonu eğitimde görülmemiş bir karttan
   (`training/kendi_hazirla.py --dogrulama-kartlari 7`).

Sonuç, eğitimde bir kart daha az kullanılmasına rağmen: görüntü AUROC 0.711 → **0.970** (TIDL 8 bit),
net çekilmiş hatalarda 0.458 → 0.971 (FP32). Üç değişiklik birlikte denendi; tek tek katkıları ölçülmedi.

**Kamera kayması.** 90 hatalı test görüntüsünün 71'i, telefonun ısınmasıyla oluşan hafif bir odak/ölçek
kayması sırasında çekildi. Bunun sonucu şişirmediğini ayrıca ölçtük: kaymadan sonra çekilen 19 hatada
görüntü AUROC 0.976, kayma sırasındaki 71 hatada 0.969 (TIDL 8 bit).

**Eşikli karar ve sınırı.** Eşik yalnızca kart 7'nin sağlam görüntülerinden seçildi (0.181,
`model_hcsr04/esik.json`). Kartta bu eşikle 90 hatanın **87'si** yakalandı (kaçan 3'ü bükük pin); 60 sağlam
görüntünün 21'inde yanlış alarm oldu (kart 8: 0/20, kart 9: 5/20, kart 10: 16/20). Tek bir kartın
görüntüleri birbirine çok benzediği için (skorlar 0.133–0.181) eşik yeni kartlara göre sıkı kalıyor.
AUROC'un gösterdiği ayırma gücü yüksek, ama çalışma noktası için eşik birden fazla doğrulama kartıyla ya
da hatta birkaç sağlam kartla yerinde kalibre edilmeli. Kartlar arası farka dayanıklılık için en etkili
adım daha fazla farklı kartla eğitim olur (elimizde 10 kart vardı). Test sonuçlarına bakarak eşiği
değiştirmedik.

**Canlı çalışma.** Kartta telefon akışından 2.8 FPS (ağ akışının çözülmesi, ön işleme, model ve çizim
dahil). Sağlam kartta skor ~0.12, karta tel konunca 0.66 ve telin yeri işaretleniyor.

## Demo videosu

**[https://www.youtube.com/watch?v=binsENNvxuc](https://www.youtube.com/watch?v=binsENNvxuc)**
(87 saniye, kesintisiz ve kurgusuz tek çekim, sesli anlatımlı)

Videoda T3-GEM-O1 kartı, düzenek (telefon kamerası, ışık, incelenen kart) ve HC-SR04 modelinin
(`model_hcsr04/`) kartta canlı çalışması görülür. Sağlam kart SAĞLAM; karta yabancı cisim konunca ve
eksik parçalı kartta HATALI, hatanın yeri işaretli. Ekranda skor, eşik, C7x TIDL 8 bit ve FPS görünür.
Videodaki kartlar eğitimde kullanılmayan test kartlarıdır.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic):** kod yazımı (eğitim, ONNX dönüştürme, TIDL derleme ve değerlendirme
  betikleri), TIDL derleme sorunlarının katman katman teşhisi için deney tasarımı, HC-SR04 veri toplama
  aracı ve sonuç analizleri (hare deseni teşhisi), belge taslakları.
  Proje kararları (problem, model, metrik, tasarım değişiklikleri) takım tarafından verildi; sonuçlar
  betiklerle yeniden üretilebilir.

## Takım ve lisans

- **Takım:** Ede-Tek
- **Takım Kaptanı:** OmerEmre46
- **Üyeler:** OmerEmre46
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - VisA veri seti (Amazon; Zou ve ark., ECCV 2022) — CC BY 4.0; `test-seti/` küçültülmüş alt kümedir.
  - EfficientAD öğretmen ağırlıkları ve eğitim döngüsü (nelson1425/EfficientAD; yöntem: Batzner ve ark., WACV 2024) — Apache-2.0.
  - TI edgeai-tidl-tools ve onnxruntime (TIDL sağlayıcılı) — BSD-3-Clause / MIT.
  - PyTorch, torchvision — BSD-3-Clause; onnx, onnxsim — Apache-2.0; numpy — BSD-3-Clause; Pillow — MIT-CMU (HPND).
