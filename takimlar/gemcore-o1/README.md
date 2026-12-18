# GemCore O1: Uçta Şerit ve Yol Segmentasyonu

Küçük ölçekli otonom bir aracın ön kamerasından gelen görüntüde yolu ve şerit çizgilerini piksel düzeyinde ayıran, tamamen T3 Gemstone O1'in TIDL hızlandırıcısında çalışan bir segmentasyon modeli. Repoda yalnız model değil, demo videosundaki aracı süren uygulamanın tamamı da var: kamera → model (TIDL) → şerit ortası → motor (`src/panel/`).

## Problem ve kullanım senaryosu

Otonom araç yarışma pistinde aracın şeridini izlemesi için her karede yolun ve şerit çizgilerinin nerede olduğunu bilmesi gerekir. Bu bilgi doğrudan direksiyon kararına girer: araç her karede yeniden karar verir (sürüşte saniyede ortalama 12,5 kez, bkz. Sonuçlar) ve her kararın gecikmesi aracın şeritten ne kadar sapacağını belirler.

Çıkarımın kartta (uçta) yapılmasının nedenleri:

- **Gecikme:** Kamera → model → motor döngüsü kapalı bir kontrol döngüsüdür. Ağ üzerinden bir sunucuya gidip gelmek hem gecikme ekler hem de gecikmeyi öngörülemez yapar.
- **Bağlantı yok:** Yarışma pistinde araca güvenilir bir ağ bağlantısı yoktur; araç kendi başına karar vermelidir.
- **Güç ve boyut:** Araç bataryayla çalışır ve küçüktür; harici bir hızlandırıcı ya da bilgisayar taşıyamaz.

Model her pikseli 7 sınıftan birine atar: arka plan, yol, düz çizgi, kesikli çizgi, yaya geçidi, hemzemin geçit, tümsek. Araçta bu çıktıdan şerit ortası ve ileri bakış hatası hesaplanır.

Sistem iki katmandan oluşur:

- **Yapay zekâ:** segmentasyon modeli; ağın tamamı hızlandırıcıda çalışır. Şerit takibi ve hemzemin geçitte durma bu modelin çıktısından gelir.
- **Uygulama katmanı (CPU):** model çıktısından şerit ortası, direksiyon ve hemzemin kararı; renk eşiği ve geometriyle yeşil ışık, turuncu engel kutusu ve mavi park alanı algılama; motor kontrolü. Bu algılamalarda model kullanılmaz.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A, C7x DSP + MMA hızlandırıcı).
- **Kamera:** Raspberry Pi Camera Module 3 Wide (Sony IMX708, 120° geniş açı), O1'in MIPI CSI-2 kamera bağlantısına şerit kabloyla bağlı. Görüntü kartın ISP'sinden geçer (2304×1296), 640×360'a küçültülüp modele verilir.
- **Kamera konumu:** Aracın önünde, lens merkezi yerden 14 cm yükseklikte (cetvelle ölçüldü), yaklaşık 20° aşağı bakacak şekilde. Sürüş kodundaki yer düzlemi hesabı (`src/panel/`) 13,5 cm ile ayarlıdır; video bu ayarla çekildiği için kod değiştirilmedi.
- **Araç:** LEGO Technic motorları; motorlar Raspberry Pi Build HAT ile sürülür, Build HAT O1'e UART ile bağlıdır. Güç kaynağı LiPo batarya.

![Düzenek: pist üzerinde LEGO araç; üstte T3 Gemstone O1 ve Build HAT, önde Camera Module 3 Wide](docs/duzenek.jpg)

*Düzenek: pist üzerinde mecanum tekerli LEGO araç. Üstte T3 Gemstone O1 ve onun üzerindeki Raspberry Pi Build HAT (motor sürücüsü), önde şerit kabloyla O1'e bağlı Camera Module 3 Wide.*

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

Referans ortamda hazır gelenler (ONNX Runtime + TIDL Execution Provider, OpenCV, NumPy) dışında ek paket gerekmez; `requirements.txt` ve `apt.txt` boştur. Derlenmiş TIDL dosyaları `model/v8_g24_tidl/` altındadır, kartta derleme yapılmaz.

```bash
# Kurulum: ek adım yok (requirements.txt ve apt.txt boş, model dosyaları repoda)

# test-seti/ üzerinde modeli tek başına çalıştırma (repo kök dizininden; TIDL root yetkisi ister)
cd takimlar/gemcore-o1
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/degerlendir.py --test-seti test-seti --model model/v8_g24.onnx --sonuc /tmp/sonuc.json'

# Aynı çalışma yalnız CPU'da (karşılaştırma için)
python3 src/degerlendir.py --test-seti test-seti --model model/v8_g24.onnx --sonuc /tmp/sonuc_cpu.json --cpu

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gemcore-o1
```

### Araç paneli (demo videosundaki uygulama)

Videodaki aracı süren program `src/panel/` altındadır. Varsayılan olarak bu repodaki `model/v8_g24.onnx` ve `model/v8_g24_tidl/` dosyalarını açar. Kamera (Camera Module 3 Wide), Build HAT ve LEGO motorları gerektirir; Build HAT yoksa panel başlamaz, bu durumda modeli denemek için yukarıdaki `src/degerlendir.py` kullanılır. Ayrıntılı kurulum, donanım listesi ve dosyaların açıklaması: [src/panel/README.md](src/panel/README.md). Panelin ek Python paketleri (`buildhat`, `smbus2`, `pyserial`) yalnız araç için gereklidir; değerlendirme (`degerlendir.sh`) bunları kullanmaz.

## Model

- **Mimari:** MiniUNet: derinlemesine ayrılabilir evrişimli (depthwise separable) küçük bir U-Net, genişlik g = 24, 116.119 parametre. Giriş 640×360 BGR (0–255), çıkış 160×90 sınıf haritası (her çıkış hücresi 4×4 piksellik bir bloğa karşılık gelir). Normalizasyon (1×1 evrişim) ve ArgMax modelin içindedir.
- **Model biçimi:** ONNX (opset 17) + TIDL 16 bit derlenmiş dosyalar.
- **Model dosyaları:** `model/v8_g24.onnx`, `model/v8_g24_tidl/` (toplam 2,2 MB).
- **Görev türü:** Anlamsal segmentasyon (semantic segmentation).
- **Başarım metriği ve gerekçesi:** **mIoU** (sınıfların ortalama kesişim/birleşim oranı), 640×360 tam çözünürlükte. Aracın kararı yolun ve çizgilerin *şekline ve konumuna* dayanır; mIoU bu sınırların ne kadar doğru çizildiğini ölçer. Piksel doğruluğu yanıltıcıdır: görüntünün büyük kısmı yol olduğundan, çizgileri hiç bulamayan bir model de yüksek piksel doğruluğu alabilir. mIoU her sınıfa eşit ağırlık verdiği için ince çizgilerdeki hatayı da gösterir. Hesap ayrıntıları: model çıktısı en yakın komşu ile 640×360'a büyütülür, maskede 255 olan pikseller sayılmaz, test setinin tamamında ne etikette ne tahminde bulunan sınıflar ortalamaya girmez (bu test setinde 4 sınıf var). Kod: `src/degerlendir.py`.
- **Eğitim verisi:** Kendi topladığımız kamera kayıtları; otonom araç pistinde araç sürülürken araç üstü kameradan alındı. Yalnız Camera Module 3 Wide kareleri: biri bir Raspberry Pi 5 üzerinde aynı kamerayla (29 Kasım 2026, 2 kayıt), diğeri O1 üzerinde (9 Aralık 2026, 3 kayıt). Durgun kareler elendikten sonra her ikinci kare alındı. Etiketler **SAM 3.1** ile metin istemli otomatik maskelerden kural tabanlı olarak sınıf haritasına çevrildi; ardından her kare **Claude Haiku** ile görsel olarak denetlendi, hatalı etiketli kareler çıkarıldı. Sonuç: eğitimde **994 kare**. Belirsiz bölgeler 255 (yok say) olarak etiketlidir. Kayıtlarda kişi bulunan kareler denetimde çıkarıldı.
- **Test verisi:** `test-seti/`: 206 kare, segmentasyon biçiminde (`goruntuler/*.png` 640×360, `maskeler/*.png` tek kanal 8 bit, `siniflar.txt` 7 sınıf, 255 = yok say). Kareler O1 + Camera Module 3 Wide ile 9 Aralık 2026 11:10'daki ayrı bir kayıttan alındı; **bu kaydın hiçbir karesi eğitime girmedi** (ayrım kayıt düzeyinde yapıldı, aynı kayıttan komşu kareler iki tarafa dağılmadı). Etiketler eğitim verisiyle aynı yöntemle üretildi; denetimde bu kayıttan 268 karenin 62'si hatalı etiket nedeniyle çıkarıldı. Bu eleme modelin çıktısına değil, yalnız etiketin kalitesine bakılarak yapıldı.
  - **Açıklama:** Bu kayıt geliştirme sırasında doğrulama seti olarak da kullanıldı: üç model genişliği (g = 16 / 24 / 32) arasındaki seçim ve en iyi epoch'un seçimi bu sette yapıldı. Model ağırlıkları bu veriyle hiç eğitilmedi, ama seçim bu sete göre yapıldığı için sonuç hafif iyimser olabilir.
- **Eğitim süreci:** Dizüstü bilgisayarda (NVIDIA GPU, PyTorch). 40 epoch, yığın 16, AdamW (öğrenme oranı 2e-3, ağırlık azaltımı 1e-4), OneCycle öğrenme oranı planı, CrossEntropy kaybı (255 yok sayılır). Süre yaklaşık 10 dakika. En iyi epoch 39. Betikler `training/` altında.
- **Hızlandırıcıya derleme:** PyTorch → ONNX (opset 17) → TIDL'e uygun hale getirme (`training/tidl/hazirla_v8.py`: kod çözücüdeki Resize katmanları eşit ölçekli 2× + kırpma yapıldı, normalizasyon 1×1 evrişime, ArgMax modelin sonuna alındı) → `onnxsim` ile sadeleştirme → TI Edge AI SDK 11.00 `tidl_tools` (AM67A) ile **16 bit** derleme. Kalibrasyon için eğitim kayıtlarından O1 kareleri kullanıldı (test karesi kullanılmadı). Derleme sonrası bilgisayarda TIDL emülasyonu ile CPU çıktısı karşılaştırıldı: piksel uyumu %99,99, nicemleme kaybı 0,001 mIoU'dan az.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın **46 düğümünün tamamı** tek bir TIDL alt grafiği olarak hızlandırıcıda çalışır (`model/v8_g24_tidl/allowedNode.txt`); CPU'da kalan katman yoktur. CPU yalnız görüntünün okunması, çıktının 640×360'a büyütülmesi ve metrik hesabını yapar.
- **Hazır model kullanıldıysa:** Kullanılmadı; model sıfırdan, önceden eğitilmiş ağırlık olmadan eğitildi.

## Sonuçlar

`sudo python3 olcum/calistir.py --takim gemcore-o1` ile, O1 kartında, referans ortamda, `test-seti/` (206 kare) üzerinde:

| | Değer |
|---|---|
| mIoU | **0,618** |
| FPS | 56,2 |
| Gecikme ortalama / p95 (ms) | 17,78 / 18,58 |

Sınıf bazında IoU: arka plan 0,728 · yol 0,877 · düz çizgi 0,691 · hemzemin geçit 0,177. Piksel doğruluğu 0,899.

**Hızlandırıcı ve CPU karşılaştırması** (aynı kart, aynı 206 kare, `src/degerlendir.py`, gecikme yalnız model çalıştırma süresi):

| | TIDL (hızlandırıcı) | Yalnız CPU (1 iş parçacığı) |
|---|---|---|
| Gecikme ortalama / p95 (ms) | 17,78 / 18,58 | 527,65 / 531,00 |
| FPS | 56,2 | 1,9 |
| mIoU | 0,618 | 0,618 |

Hızlandırıcı yaklaşık **30 kat** hızlı ve doğruluk aynı: 16 bit nicemleme bu modelde ölçülebilir bir doğruluk kaybı getirmedi. CPU ölçümü tek iş parçacığıyla yapıldı (araçtaki uygulamanın ayarı); çok iş parçacığıyla CPU daha hızlı olur ama gerçek zamanlı sınırın altında kalır.

**Zayıf yön:** Hemzemin geçit sınıfı (IoU 0,177) eğitim verisinde az örneğe sahip ve test setinde de toplam pikselin %0,3'ünden azını oluşturuyor. Yol ve çizgi sınıfları aracın şerit takibi için yeterli; hemzemin geçit algısı geliştirilmesi gereken kısım.

Araçta hemzemin kararı piksel doğruluğuna değil orana dayanır: görüntünün alt bandında (satır ≥ 200) hemzemin sınıfına atanan piksellerin oranı art arda 3 karede %1'i geçince araç 3 saniye durur, ardından aynı geçitte tekrar durmamak için 4 saniye bu kararı kilitler (`src/panel/surus_o1.py`, `HZ_*` sabitleri). Sınırları kusurlu çizilse de geçidin varlığı bu eşikle yakalanır; demo videosundaki duruş böyle gerçekleşir. Eşik önceki model sürümüyle ayarlandı, bu modelle ayrıca ölçülmedi.

**Araçta gerçek zamanlı çalışma** (demo videosunun çekildiği 17 Aralık 2026 sürüşü, panel kayıt açıkken): sürüş döngüsü ortalama **12,5 kare/sn** (en düşük 9,5, en yüksek 16,2). Araç dururken (aynı gün, 6 okumanın ortancası) kayıt kapalı 18,8, kayıt açık 17,1 kare/sn; videonun bilgi notu D7'deki rakamlar bunlardır. Model kartta kare başına 17,8 ms sürer, yani döngü süresinin yaklaşık beşte biri; kalan süre kamera, şerit hesabı, panel çizimi ve kayda gider. Videodaki panel görüntüsü saniyede 7,4 kare kaydedildi; videonun akıcılığı aracın karar hızını göstermez.

## Demo videosu

https://youtu.be/_dErbiXFEVE

Kamera görüntüsünün alınması, modelin çalışması ve sürüş kararları yalnız O1'de yapılır; çalışma sırasında internet kullanılmaz. Videonun başında görünen dizüstü bilgisayar yalnızca O1'in yayınladığı paneli tarayıcıda gösterir, hesaplamaya katılmaz.

Video tek parça bir pist sürüşüdür ve iki eşzamanlı kayıt yan yana konmuştur: solda O1'in kendi kaydettiği panel görüntüsü (kamera + model maskesi + kararlar), sağda aynı anda telefonla çekilmiş araç. 22,0–31,2. saniyeler arasında araç sollama başlangıcına kumandayla elle götürülür (ekranda `ELLE` yazar, çekim kesilmez); bunun dışındaki bölümde direksiyonu O1'deki uygulama verir. Panel bu repodaki `src/panel/` kodudur. Videodaki çalıştırmada kartta açılan model, bu repodaki `model/v8_g24.onnx` ve `model/v8_g24_tidl/` ile bayt bayt aynı dosyalardır (SHA256 kartta ve repoda karşılaştırıldı; `v8_g24.onnx`: `c938cf6d…cc4431`). Modelin çekimde hızlandırıcıda çalıştığının kanıtı hızdır: bu model yalnız CPU'da kare başına ~528 ms sürer (saniyede 2 kareden az), videodaki sürüş döngüsü ise ortalama 12,5 kare/sn'dir; bu ancak TIDL ile mümkündür. Panelde model elle değiştirilebiliyor ve bu değişiklik günlüğe yazılmıyor; bu yüzden kanıtlanan, sürüşün başında etkin olan modelin bu dosya olduğudur.

**Test verisinin avantaj yaratmadığı:** Model 9 Aralık 2026'da eğitilip hızlandırıcıya derlendi ve o tarihten sonra değişmedi (`model/v8_g24.onnx` ve TIDL ağ dosyası o günkü derleme çıktısıyla bayt bayt aynı). Demo videosu 17 Aralık 2026'da, eğitim verisinin son kaydından 8 gün sonra çekildi; bu sürüşün hiçbir karesi eğitimde, model seçiminde ya da TIDL kalibrasyonunda kullanılmadı. Videodaki şerit takibi ve hemzemin duruşu, modelin hiç görmediği bir günün görüntüsü üzerindedir.

### Videonun sonundaki bilgi notları ve bu repo

Videonun son ekranlarındaki notların bu repodaki O1 sürümünde neye karşılık geldiği:

- **D3 (diğer renklere park):** Park yöntemi renkten bağımsızdır: hedef renk bir HSV aralığıyla seçilir, ardından ölçüsü bilinen dikdörtgen yere oturtulur (`src/panel/park.py`). Kod pistteki kırmızı ve yeşil dikdörtgenleri de tanır, ancak bu sürümde yalnız mavi alanın doğruluğunu teyit etmek için kullanır. Repodaki sürüm videodaki sürüşün kodudur ve **yalnız mavi alana** park eder; başka renk için HSV aralığı ve alan ölçüsü değiştirilir, bu bu sürümde denenip ölçülmedi.
- **D4 ve D5 (tabelalar ve diğer yer işaretleri):** Bu O1 sürümünde tabela tanıma yoktur. Modelin sürüş kararını etkileyen tek yer işareti **hemzemin geçittir**. Yaya geçidi, tümsek ve kesikli çizgi modelce ayrı sınıf olarak tanınır ve panelde gösterilir; kesikli çizgi şerit takibinde düz çizgiyle birlikte kullanılır, yaya geçidi ve tümsek ise bu sürümde sürüşü değiştirmez. Bu tepkiler sonraki geliştirme adımıdır.
- **D7 (FPS):** Rakamlar yukarıdaki "Araçta gerçek zamanlı çalışma" paragrafındadır.
- **D8 (hızlandırıcı):** "Hızlandırıcıda / CPU'da çalışan kısım" maddesiyle aynıdır.

## Bu yarışmadaki katkı

Takım aynı dönemde (Kasım–Aralık 2026) MEB otonom araç yarışmasına da hazırlanıyor. MiniUNet mimarisi, eğitim betiği ve Raspberry Pi 5 kayıtlarının bir kısmı o çalışmayla ortaktır; Pi 5'te model CPU'da çalışıyordu. O1'e özgü kısımlar bu yarışma için yapıldı:

- Sistemin T3 Gemstone O1'e taşınması; modelin TIDL hızlandırıcısına uyarlanması: Resize katmanlarının eşit ölçeğe çevrilmesi, normalizasyonun ve ArgMax'in modele gömülmesi, böylece ağın tamamının tek alt grafikte hızlandırıcıda çalışması.
- Camera Module 3 Wide'ın (IMX708) O1'de ISP ve otomatik pozlamayla çalıştırılması ve renk sırası sorunlarının giderilmesi.
- O1 ve yeni kamerayla yeni veri toplanması, SAM 3.1 + Claude Haiku denetimli otomatik etiketleme hattının kurulması.
- Yeni kameraya göre yeni modellerin (v8, üç genişlik) eğitilmesi, derlenmesi ve kartta ölçülmesi; bu repodaki model bu çalışmanın sonucudur.
- LEGO Build HAT motor sürücüsünün O1'e bağlanması ve aracın kartta çalışan modelle sürüş denemeleri.

## Kullanılan yapay zekâ araçları

- **Claude Code (Anthropic):** Kod yazma ve hata ayıklama (veri hazırlama, eğitim, TIDL derleme, değerlendirme betikleri, araç sürüş kodu), kartta ölçümlerin yapılması ve sonuçların incelenmesi, bu README'nin taslağı. Kararlar ve doğrulama takımındır.
- **SAM 3.1 (Meta):** Eğitim ve test karelerinin otomatik maskelerinin üretilmesi (yalnız etiketleme; modelin içinde yok).
- **Claude Haiku (Anthropic):** Otomatik etiketlerin kare kare görsel denetimi ve hatalı etiketli karelerin ayıklanması.

## Takım ve lisans

- **Takım:** gemcore-o1
- **Takım Kaptanı:** arda2710
- **Üyeler:** Selim419, arda2710, ayaz1071
- **Danışman:** var (ozgur79)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - ONNX Runtime + TIDL Execution Provider, TI Edge AI SDK 11.0 (`tidl_tools`): Texas Instruments, referans ortamın parçası, TI lisans koşulları.
  - OpenCV (Apache 2.0), NumPy (BSD 3-Clause), PyTorch (BSD 3-Clause, yalnız eğitimde), onnx / onnxsim (Apache 2.0, yalnız derlemede).
  - SAM 3.1 (Meta): yalnız etiket üretiminde kullanıldı, Meta'nın lisans koşulları; model ya da ağırlıkları bu repoda yok.
  - Camera Module 3 Wide için O1 sürücü/ISP ayarları: T3 Gemstone forumunda paylaşılan topluluk portu (`gemstone-o1-imx708`); yalnız kartın kamera kurulumunda kullanıldı, bu repoda yok.
  - Veri seti: üçüncü taraf veri seti kullanılmadı; tüm veri takımın kendi kaydıdır.
