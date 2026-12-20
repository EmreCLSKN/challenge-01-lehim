# BEAT Göz: kart üzerinde SAM3 ile insan ve araç tespiti

Meta'nın 860 milyon parametreli temel modeli SAM3, yeniden eğitilmeden küçültüldü ve T3 Gemstone O1'in iki C7x hızlandırıcısında çalışır hâle getirildi. Kart, USB kameradan gelen görüntüde insanları ve araçları internet, bilgisayar ya da harici hızlandırıcı olmadan bulur.

## Problem ve kullanım senaryosu

Bir bahçe girişinde, otoparkta ya da atölyede "yakında insan ya da araç var mı, nerede?" sorusunun yanıtı çoğu zaman görüntüyü buluta göndererek alınır. Bu uygulama aynı işi kameranın yanındaki kartta yapar.

Çıkarımın kartta (uçta) yapılmasının gerekçesi:
- **Mahremiyet:** insan görüntüsü karttan çıkmaz; yalnız kutular ve isteğe bağlı yerel yayın üretilir.
- **Bağlantı bağımsızlığı:** internet kesilince çalışmayı sürdürür.
- **Maliyet:** sürekli video yükleme ve bulut GPU'su gerekmez.

Neden SAM3: metinle tarif edilen nesneyi arayan bir temel modeldir. "İnsan" ve "araç" için veri toplayıp ağ eğitmek gerekmedi. Aranan kavram, modele sabit olarak gömülen iki metin gömülümüdür ("person", "vehicle").

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A: 4× Cortex-A53, 2× C7x/MMA hızlandırıcı, 4 GB RAM).
- **Kamera:** USB web kamerası (Alcor Micro, USB kimliği `058f:3861`), 640×480 MJPEG, kartın USB portuna bağlı.
- Referans Minimal imajda USB kamera sürücüsü (`uvcvideo`) yoktur ve `/dev/video` oluşmaz. `src/usb_kamera.c` kamerayı Linux'un usbfs arayüzünden doğrudan okur; ek paket ya da sürücü gerekmez.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Kartın hazırlanması: [docs/kart-kurulum.md](docs/kart-kurulum.md).

### Canlı uygulama

USB kamerayı karta takın, sonra kartta:

```bash
git clone https://github.com/klashain/challenge-01.git      # git yoksa önce: sudo apt install git
cd challenge-01/takimlar/beat
sudo bash kur.sh      # modeli indirir (309 MB), kurar ve "beat" komutunu ekler; bir kez yapılır
sudo beat             # uygulamayı açar; Ctrl+C ile durur
```

- **Karta HDMI monitör bağlıysa** görüntü ve kutular doğrudan monitörde çıkar; masaüstü gerekmez.
- **Monitör yoksa** kartın USB kablosuyla bağlı olduğu bilgisayarın tarayıcısında `http://192.168.7.2:8080` açılır.

Açılış yaklaşık 10 saniye sürer. Kurulumdan sonra internet gerekmez. Ek Python ya da sistem paketi de gerekmez: numpy, OpenCV, derleyici ve TIDL kitaplığı referans ortamla gelir. Seçenekler ve sorun giderme: [docs/canli-kamera.md](docs/canli-kamera.md).

### Kendi videonuzla deneme

Kamera yerine bir video dosyası verilebilir (mp4, mov, avi). Videoyu karta kopyalayıp adını yazın:

```bash
scp video.mp4 gemstone@192.168.7.2:      # bilgisayarda: videoyu USB kablosuyla bağlı karta kopyalar
sudo beat ~/video.mp4                    # kartta: video oynar, kutular üstünde çıkar
```

Video önce hazırlanır (720p'de yaklaşık videonun süresi kadar, 1080p'de iki katı), sonra gerçek hızında oynar ve bitince program kapanır. Yakındaki insan ve araçlar bulunur; görüntü yüksekliğinin %10'undan küçük nesneler kaçabilir.

### Test seti ile değerlendirme

Repo kök dizininden; `kur.sh` gerekmez. Modeli kendisi indirir, kurar ve `test-seti/`'ni ölçer, yaklaşık 4 dakika sürer:

```bash
sudo su
source /opt/t3-edgeai-env
python3 olcum/calistir.py --takim beat
```

Kartsız çalışan testler: `python3 src/test_olcum.py` ve `python3 src/test_sam3.py`.

## Model

- **Mimari:** Meta SAM3'ün (Segment Anything Model 3) görüntü dedektörü, eğitimsiz küçültülmüş. Giriş 336×336 (özgün 1008×1008). Görüntü kodlayıcı (ViT) 32 yerine 22 katman, DETR kodlayıcı 6 yerine 5, sorgu çözücü 6 yerine 4 katman, 200 yerine 120 sorgu. Metin kodlayıcısı, video izleyici ve maske kolu çıkarıldı. Ayrıntı: [docs/hizlandirma.md](docs/hizlandirma.md).
- **Model biçimi:** TIDL 11_00_00_00 ile derlenmiş 44 parça; çoğu 8 bit, ana akış ve normlar 16 bit. ONNX Runtime kullanılmaz, parçalar TIDL-RT ile doğrudan çalıştırılır.
- **Model dosyaları:** HuggingFace'te tek arşiv (309 MB); bağlantı ve SHA256 özeti [model/indir.txt](model/indir.txt)'de.
- **Görev türü:** Nesne tespiti, 2 sınıf: `insan` (0), `arac` (1; otomobil, kamyon, otobüs).
- **Başarım metriği ve gerekçesi:** mAP@0.5. Görev, nesnenin hem yerini hem türünü bulmayı gerektirir. mAP, kaçırılanları ve yanlış alarmları bütün güven eşiklerinde birlikte ölçer ve tespit modellerinde yaygın, karşılaştırılabilir bir ölçüttür. 0,5 örtüşme eşiği seçildi, çünkü uygulama nesnenin varlığını ve yaklaşık yerini kullanır. Ek olarak mAP@0.5:0.95, sınıf başına AP, 0,5 güvende kesinlik ve anma, FPS ve gecikme yazılır. Hesap `src/olcum.py`'dedir ve pycocotools'un COCOeval akışını izler.
- **Eğitim verisi:** Takım model eğitmedi. SAM3, Meta'nın kendi verisiyle eğitilmiştir. Takım yalnız nicelemenin kalibrasyonu ve katman seçimi için kendi çektiği drone görüntülerinden kareler kullandı; bu kareler kişisel veri içerdiği için paylaşılmıyor.
- **Test verisi:** `test-seti/` klasöründe takımın kendi iki videosundan 150 kare: 283 insan ve 50 araç kutusu.
  - **100 insan karesi** (`kare_*`): kapalı bir salonda topla oynayan üç yetişkin; hareket bulanıklığı, birbirini kapatan ve kadrajdan kısmen çıkan kişiler var.
  - **50 araç karesi** (`arac_*`): drone'dan çekilmiş, yolda giden tek bir araba. Arkadaki iç içe park etmiş kamyonlar güvenilir etiketlenemediği için kareler sabit bir alanla kırpıldı.
  - Kutuları SAM3'ten bağımsız modeller önerdi (YOLO11l; insanlarda ayrıca SAM2.1), karelerin hepsi gözle denetlendi. Yüzler ve plaka kapatıldı.
  - Kareler kalibrasyonda ve katman seçiminde **kullanılmadı**. Araç videosunun başka kareleri, geliştirme sırasında ara sonuçları ölçmek için kullanıldı.
  - **Sınırı:** iki sahne vardır ve araç kareleri kolaydır (karede tek araba). Ayrıntı: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** Eğitim ya da ince ayar yapılmadı. Hangi katmanın ve sorgunun çıkarılacağı, orijinal SAM3'ün kendi çıktısıyla uyum ölçülerek seçildi. GELU yerine konan HardSwish'in dört sayısı en küçük karelerle uyduruldu. Geri yayılım hiçbir adımda kullanılmadı.
- **Hızlandırıcıya derleme:** `training/donusum/` betikleri ağı, C7x'in gerçekten çalıştırabildiği parçalara ayırır ve TI'ın TIDL 11_00_00_00 araçlarıyla 4 kalibrasyon örneğiyle derler. TI'ın bilgisayar benzetiminde çalışıp gerçek kartta donan işlemler (yatay softmax, 8 bit GELU, 576'dan geniş çarpım) eşdeğerleriyle değiştirildi.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **Hızlandırıcıda (iki C7x):** ağın bütün evrişim, dikkat, norm ve ileri besleme katmanları: görüntü kodlayıcı, DETR kodlayıcı ve sorgu çözücü.
  - **CPU'da (ARM Cortex-A53):** görüntünün küçültülmesi, çözücünün katmanları arasında kutuların güncellenmesi ve konum kodu (kare başına toplam ~19 ms, `src/c7x_zincir.c`), son skor hesabı ve NMS, canlı uygulamada optik akışlı takipçi.
- **Hazır model kullanıldıysa:** Meta SAM3, https://huggingface.co/facebook/sam3, SAM License (aşağıda).

## Sonuçlar

T3 Gemstone O1'de `olcum/calistir.py` ile, internetsiz, `test-seti/`'nin **100 insan karesi** üzerinde:

| | Değer |
|---|---|
| mAP@0.5 (yalnız insan) | **0,979** |
| mAP@0.5:0.95 | 0,617 |
| Kesinlik / anma (0,5 güven) | 0,973 / 0,894 |
| FPS (SAM3, görüntü başına) | 0,81 |
| Gecikme ortalama / p95 (ms) | 1237 / 1272 |

**50 araç karesi test setine sonradan eklendi ve kartta henüz ölçülmedi.** Bu yüzden `olcum/calistir.py`'nin 150 karede vereceği sonuç yukarıdaki tablodan farklı olacaktır. Bilgisayarda (GPU) 150 karenin sonucu:

| 150 kare, GPU | mAP@0.5 | insan | araç |
|---|---|---|---|
| Orijinal SAM3, 1008×1008 | 1,000 | 1,000 | 1,000 |
| Küçültülmüş SAM3, 336×336, kayan nokta | 0,991 | 0,982 | 1,000 |

İki ayrı ölçümde 100 karenin 100'ünde tespitler birebir aynı çıktı (`tahminler.json`). 0,5 güvende 283 kişiden 253'ü bulundu, 7 fazladan kutu çıktı.

**Küçültme ve hızlandırma doğruluktan ne götürdü?** Üç satır da aynı 100 insan karesinde, aynı metrik koduyla:

| | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|
| Orijinal SAM3, 1008×1008, bilgisayar GPU'su | 1,000 | 0,953 |
| Küçültülmüş SAM3, 336×336, kayan nokta, GPU | 0,983 | 0,626 |
| **Kartta, C7x, 8/16 bit** | **0,979** | **0,617** |

Kişiler neredeyse hep bulunuyor; asıl kayıp kutuların hassasiyetinde ve giriş boyunun küçülmesinden geliyor.

**Ek ölçüm: farklı sahneler ve araç.** Test seti yalnız iki sahnedir ve araç kareleri kolaydır. Bu yüzden kartta ikinci bir ölçüm yapıldı: COCO 2017 doğrulama kümesinden kurallı seçilmiş 100 fotoğraf (134 insan, 47 araç; en küçük nesne görüntü yüksekliğinin %10'u). Bu görüntüler repoda değildir; aynı seti `training/coco_olcumu_hazirla.py` üretir.

| COCO, 100 fotoğraf | mAP@0.5 | insan | araç |
|---|---|---|---|
| Orijinal SAM3, GPU | 0,900 | 0,893 | 0,907 |
| **Kartta, C7x** | **0,785** | **0,769** | **0,801** |

Çeşitli sahnelerde beklenmesi gereken başarım bu ikinci tablodakidir.

**Hızlandırıcının kazancı.** 336×336 girişte bir görüntünün süresi, geliştirme sırasında kartta ölçülen adımlarla:

| Düzen | Süre |
|---|---|
| Yalnız CPU (4× A53, ONNX Runtime, INT8; ilk sürüm) | 22 sn |
| C7x, parçalar sırayla yüklenerek (`src/yedek_motor`) | 1,44 sn |
| C7x, bütün parçalar hep yüklü (`src/c7x_zincir.c`) | **1,20 sn** |

**Canlı kamera.** SAM3 saniyede yaklaşık 0,8 kare işler. Aradaki karelerde kutuları ARM'da çalışan optik akışlı takipçi taşır; ekrandaki kutular bu yüzden **yaklaşık 10 FPS** güncellenir (640×480 görüntüyle; karta bağlı monitörde 1280×720 görüntüyle 5-7 FPS). Gerçek kamerayla 15 dakikalık kesintisiz çalışmada görüntü en az 8,8, ortanca 9,6 FPS oldu, bellek sızıntısı görülmedi.

**Sınırları:**
- Görüntüye yeni giren nesne hemen değil, yaklaşık 1,4-2,6 saniye sonra işaretlenir.
- Uzaktaki küçük nesneler kaçar: giriş 336×336'dır.
- Kamera ve araçlar hızlı hareket ederken araçların çoğu kaçar. Kartta canlı oynatılan drone kliplerinde, orijinal SAM3'ün çıktısına göre yakın nesnelerde AP@0.5 insan için 0,64-0,68, araç için 0,15-0,16 ölçüldü.

## Demo videosu

https://www.youtube.com/watch?v=1ZsP9j9wwwc

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. SAM3'ün kendisi Meta'nındır. Takımın yaptığı:

- **Eğitimsiz küçültme:** 3,4 GB'lık ağırlıklar yaklaşık 340 MB'a indi; küçük girişte kayan konum hesapları düzeltildi.
- **C7x'e uyarlama:** SAM3'ün bütün katmanlarının gerçek kartta çalışan eşdeğerleri (`training/donusum/kart_bloklari.py`, `cozucu_bloklari.py`).
- **Kendi çalıştırma motoru:** `src/c7x_zincir.c` ve `src/c7x_havuz.c`. 63 parça kopyası iki C7x çekirdeğinin belleğinde üst üste hazır tutulur; insan ve araç iki çekirdekte aynı anda aranır. TI yazılımında karşılaşılan sınırlar ve çözümleri: [docs/hizlandirma.md](docs/hizlandirma.md).
- **Sürücüsüz USB kamera okuyucu** ve **takipçi:** `src/usb_kamera.c`, `src/takip.py`.
- **Değerlendirme hattı ve test seti:** `src/degerlendir.py`, `src/olcum.py`, `training/test_seti_hazirla.py`.

`src/olcum.py`'deki metrik kodu takımın aynı yarışma için yazdığı önceki denemeden gelir.

## Kullanılan yapay zekâ araçları

Claude Code (Anthropic): dönüştürme ve derleme betiklerinin, C motorunun, kamera ve takip kodunun, testlerin ve belgelerin yazılmasında; kart üzerindeki deney ve ölçümlerin yürütülmesinde kullanıldı. Konu, yöntem kararları (eğitim yapmama, SAM3'ü kullanma) ve donanım kurulumu takıma aittir.

## Takım ve lisans

- **Takım:** beat
- **Takım Kaptanı:** klashain
- **Üyeler:** klashain, AyberkTheGrift
- **Danışman:** Var
- **Lisans:** Bu repodaki kod ve belgeler referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın. **Model ağırlıkları bu lisansın dışındadır:** aşağıya bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - **SAM3 (Meta)** ve ondan türetilen model dosyaları: SAM License, [model/SAM_LICENSE.txt](model/SAM_LICENSE.txt), https://huggingface.co/facebook/sam3. Lisans yeniden dağıtıma izin verir; askerî amaçlı ve lisansta sayılan diğer yasaklı kullanımlara izin vermez.
  - **Test kareleri:** takımın kendi çekimi
  - **COCO 2017** (yalnız ek ölçüm, görüntüler repoda değil): etiketler CC BY 4.0, https://cocodataset.org
  - **YOLO11l** (Ultralytics, AGPL-3.0, https://github.com/ultralytics/ultralytics) ve **SAM2.1** (Meta, Apache-2.0, https://github.com/facebookresearch/sam2): yalnız test karelerinin etiket önerisi için, bilgisayarda; repoda dosyaları yok
  - NumPy, BSD-3-Clause, https://github.com/numpy/numpy
  - OpenCV, Apache-2.0, https://github.com/opencv/opencv
  - libjpeg-turbo, IJG / BSD-3-Clause, https://github.com/libjpeg-turbo/libjpeg-turbo
  - TI TIDL-RT ve Vision Apps (kartta referans ortamla gelir), Texas Instruments Text File License, https://github.com/TexasInstruments/edgeai-tidl-tools
  - PyTorch, Hugging Face Transformers, ONNX, ONNX Runtime ve TI edgeai-tensorlab (yalnız bilgisayarda dönüştürme ve derleme için): BSD-3-Clause, Apache-2.0, Apache-2.0, MIT, BSD-3-Clause
