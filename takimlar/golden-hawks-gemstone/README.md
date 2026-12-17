# Deprem Canlı: uçta insan ve araç tespiti, insan görülünce SOS Wi-Fi

T3 Gemstone O1'e bağlı kamera, afet bölgesindeki sokakları yüksekten izler. YOLOX-nano-lite modeli insanları
ve araçları kartın yapay zekâ hızlandırıcısında (TIDL, C7x/MMA) gerçek zamanlı tespit eder. Bir insan
görüldüğünde kart `ACIL_SOS` adlı bir Wi-Fi erişim noktası açarak çevredekilere internet paylaşır.

![Kartta canlı tespit: sokağı geçen kişi takip ediliyor ve SOS ağı açık](docs/canli-tespit.gif)

*Kartın kendi kaydından: mavi = araç, yeşil + Wi-Fi simgesi = internet paylaşılan insan (sokağı geçerken takip ediliyor). Sol üstte TIDL'de model süresi, toplam FPS ve erişim noktasının durumu.*

## Problem ve kullanım senaryosu

Depremden sonraki ilk saatlerde iki şey birlikte gerekir: sahada **kimin nerede olduğunu** bilmek ve
o insanların **haberleşebilmesi**. Ancak tam bu saatlerde baz istasyonları ya hasarlıdır ya da aşırı
yüklenmiştir.

Bu proje, bir çatıya, direğe ya da araca bağlanan küçük bir birimle bu iki işi birleştirir:

1. Kamera görüntüsünde **insanları** (yardım gerekebilecek kişiler) ve **araçları** (yolun açık olup
   olmadığı, kurtarma araçları) tespit eder.
2. Görüş alanında insan varsa kartın üst bağlantısını (Ethernet, USB ya da hücresel modem) bir Wi-Fi
   erişim noktasıyla paylaşır. İnsan yoksa erişim noktasını kapatır.

**Neden bulutta değil de kartta (uçta)?**

- **Bağlantı yok ya da çok kısıtlı.** Videoyu buluta göndermek için gereken bant genişliği afet anında
  yoktur. Model kartta çalıştığı için sistem internetsiz de tam çalışır; internet yalnızca paylaşılan şeydir.
- **Gecikme.** Erişim noktasını açma kararı kameranın gördüğüyle aynı anda verilmelidir. Görüntünün bir
  sunucuya gidip gelmesini beklemek bu kararı geciktirir.
- **Güç ve taşınabilirlik.** O1, USB-C'den beslenir. Bir dizüstü bilgisayarın ya da powerbank'in gücüyle
  çalışabilir; GPU'lu bir bilgisayar sahaya taşınamaz.
- **Gizlilik.** Görüntü kartı terk etmez; dışarıya yalnızca tespit sonucu ve isteğe bağlı kayıt çıkar.

## Donanım düzeneği

| Parça | Ayrıntı | Bağlantı |
|---|---|---|
| T3 Gemstone O1 | TI AM67A (J722S): 4× Cortex-A53, 2× C7x DSP + MMA yapay zekâ hızlandırıcısı, VPAC (ISP, ölçekleyici), donanım H.264 kodlayıcı | USB-C: hem güç hem USB ağı (`192.168.7.2`) |
| Raspberry Pi Camera V2 | Sony IMX219, 8 MP; 1920×1080 @ 30 FPS ham Bayer olarak kullanılır | MIPI CSI-2, "Camera Cable Standard-Mini" kablo, kartta **J11** soketi (CSI0) |
| Bilgisayar (Mac) | Karta güç verir, canlı görüntüyü tarayıcıda gösterir | USB-C |
| Wi-Fi (isteğe bağlı) | `wlan0` arayüzü varsa SOS erişim noktası gerçekten açılır; yoksa simüle edilir | kart üstü / USB |

Düzenek demoda bir binanın çatısına, sokağı yukarıdan görecek şekilde kuruldu:

![Düzenek](docs/duzenek.jpg)

Kablo takma adımları ve sorun giderme: [docs/canli-demo.md](docs/canli-demo.md).

## Sistem düzeni ve nedenleri

### Veri akışı

```
 IMX219 (1920×1080 Bayer, 30 FPS)
   │  MIPI CSI-2
   ▼
 VPAC ISP (tiovxisp)            Bayer → NV12, otomatik pozlama ve beyaz dengesi (2A)    [donanım]
   ▼
 VPAC ölçekleyici (tiovxmultiscaler)  1920×1080 → 1280×720                             [donanım]
   ▼
 appsink (yalnızca en yeni kare) → SonKare iş parçacığı                                  [CPU]
   ▼
 Ön işleme: 416×416'ya oran korunarak küçültme, gri dolgu, BGR→RGB                      [CPU]
   ▼
 YOLOX-nano-lite: tüm ağ + kutu çözümleme + NMS (tek TIDL alt-grafı, 1,46 GMAC, 8 bit)  [C7x/MMA]
   ▼
 Sınıf bazlı NMS, koordinatları kareye geri çevirme                                      [CPU]
   ▼
 Takipçi: aynı kişiye aynı numara, titremesiz kutular                                    [CPU]
   ▼
 Paylaşım: insan varsa ACIL_SOS erişim noktasını 5 dk kesintisiz aç                     [nmcli]
   ▼
 Çizim → JPEG → HTTP MJPEG akışı (port 8000)   ve isteğe bağlı   H.264 MP4 kaydı         [CPU / donanım kodlayıcı]
```

### Her aşama ne yapar, neden böyle yapıldı

**1. Kamera: CSI üzerinden ham görüntü.** USB kamera yerine MIPI CSI kamera kullanılır. Ham Bayer
görüntü doğrudan kartın görüntü işlemcisine gider; işlemci USB üzerinden gelen sıkıştırılmış görüntüyü
çözmekle uğraşmaz. Bu yüzden CPU tespitten sonraki işlere kalır. USB kamera da `--kaynak 3` ile desteklenir.

**2. ISP ve ölçekleme donanımda.** Bayer'den renkli görüntüye çevirme, otomatik pozlama ve beyaz dengesi
VPAC ISP'de, 1080p'den 720p'ye küçültme VPAC ölçekleyicisinde yapılır. Bu işler 4 çekirdekli Cortex-A53'te
yapılsaydı kare hızı ciddi biçimde düşerdi. Donanım ölçekleyici açılamazsa betik otomatik olarak işlemci
ölçekleyicisine (`videoscale`) geçer; görüntü yavaşlar ama kesilmez.

**3. Güneş için elle pozlama.** Çatıda doğrudan güneş altında otomatik pozlama yetmeyip görüntü beyaza
patlayabiliyor. `--pozlama` verildiğinde ISP'ye sensör aygıtı verilmez. Böylece ISP'nin 2A algoritması
sensörün ayarını değiştiremez. Değerler `v4l2-ctl` ile doğrudan sensöre yazılır ve akış sırasında
periyodik olarak yeniden yazılır. Tarayıcıdaki kaydırma çubuklarıyla canlı ayarlanabilir
([`src/sensor.py`](src/sensor.py)).

**4. Her zaman en yeni kare.** GStreamer hattında `queue leaky=2` ve `appsink drop=true max-buffers=1`
kullanılır. Kamera ayrı bir iş parçacığında (`SonKare`) okunur ve yalnızca son kare tutulur. Model kameradan
yavaş olduğunda eski kareler sıraya girmez, atılır. Böylece ekrandaki görüntü birkaç saniye geriden gelmez;
gerçek zamanlı kararda önemli olan gecikmenin birikmemesidir.

**5. Model hızlandırıcıda.** Ağın tamamı tek bir TIDL alt-grafı olarak C7x/MMA'da çalışır
([Model](#model) başlığında ayrıntı). CPU'da yalnızca ucuz ön/son işlemler kalır.

**6. Takipçi.** Model bir kişiyi bazı karelerde kaçırabilir ya da kutu kareden kareye biraz kayabilir.
[`Takipci`](src/paylasim.py) kutuları önce örtüşmeye (IoU), hızlı harekette örtüşme düşerse merkez
yakınlığına göre eşleştirir. Bu sayede aynı kişi aynı numarayı korur. Kutuyu iki karenin ortalamasıyla
yumuşatır. Kısa (0,7 sn'ye kadar) kayıplarda son kutuyu çizmeye devam eder, 4 sn görülmeyen kişiyi unutur.
Sonuç: ekranda yanıp sönmeyen, okunabilir kutular.

**7. SOS paylaşımı: 5 dakika kesintisiz.** İnsan görüldüğünde erişim noktası açılır ve **5 dakika boyunca
model kişiyi kaçırsa da açık kalır**. Bunun nedeni, kişinin bir ağaç ya da araç arkasına geçtiği her
saniyede ağın kapanıp açılmamasıdır. Aksi hâlde bağlanan telefonun bağlantısı sürekli kopardı. Süre
dolduğunda kamerada hâlâ insan varsa yeni süre hemen başlar. Kimse yoksa ağ kapanır; böylece boş sokağa
yayın yapılmaz ve güç harcanmaz. `nmcli` ile ağ açma 30 saniyeye kadar sürebildiği için ayrı bir iş
parçacığında yapılır; tespit döngüsü beklemez. Kartta `wlan0` yoksa erişim noktası simüle edilir ve ekranda
`simulasyon` yazar. Böylece aynı kod Wi-Fi'siz kartta da gösterilebilir.

**8. Görüntü tarayıcıda, internetsiz.** Kartın ekranı olmadığı için sonuç, kartta çalışan küçük bir HTTP
sunucusundan MJPEG akışı olarak verilir. USB ağı üzerinden (ya da `mac-izle.sh` ile SSH tüneli üzerinden)
her tarayıcı izleyebilir. Ek yazılım ve internet gerekmez.

**9. Kayıt güç kesilse de bozulmaz.** Kutulu görüntü, kartın donanım H.264 kodlayıcısıyla (`v4l2h264enc`)
MP4'e yazılır. `mp4mux fragment-duration=1000` ile dosya saniyede bir kapanabilir parçalar hâlinde yazılır;
kart beklenmedik şekilde kapansa da o ana kadarki kayıt oynatılabilir. Kayıt, gerçek FPS ölçüldükten sonra
(ilk 30 kare) açılır ki video doğru hızda oynasın. `--ham-kaydet`, test seti için kutusuz kareleri ayrıca
JPEG olarak kaydeder.

**10. Hızlandırıcıyı kilitlemeyen başlatma ve kapatma.** Hızlandırıcıyla iletişim (IPC) yarıda kesilirse
kart yeniden başlatılmadan model açılmıyor. Bu yüzden:

- [`calistir.sh`](calistir.sh) çalışan eski kopyayı `kill -9` ile değil `SIGTERM` ile kapatır ve 20 sn
  bekler.
- TI kütüphaneleri Ctrl+C sinyalini kendi üstlerine aldığı için uygulama kendi sinyal işleyicisini tüm
  başlatmalardan **sonra** kurar. Döngü bir bayrakla düzgünce biter, kayıt ve erişim noktası kapatılır.
- Kamera sürücüsü bağlı değilse bir kez bağlanır, asla ayrılmaz (unbind sürücüyü çökertiyor).
- CSI alıcısının biçimi `media-ctl` ile kameraya eşitlenir. Aksi hâlde akış "Broken pipe" ile başlamıyor.

### Klasör yapısı

```
takimlar/golden-hawks-gemstone/
├── README.md              bu dosya
├── LICENSE                MIT (referans repodaki lisans)
├── degerlendir.sh         Jüri betiği: test-seti/ ile mAP@0.5 ve hız ölçer, sonuc.json yazar
├── calistir.sh            kartta canlı uygulama: kamerayı hazırlar, Edge AI ortamını yükler, başlatır
├── mac-izle.sh            Mac'ten tek komut: klasörü karta gönderir, başlatır, tarayıcıda açar, kayıtları indirir
├── src/
│   ├── dedektor.py        TI model paketini (param.yaml) okuyup TIDL ya da CPU oturumu açan dedektör
│   ├── canli_tespit.py    kamera hattı, döngü, HTTP yayını, kayıt
│   ├── paylasim.py        takipçi, Wi-Fi erişim noktası, 5 dk paylaşım mantığı, çizim
│   ├── sensor.py          IMX219 elle pozlama ve kazanç
│   ├── degerlendir.py     mAP@0.5 (COCO yöntemi), gecikme ve FPS ölçümü
│   └── test_seti_hazirla.py  Roboflow YOLO dışa aktarmasını test-seti/ biçimine çevirir
├── model/yolox-nano-lite-person-vehicle/   derlenmiş model paketi (ONNX + TIDL artifacts + param.yaml)
├── test-seti/             siniflar.txt, goruntuler/, etiketler/ (YOLO)
├── training/              eğitimin ve derlemenin nasıl yapıldığı
└── docs/                  düzenek fotoğrafı, canlı demo kılavuzu
```

Bu yapı referans repodaki `sablon/` ile aynıdır. Böylece Jüri Heyeti'nin `olcum/calistir.py` betiği
klasörü ek ayar olmadan kurup çalıştırabilir. Canlı uygulama (`calistir.sh`) ve değerlendirme
(`degerlendir.sh`) aynı `src/dedektor.py`'yi kullanır. Böylece ölçülen model, demoda çalışan modelle
birebir aynıdır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum (kartta, bir kez; şartnamedeki referans ortam adımları)
sudo apt update && sudo apt install t3-gem-o1-edgeai git
sudo nano /boot/uEnv.txt      # overlays= satırının sonuna: k3-am67a-t3-gem-o1-edgeai-apps.dtbo
sudo reboot
git clone https://github.com/<kullanici-adi>/<fork-adi>.git && cd <fork-adi>
# Ek paket yok: requirements.txt ve apt.txt boş, model repoda (indirme yok), kurulum.sh yok.

# Uygulamayı çalıştırma (kamera J11/CSI0'da; tarayıcıda http://192.168.7.2:8000)
cd takimlar/golden-hawks-gemstone && sudo ./calistir.sh
# ya da Mac'ten tek komutla, takım klasöründe: bash mac-izle.sh --kaydet

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim golden-hawks-gemstone
```

Canlı uygulamanın tüm seçenekleri (elle pozlama, kayıt, eşik, CPU karşılaştırması, USB kamera):
[docs/canli-demo.md](docs/canli-demo.md).

## Model

- **Mimari:** YOLOX-nano-lite (TI'nin TIDL için uyarladığı YOLOX-nano: SiLU yerine ReLU vb.), giriş boyutu
  416×416, 1,46 GMAC.
- **Model biçimi:** ONNX (opset 17) + TIDL derleme çıktısı (`artifacts/`).
- **Model dosyaları:** [`model/yolox-nano-lite-person-vehicle/`](model/) altında, repoda (~16 MB).
- **Görev türü:** nesne tespiti, 2 sınıf: `person` (insan), `vehicle` (araç).
- **Başarım metriği ve gerekçesi:** **mAP@0.5**: sınıf başına AP@0.5'in ortalaması (COCO yöntemi,
  101 noktalı ara değerleme).
  - Tek bir güven eşiğine bağlı değildir; modelin tüm eşiklerdeki kesinlik-duyarlılık dengesini ölçer.
  - IoU eşiği 0,5 seçildi, çünkü yüksekten bakan kamerada insanlar birkaç on piksellik küçük nesnelerdir.
    Bu görevde önemli olan, kişinin bulunması ve yaklaşık yerinin bilinmesidir; kutunun sınırının
    piksel piksel doğru olması kararı değiştirmez.
  - Ek metrik olarak, canlı uygulamanın çalıştığı 0,4 eşiğinde **insan duyarlılığı (recall)** raporlanır.
    Bu senaryoda bir insanı kaçırmak (ağ açılmaz), yanlış alarmdan (ağ boşuna açılır) daha pahalıdır.
  - Ayrıca mAP@0.5:0.95, sınıf başına AP, uçtan uca ve yalnız model gecikmesi raporlanır.
  - `src/degerlendir.py`'nin AP@0.5 hesabı, aynı tahminler üzerinde `pycocotools` ile aynı sonucu verdi.
- **Eğitim verisi:** Roboflow'dan COCO biçiminde dışa aktarılan, `person` ve `vehicle` kutularıyla
  etiketlenmiş veri seti (sürüm 4, 13 Aralık 2026). ⚠ *Görüntü sayısı (eğitim/doğrulama), görüntülerin
  kaynağı ve veri setinin lisansı eklenecek.*
- **Test verisi:** `test-seti/` altında, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)'ne
  göre (YOLO etiketleri). Kaynağı, demo düzeneğindeki kameradan `--ham-kaydet` ile alınan, üstüne kutu
  çizilmemiş ve eğitimde kullanılmamış karelerdir. Kareler elle etiketlenir ve
  [`src/test_seti_hazirla.py`](src/test_seti_hazirla.py) ile klasöre alınır (adımlar:
  [test-seti/README.md](test-seti/README.md)). ⚠ *Örnek ve nesne sayısı, çekim yeri/tarihi eklenecek.*
- **Eğitim süreci:** TI EdgeAI-ModelMaker ile Google Colab'da, TI'nin COCO'da önceden eğittiği
  `yolox-nano-lite-mmdet-coco-416x416` ağırlıklarından ince ayar (fine-tuning). Ayrıntılar ve yeniden
  üretme: [training/README.md](training/README.md). ⚠ *Epoch sayısı ve eğitim süresi eklenecek.*
- **Hızlandırıcıya derleme:** ModelMaker'ın derleme adımı (edgeai-benchmark + TIDL araçları 11.1,
  hedef `AM67A`). 8 bit niceleme, eğitim verisinden 50 kare ile kalibrasyon. Tespit başlığının son
  evrişimleri (`cls`, `reg`, `obj`; 3 ölçek) doğruluk kaybını azaltmak için 16 bit bırakıldı. Modelin
  kartta Edge AI 11.0 ile `TIDLExecutionProvider` üzerinde çalıştığı canlı demoda doğrulandı.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x/MMA (TIDL):** ağın tamamı tek bir alt-graf (`subgraph_0`, 271 ONNX düğümünün hepsi, 122 TIDL
    katmanı). YOLOX kutu çözümleme ve NMS de buna dahildir (`TIDL_DetectionOutputLayer`). CPU'ya düşen
    ağ katmanı yoktur.
  - **CPU (Cortex-A53):** 416×416'ya oran korunarak küçültme ve float'a çevirme; çıkıştan sonra sınıf
    bazlı NMS (`cv2.dnn.NMSBoxes`) ve kutuları kare koordinatına geri çevirme; takipçi, çizim, JPEG.
  - **Diğer donanım blokları (canlı uygulamada):** ISP ve ölçekleme VPAC'ta, video kaydı donanım H.264
    kodlayıcıda yapılır. NV12→BGR çevirme CPU'dadır.
- **Hazır model kullanıldıysa:** Başlangıç ağırlıkları TI edgeai-tensorlab model zoo'sundaki
  YOLOX-nano-lite (COCO). Kodu edgeai-mmdetection (BSD-3-Clause + Apache-2.0) ve YOLOX'a (Apache-2.0)
  dayanır.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar (`sonuc.json`), TIDL hızlandırıcısında:

| | Değer |
|---|---|
| mAP@0.5 | ⚠ test seti eklendikten sonra ölçülecek |
| insan recall @0.4 | ⚠ |
| FPS (uçtan uca: ön işleme + model + son işleme) | ⚠ |
| Gecikme ortalama / p95 (ms) | ⚠ |
| Yalnız model gecikmesi (`session.run`) | ⚠ |

**Canlı demo ölçümü** (kartın ekran kaydından; 1280×720 kamera, TIDL, aynı anda yayın ve kayıt açık):

| | Değer |
|---|---|
| Dedektör adımı (ön işleme + TIDL + NMS) | 63–65 ms (15–16 FPS) |
| Tüm döngü (kamera → çizim → JPEG → kayıt) | 8,7–9,2 FPS |

Canlı demodaki dedektör süresi yalnız hızlandırıcının süresi değildir. 1280×720 karenin CPU'da
küçültülmesini, NMS'yi ve o sırada aynı CPU'yu paylaşan görüntü çevirme, JPEG ve kayıt işlerinin etkisini
de içerir. `degerlendir.sh` bu yüzden yalnız `session.run` süresini ayrıca raporlar.

Yalnız CPU ile karşılaştırma için: `HIZLANDIRICI=cpu ./degerlendir.sh` (kartta). ⚠ *Sonuç eklenecek.*

## Demo videosu

⚠ *YouTube bağlantısı eklenecek* (liste dışı ya da herkese açık). Video 30–90 saniye, kesintisiz ve
kurgusuz; kart, kamera düzeneği ve tarayıcıdaki canlı tespit aynı çekimde görünür. Kamera, test setindeki
karelerden farklı bir sahneye çevrilerek modelin test verisinden avantaj almadığı gösterilir.

## Bu yarışmadaki katkı

Model, takımın daha önce eğittiği YOLOX-nano-lite modelidir (ModelMaker çalıştırması 13 Aralık 2026).
Bu yarışma kapsamında yapılanlar:

- Modelin O1'in TIDL hızlandırıcısında çalıştırılması (`src/dedektor.py`, TI model paketini doğrudan okur).
- IMX219 kamera hattının ISP ve donanım ölçekleyiciyle kurulması, güneş altı için elle pozlama.
- Takipçi ve insan görülünce açılan SOS Wi-Fi paylaşımı mantığı.
- Tarayıcıda canlı izleme, donanım H.264 kaydı, Mac'ten tek komutla çalıştırma.
- Jüri değerlendirmesi için `degerlendir.sh`, mAP@0.5 ölçümü ve test seti hazırlama aracı.

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic):** repoyu şablona göre düzenleme, bu README ve `degerlendir.py` /
  `test_seti_hazirla.py` betiklerinin yazımı.
- ⚠ *Geliştirmede kullanılan diğer yapay zekâ araçları eklenecek.*

## Takım ve lisans

- **Takım:** Golden Hawks Gemstone (5 kişi)
- **Takım Kaptanı:** ⚠ *GitHub kullanıcı adı*
- **Üyeler:** [@Mangan61](https://github.com/Mangan61), ⚠ *diğer üç üyenin GitHub kullanıcı adları*
- **Danışman:** ⚠ *var / yok*
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

| Bileşen | Kullanım | Lisans |
|---|---|---|
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | model mimarisi | Apache-2.0 |
| [TI edgeai-tensorlab](https://github.com/TexasInstruments/edgeai-tensorlab) (ModelMaker, edgeai-mmdetection, model zoo) | eğitim, başlangıç ağırlıkları, derleme | BSD-3-Clause; edgeai-mmdetection'da mmdetection'dan gelen kısımlar Apache-2.0 |
| COCO veri seti | başlangıç ağırlıklarının ön eğitimi (TI) | etiketler CC BY 4.0, görüntüler Flickr kullanım koşulları |
| Roboflow veri seti (`deprem_person_vehicle`) | ince ayar | ⚠ *eklenecek* |
| TI Edge AI SDK (TIDL, ONNX Runtime TIDL sağlayıcısı, GStreamer eklentileri) | kartta çıkarım, kamera hattı | TI lisansları; `t3-gem-o1-edgeai` paketiyle gelir, repoya dahil değildir |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | çıkarım | MIT |
| [OpenCV](https://opencv.org) | görüntü işleme, GStreamer | Apache-2.0 |
| [NumPy](https://numpy.org) | dizi işlemleri | BSD-3-Clause |
| [PyYAML](https://pyyaml.org) | model ayarlarını okuma | MIT |
