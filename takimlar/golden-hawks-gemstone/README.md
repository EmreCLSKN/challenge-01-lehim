# Deprem Yardım Ağı: uçta insan ve araç tespiti, insan görülünce SOS Wi-Fi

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
| Raspberry Pi Camera Module V2 | Sony IMX219, 8 MP; 1920×1080 @ 30 FPS ham Bayer olarak kullanılır | MIPI CSI-2, "Camera Cable Standard-Mini" kablo, kartta **J11** soketi (CSI0). Çalıştırma: `sudo ./calistir.sh --kaynak csi0` (CSI1'e takılıysa `csi1`) |
| Bilgisayar (Mac) | Karta güç verir, canlı görüntüyü tarayıcıda gösterir | USB-C |
| Wi-Fi (isteğe bağlı) | `wlan0` arayüzü varsa SOS erişim noktası gerçekten açılır; yoksa simüle edilir | kart üstü / USB |

Canlı test T3 binasında yapıldı; düzenek sokağı yukarıdan görecek şekilde kuruldu:

![Düzenek](docs/duzenek.jpg)

**Çekim yeri:** canlı testin ve demo videosunun çekildiği bina. Plaka ve yayalar bulanıklaştırıldı.

![Çekim yeri](docs/cekim-yeri.jpg)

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
 YOLOX-nano-lite: tüm ağ + kutu çözme + NMS (tek TIDL alt grafiği, 1,46 GMAC, 8 bit)     [C7x/MMA]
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

- **Mimari:** YOLOX-nano-lite (TI'nin TIDL için uyarladığı YOLOX-nano: SiLU yerine ReLU vb.), giriş
  416×416, yaklaşık 2,24 milyon parametre, 1,46 GMAC.
- **Model biçimi:** ONNX (opset 17) + TIDL derleme çıktısı (`artifacts/`).
- **Model dosyaları:** [`model/yolox-nano-lite-person-vehicle/`](model/) altında, repoda (~16 MB).
- **Görev türü:** nesne tespiti, 2 sınıf: `person` (0), `vehicle` (1). SOS paylaşımını `person` sınıfı
  tetikler; `vehicle` ekranda gösterilir.
- **Başarım metriği ve gerekçesi:** **mAP@0.5**: sınıf başına AP@0.5'in ortalaması (COCO yöntemi,
  101 noktalı ara değerleme).
  - Kurtarmada asıl hata insanı kaçırmaktır. Ama her şeyi insan sanan bir model de ağı boşuna açar.
    mAP@0.5, tek bir güven eşiğine bağlı kalmadan kaçırmayı (duyarlılık) ve yanlış alarmı (kesinlik)
    birlikte ölçer.
  - IoU eşiği 0,5 seçildi. Yüksekten bakan kamerada insanlar birkaç on piksellik küçük nesnelerdir.
    Enkazda kısmen görünen bir insanın kutu sınırı da zaten belirsizdir. Bu görevde önemli olan,
    kişinin bulunması ve yaklaşık yerinin bilinmesidir; daha sıkı bir IoU eşiği, karar açısından önemsiz
    kutu farklarını cezalandırırdı.
  - Ek metrik olarak, canlı uygulamanın çalıştığı 0,15 eşiğinde **insan duyarlılığı (recall)** raporlanır.
  - Ayrıca mAP@0.5:0.95, sınıf başına AP, uçtan uca ve yalnız model gecikmesi raporlanır.
  - `src/degerlendir.py`'nin AP@0.5 hesabı, aynı tahminler üzerinde `pycocotools` ile aynı sonucu verdi.
- **Eğitim verisi:** Takımımızın Havacılıkta Yapay Zekâ yarışması için hazırladığı RGB hava görüntüsü
  veri seti (Roboflow: `golden-hawks/train-jttoi`, sürüm 4). Veri seti repoda paylaşılmaz.
  - **Kaynak:** VALID, VisDrone, DOTA ve Maurer UAV Multispectral veri setlerinden seçilen görüntüler;
    bir bölümünün etiketlemesini takım yaptı.
  - **Seçim gerekçesi:** VisDrone nesne ve sahne çeşitliliği, DOTA tepeden bakışta farklı açılardaki
    araçlar, VALID yere 90 derece dik çekimler, Maurer ise eşlenmiş RGB ve termal görüntüler sunar. Bu
    projede yalnızca RGB görüntüler kullanıldı.
  - **Temizleme:** Gereksiz ve kalitesiz görüntüler çıkarıldı. Aşırı öğrenmeyi (overfitting) önlemek
    için bazı örnekler azaltılıp farklı görüntülerle çeşitlendirildi.
  - **Boyut:** eğitim kümesi yaklaşık 55 bin, doğrulama kümesi 2730 görüntü. Roboflow projesinin
    genelinde 148.915 insan ve 252.843 araç kutusu vardır (17 Aralık 2026).
  - **Etiketleme biçimi:** sınırlayıcı kutu, COCO JSON.
  - **Sınıf süzme:** Yalnızca `person` ve `vehicle` tutuldu. Diğer sınıfların kutuları silindi, o
    görüntüler negatif örnek olarak kaldı.
- **Test verisi:** `test-seti/` altında, [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)'ne
  göre (YOLO etiketleri). Takımın çektiği tek videodan (854×480) her 10 karede bir alınan 105 görüntü;
  122 insan ve 1588 araç kutusu. Eğitimde kullanılmadı. Etiketler, test edilen modelden farklı ve daha
  büyük bir modelle otomatik üretildi, elle düzeltilmedi; bazı insanlar etiketsiz kalmış olabilir
  ([test-seti/README.md](test-seti/README.md)).
- **Eğitim süreci:** TI'nin COCO'da önceden eğittiği `yolox-nano-lite-mmdet-coco-416x416`
  ağırlıklarından başlanarak, TI EdgeAI-ModelMaker (`t3gemstone/edgeai-tensorlab`) ile ince ayar.
  10 epoch, batch 8, öğrenme oranı 0,002, tek GPU (Google Colab), yaklaşık 4 saat. Ayrıntılar:
  [training/README.md](training/README.md).
- **Hızlandırıcıya derleme:**
  1. Eğitilen model ONNX'e aktarıldı.
  2. EdgeAI-ModelMaker'ın derleme adımı `target_device: AM67A` ile çalıştırıldı (TIDL araçları 11.1).
  3. Model 8 bite nicemlendi. Tespit başının 9 çıkış katmanı (`cls`, `reg`, `obj` × 3 ölçek), doğruluk
     kaybını azaltmak için 16 bit bırakıldı.
  4. Kalibrasyon, eğitim kümesinden 50 görüntü × 50 tur ile yapıldı.
  5. Çıkan `artifacts/` kartta ONNX Runtime ve `TIDLExecutionProvider` ile yüklenir
     ([`src/dedektor.py`](src/dedektor.py)). Kartta Edge AI 11.0 ile çalıştığı canlı testte doğrulandı.
- **Hızlandırıcıda çalışan kısım:** Sinir ağının tamamı tek bir TIDL alt grafiği (`subgraph_0`, 122 TIDL
  katmanı) olarak C7x/MMA'da çalışır: 84 evrişimin hepsi, ReLU, MaxPool, Resize ve Concat katmanları.
  Kutu çözme ve ağın NMS adımı da `TIDL_DetectionOutputLayer` katmanı olarak bu alt grafiğin içindedir.
- **CPU'da kalan kısım:** Modelden CPU'ya kalan katman yoktur. CPU'da (Cortex-A53) ön işleme
  (yeniden boyutlandırma, dolgu, kanal sırası), skor eşiği, [`src/dedektor.py`](src/dedektor.py) içindeki
  sınıf bazlı NMS ve kutuların kare koordinatına geri çevrilmesi çalışır; canlı uygulamada bunlara
  takipçi, çizim ve JPEG eklenir. Canlı uygulamada ISP ve ölçekleme VPAC'ta, video kaydı donanım H.264
  kodlayıcıda yapılır; NV12→BGR çevirme CPU'dadır.
- **Hazır model kullanıldıysa:** Başlangıç ağırlıkları YOLOX-nano-lite COCO, Texas Instruments
  edgeai-modelzoo (BSD-3-Clause).

## Sonuçlar

**Özet:**

| | Değer | Nasıl ölçüldü |
|---|---|---|
| mAP@0.5 (insan + araç) | %44,1 | Karta derlenmiş 8 bit model, doğrulama kümesinden 500 görüntü, bilgisayarda TIDL emülasyonu |
| mAP@0.5 (insan + araç), derleme öncesi | %49,8 | Eğitilen float model, doğrulama kümesi, 2730 görüntü |
| FPS | yaklaşık 16 | T3 Gemstone O1, TIDL hızlandırıcı, 854×480 video, 1048 kare |
| Gecikme ortalama | yaklaşık 64 ms | Aynı video; ön işleme + model + son işleme |
| Gecikme p95 | ölçülmedi | |

mAP değerleri doğrulama kümesine aittir; `test-seti/` ve kart ölçümü değildir. FPS ve gecikme kartta
ölçülmüştür.

**`test-seti/` sonuçları** (105 görüntü, `src/degerlendir.py`, **bilgisayarda, CPU ile**
`--hizlandirici cpu`; kart ölçümü değildir, hız değerleri bu yüzden verilmemiştir):

| | Değer |
|---|---|
| mAP@0.5 (insan + araç) | 0,709 |
| mAP@0.5:0.95 | 0,480 |
| AP@0.5 insan / araç | 0,469 / 0,948 |
| İnsan kesinlik / duyarlılık (eşik 0,15) | 0,598 / 0,451 |

Kartta jüri ölçümü (`olcum/calistir.py`) aynı `degerlendir.sh` ile mAP@0.5, insan duyarlılığı, FPS,
gecikme ortalaması ve p95'i, ayrıca yalnız model (`session.run`) gecikmesini raporlar.

**Sınırlama:** İnsanların daha küçük göründüğü 87 görüntülük ayrı bir hava çekimi setinde (1920×1080)
mAP@0.5 0,153, insan AP 0,003 çıktı. Bu görüntülerde insanlar 416 piksellik model girişinde yaklaşık
6×6 piksele iner ve model onları bulamaz.

**Eğitimdeki doğrulama sonuçları** (float model, 2730 görüntü, `person` + `vehicle`, bilgisayarda):

| Epoch | mAP@0.5 | mAP@0.5:0.95 | Küçük | Orta | Büyük |
|---|---|---|---|---|---|
| 8 | %49,0 | %27,1 | %19,3 | %54,2 | %49,8 |
| 9 | %49,4 | %27,4 | %19,6 | %54,5 | %50,2 |
| **10 (son)** | **%49,8** | **%27,6** | **%19,9** | **%54,8** | **%50,2** |

Küçük, orta ve büyük sütunları, nesne boyutuna göre mAP@0.5:0.95 değeridir.

Karta derlenmiş model (8 bit, TIDL emülasyonu, 500 görüntü): mAP@0.5 %44,1 · mAP@0.5:0.95 %17,9
(küçük %11,7 · orta %39,2 · büyük %41,3). İki ölçümün görüntü sayısı farklı olduğu için aradaki fark
yalnızca nicemleme kaybı sayılamaz.

**Canlı test** (T3 binasında; kartın kendi kaydından, 1280×720 kamera, TIDL, aynı anda yayın ve kayıt
açık):

| | Değer |
|---|---|
| Dedektör adımı (ön işleme + TIDL + NMS) | 63–65 ms (15–16 FPS) |
| Tüm döngü (kamera → çizim → JPEG → kayıt) | 8,7–9,2 FPS |

Canlı testte dedektör adımı videodaki ölçümle aynı düzeydedir (~64 ms). Tüm döngü bundan yavaştır,
çünkü aynı CPU'da görüntü çevirme, çizim, JPEG ve kayıt da yapılır. Dedektör süresi de yalnız
hızlandırıcının süresi değildir; karenin CPU'da küçültülmesini ve NMS'yi de içerir. `degerlendir.sh` bu
yüzden yalnız `session.run` süresini ayrıca raporlar.

Yalnız CPU ile karşılaştırma için: `HIZLANDIRICI=cpu ./degerlendir.sh` (kartta). ⚠ *Sonuç eklenecek.*

## Demo videosu

[![Golden Hawks Gemstone Canlı Video](https://img.youtube.com/vi/xM03uSMHN20/hqdefault.jpg)](https://www.youtube.com/watch?v=xM03uSMHN20)

**[Golden Hawks Gemstone Canlı Video](https://www.youtube.com/watch?v=xM03uSMHN20)** (YouTube): kesintisiz ve kurgusuz
canlı çalışma çekimi. Kart, kamera düzeneği ve modelin gerçek ortamda gerçek zamanlı çalışması aynı
çekimde görünür.

## Bu yarışmadaki katkı

Veri seti, takımımızın Havacılıkta Yapay Zekâ yarışması için hazırladığı veri setidir. Bu yarışma
kapsamında yapılanlar:

- Veri setinin insan ve araç sınıflarına indirilmesi.
- YOLOX-nano-lite modelinin eğitilmesi.
- Modelin nicemlenmesi ve O1'in AM67A hızlandırıcısı için derlenmesi.
- Kart üzerinde çalışan tespit uygulaması: IMX219 kamera hattı (ISP, donanım ölçekleyici, güneş altı için
  elle pozlama), takipçi, insan görülünce açılan SOS Wi-Fi ağı, tarayıcıdan izlenen canlı panel ve
  donanım H.264 kaydı.
- Jüri değerlendirmesi için `degerlendir.sh`, mAP@0.5 ölçümü ve test seti hazırlama aracı.

## Kullanılan yapay zekâ araçları

Claude (Anthropic): uygulama kodunun, değerlendirme betiğinin ve belge taslaklarının hazırlanmasında
kullanıldı.

## Takım ve lisans

- **Takım:** Golden Hawks Gemstone
- **Takım Kaptanı:** [@yusufmervan19](https://github.com/yusufmervan19)
- **Üyeler:** [@fatih-top](https://github.com/fatih-top), [@Mangan61](https://github.com/Mangan61),
  [@mcaner27](https://github.com/mcaner27), [@ahmeterenyvs](https://github.com/ahmeterenyvs)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

| Bileşen | Kullanım | Lisans / kullanım koşulu |
|---|---|---|
| YOLOX-nano-lite ([TI edgeai-modelzoo](https://github.com/TexasInstruments/edgeai-tensorlab)) | başlangıç ağırlıkları | BSD-3-Clause |
| [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | model mimarisinin özgün hâli | Apache-2.0 |
| TI edgeai-tensorlab (ModelMaker, edgeai-mmdetection) | eğitim ve derleme | BSD-3-Clause; edgeai-mmdetection'da mmdetection'dan gelen kısımlar Apache-2.0 |
| COCO 2017 | başlangıç ağırlıklarının ön eğitimi (TI) | CC BY 4.0 |
| [DOTA](https://captain-whu.github.io/DOTA/dataset.html) | eğitim verisi | Yalnızca akademik kullanım, ticari kullanım yasak; Google Earth görüntülerinde Google koşulları geçerli |
| VisDrone | eğitim verisi | CC BY-NC-SA 3.0 (ikincil kaynağa göre: [veri seti kartı](https://huggingface.co/datasets/Voxel51/VisDrone2019-DET)) |
| [VALID](https://sites.google.com/view/valid-dataset) | eğitim verisi | Proje sayfasında lisans belirtilmemiş |
| Maurer UAV Multispectral | eğitim verisi | Lisansı bulunamadı ⚠ *kaynak bağlantısı eklenecek* |
| TI Edge AI SDK (TIDL, ONNX Runtime TIDL sağlayıcısı, GStreamer eklentileri) | kartta çıkarım, kamera hattı | `t3-gem-o1-edgeai` paketiyle gelir, repoya dahil değildir |
| [OpenCV](https://opencv.org) · [NumPy](https://numpy.org) · [PyYAML](https://pyyaml.org) | görüntü işleme, dizi işlemleri, ayar okuma | Apache-2.0 · BSD-3-Clause · MIT |
| NetworkManager ve dnsmasq | SOS Wi-Fi erişim noktası | GPL, imajla gelir |

Eğitim verisi repoda paylaşılmaz. DOTA ve VisDrone ticari olmayan kullanım koşuluna tabidir; model
yarışma ve araştırma amacıyla eğitilmiştir.
