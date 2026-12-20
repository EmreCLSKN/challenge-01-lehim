# İDRAK

Donanım farkındalıklı Edge AI ile gerçek zamanlı 2B/3B saha farkındalığı: İHA'nın önüne takılı iki kameradan, T3 Gemstone O1'in donanım hızlandırıcıları üzerinde tamamen çevrimdışı olarak derinlik haritası, nesne tespiti ve takibi, hedeflerin 3B konumu, hız vektörü ve birkaç saniye sonraki konum tahmini üretilir.

## Problem ve kullanım senaryosu

Savunma, güvenlik, arama-kurtarma ve afet yönetimi gibi saha operasyonlarında operatör, İHA görüntüsüne bakarak şu sorulara anında cevap ister: Sahada ne var (insan, araç, hava aracı, hayvan)? Nerede ve İHA'ya ne kadar uzakta? Hareket ediyor mu, nereye gidiyor, birkaç saniye sonra nerede olacak?

İDRAK bu soruları İHA'nın üzerindeki kartta cevaplar ve yer istasyonuna yalnızca sonucu gönderir. Uçta çalışmasının gerekçeleri:

- **Bağlantı:** Sahada internet yoktur ya da güvenilmezdir. Sistem kurulumdan sonra internetsiz çalışır; arayüz de dahil hiçbir dış kaynağa (CDN vb.) bağlı değildir.
- **Bant genişliği:** Kartın Wi-Fi gönderim tavanı yaklaşık 36 Mbit/s ölçüldü. İki ham kamera görüntüsü ile derinlik verisini yere aktarıp orada işlemek mümkün değil. Kart işlenmiş sonucu (sıkıştırılmış tek görüntü, derinlik görüntüsü, tespit listesi, seyrek 3B nokta bulutu) birkaç Mbit/s ile gönderir.
- **Gecikme:** Takip ve konum tahmini düşük gecikme ister. Canlı ölçümde kamera çekiminden HTTP durum yanıtına kadar medyan süre 102 ms. Video aktarımı ve tarayıcı çizimi ölçüme dahil edilmedi.
- **Gizlilik ve güvenlik:** Ham görüntünün İHA dışına çıkması gerekmez.

Operatör, aynı ağdaki dizüstü ya da tabletin tarayıcısında canlı görüntü ve tespit kutularını, derinlik haritasını, metre ölçekli üstten haritayı ve nesne tablosunu izler. 3B görünüm de seçilebilir. Hız, yön ve iki saniyelik tahmin, derinlik ve kamera konumu taze olduğunda ve hareket birkaç örnekte doğrulandığında gösterilir.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A: 4× Cortex-A53 1,4 GHz; 2× C7x DSP + MMA; VPAC (VISS ISP, MSC ölçekleyici, LDC); DMPAC (SDE stereo derinlik motoru); Wave5 video kodlayıcı; 4 GB bellek).
- **Kameralar:** 2× Raspberry Pi Camera Module v2 (Sony IMX219, 3,04 mm lens), MIPI CSI-2 üzerinden şerit kabloyla CSI0 (sol) ve CSI1 (sağ) konnektörlerine bağlı.
  - Kameralar aralarında 4 cm taban (baseline) olacak şekilde bir plakaya vidalıdır. Plaka İHA'nın önünde, 45° aşağı bakacak şekilde takılıdır.
  - CSI0 için T3'ün hazır IMX219 overlay'i kullanılır. CSI1 için IMX219 Device Tree overlay'ini kendimiz yazdık: [`src/idrak/overlay/`](src/idrak/overlay/).
- **İHA:** Takımın TEKNOFEST İHA gövdesi. Uçuş kontrolcüsü olarak aynı T3 kartında ArduPilot (ArduCopter, `t3-gem-ardupilot` paketi) çalışır ve kart üstü ICM-20948 IMU'yu kullanır.
  - İDRAK, ArduPilot'tan MAVLink (UDP 14550) ile yönelim (ATTITUDE, 50 Hz) ve varsa EKF konumunu alır. ArduPilot'un parametrelerine dokunmaz.
  - ArduPilot CPU 3'e, İDRAK CPU 0–2'ye sabitlenmiştir; uçuş kontrolü görüntü işlemeden etkilenmez.
- **Yer istasyonu:** Aynı Wi-Fi ağındaki herhangi bir tarayıcı.

Düzenek (drone gövdesi, 45° aşağı bakan iki kamera, T3-GEM-O1) demo videosunda açıkça görülmektedir: https://youtube.com/shorts/79EsaLnPbRw

### İşlem hattı ve kullanılan hızlandırıcılar

```
 IMX219 sol (CSI0)                    IMX219 sağ (CSI1)
   │ RAW10 1640×1232, 20 fps            │  ◄─ yazılım faz kilidi: sağ sensörün kare süresi (VBLANK)
   ▼                                    ▼     ayarlanarak iki kamera aynı anda çeker (fark ~0,05 ms)
 VPAC VISS (ISP, AE/AWB)              VPAC VISS (ISP; pozlama/kazanç soldan kopyalanır)
   ▼                                    ▼
 VPAC MSC ─┬─ 960×720 ──┐             VPAC MSC ─ 960×720 ─► A53: afin hizalama (sabit noktalı, ~25 ms)
           │            ▼                                   + 3 sn'de bir çevrimiçi öz-hizalama
           │   çekim zamanına (PTS) göre sol-sağ eşleme ◄────┘   (ORB + temel matris RANSAC)
           │            ▼
           │   DMPAC SDE: 960×720, 64 disparite seviyesi, medyan + doku filtresi, sol-sağ tutarlılık
           │            ▼ disparite + güven (aynı çekim anı)
           └─ 640×480 ─► C7x-MMA (TIDL): YOLOX-S-lite 640×640, 283/283 düğüm hızlandırıcıda
                                ▼
   A53: aynı çekim anının derinliği + o ana interpolasyonla IMU yönelimi
        → Kalman + Macar algoritması izleyici → hedefin 3B konumu, hızı, kısa vadeli tahmini
        → görsel odometri (FAST + Lucas-Kanade + PnP-RANSAC, 10 Hz) → GPS yokken İHA konumu
        → 8 cm voksel 3B harita (komşu ve kareler arası tutarlılık)
                                ▼
   Wave5 VPU H.264 (sol görüntü + renkli derinlik) ─► MediaMTX ─► WebRTC
   HTTP :8090 (JSON durum, voksel farkları) ─► tarayıcı (Canvas 2B ve Three.js 3B, çevrimdışı)
```

| Birim | Görevi |
|---|---|
| VPAC VISS (ISP) | Her kamera için RAW10 → NV12, otomatik pozlama ve beyaz dengesi (IMX219 DCC ayarları) |
| VPAC MSC | Sol: 960×720 (derinlik) ve 640×480 (tespit) çıktıları tek geçişte; sağ: 960×720 |
| DMPAC SDE | 960×720 stereo disparite + piksel başına güven, donanımda |
| C7x DSP + MMA (TIDL) | YOLOX-S-lite nesne tespiti (8 bit), tüm katmanlar hızlandırıcıda |
| Wave5 VPU | Sol görüntü ve renkli derinlik görüntüsünün H.264 kodlanması |
| Cortex-A53 | Sağ görüntü hizalama, kare eşleme ve faz kilidi, öz-hizalama, görsel odometri, füzyon/izleme, voksel harita, web sunucusu |
| VPAC LDC | Satranç tahtası kalibrasyonundan sonra lens bozulması düzeltme için hazır (şu an nominal kalibrasyonla kapalı) |

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum
# 1) Derleme bağımlılıkları (TIOVX GStreamer eklentileri, ONNX Runtime + TIDL ve /opt/model_zoo
#    t3-gem-o1-edgeai paketinden gelir)
sudo apt install build-essential libopencv-dev libyaml-cpp-dev
# 2) Kameralar: overlay'i kopyalayın, /boot/uEnv.txt'deki overlays= satırının sonuna
#    "k3-am67a-t3-gem-o1-csi0-imx219.dtbo k3-am67a-t3-gem-o1-csi1-imx219.dtbo" ekleyin ve kartı yeniden başlatın
sudo cp src/idrak/overlay/k3-am67a-t3-gem-o1-csi1-imx219.dtbo /boot/overlays/
# 3) Motoru derleyin
make -C src/idrak/engine -j2
# 4) Akış sunucusu: MediaMTX ikilisini (MIT lisansı) indirip src/idrak/mediamtx.yml ile servis olarak çalıştırın
# 5) İDRAK servisini kurun (açılışta kendiliğinden başlar)
sed "s|@IDRAK@|$PWD/src/idrak|" src/idrak/idrak.service | sudo tee /etc/systemd/system/idrak.service
sudo systemctl daemon-reload && sudo systemctl enable idrak

# Uygulamayı çalıştırma
sudo systemctl start idrak
# Arayüz: http://<kart-ip>:8090  (durdurma: sudo systemctl stop idrak; yalnızca tek SIGINT ile kapanır)

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim lehim
```

Ayarlar `src/idrak/run.sh` başındadır: kare hızı (`FPS=20`), kamera eğimi (`CAM_PITCH=-45`), disparite aralığı (`DISP_MAX=63`), model (`MODEL=s`). İlk açılışta sağ kamera, kaydedilmiş hizalama matrisi ([`src/idrak/kalibrasyon/hiza.yaml`](src/idrak/kalibrasyon/hiza.yaml)) ile hizalanır. Çevrimiçi öz-hizalama bu matrisi 3 saniyede bir iyileştirip `/var/lib/merlin-stereo/hiza.yaml`'a kaydeder. Mesafe ölçeği, arayüzdeki "Mesafe Kalibrasyonu" paneliyle şerit metre ölçümlerinden ayarlanabilir.

## Model

- **Mimari:** YOLOX-S-lite (YOLOX'un TI tarafından gömülü cihazlar için uyarlanmış "lite" sürümü), giriş boyutu 640×640, COCO 80 sınıf. Uygulamada tüm sınıflar tespit edilir; arayüz kategoriye göre süzer (insan, araç, hava aracı, hayvan, diğer).
- **Model biçimi:** ONNX + TIDL için derlenmiş artifacts (8 bit niceleme).
- **Model dosyaları:** [`model/`](model/): `yolox_s_lite_640x640_20220221_model.onnx`, `artifacts/`, `model.json` (giriş boyutu, sınıflar).
- **Görev türü:** Nesne tespiti. Uygulamada tespitler stereo derinlikle birleştirilip 3B konumlandırma ve takip yapılır. Derinliğin kendisi öğrenilmiş bir model değildir; DMPAC SDE donanımındaki stereo eşleme ile üretilir.
- **Başarım metriği ve gerekçesi:** mAP@0.5; ek olarak mAP@0.5:0.95, kesinlik ve duyarlılık raporlanır.
  - Uygulamada tespit kutusu derinlik haritasından mesafe örneklemek ve izleyicide hedefleri eşleştirmek için kullanılır. Bu iş için IoU 0,5 seviyesinde yerelleştirme yeterlidir.
  - Asıl önemli olan hedefi kaçırmamak ve yanlış alarm vermemektir. mAP@0.5 bu dengeyi tüm güven eşiklerinde tek bir sayıyla ölçer.
- **Eğitim verisi:** Model tarafımızca eğitilmedi. TI'ın COCO 2017 eğitim kümesiyle (yaklaşık 118 bin görüntü, 80 sınıf, kutu etiketleri; etiket lisansı CC BY 4.0) eğitip T3 Edge AI paketiyle dağıttığı hazır model kullanıldı.
- **Test verisi:** [`test-seti/`](test-seti/): COCO val2017'den alınmış 200 görüntü ve YOLO biçiminde etiketleri (`sınıf x_merkez y_merkez genişlik yükseklik`, normalize), sınıf listesi `siniflar.txt`. val2017 eğitimde kullanılmayan doğrulama kümesidir.
- **Eğitim süreci:** Eğitim ya da ince ayar yapılmadı.
- **Hızlandırıcıya derleme:** Model, t3-gem-o1-edgeai 11.0 paketinde TIDL için derlenmiş hâliyle gelir (`/opt/model_zoo/ONR-OD-8220-yolox-s-lite-mmdet-coco-640x640`; 8 bit, 12 kalibrasyon karesi). Aynı artifacts `model/artifacts/` altına kopyalandı. Çalışma zamanında ONNX Runtime'ın TIDL Execution Provider'ı ile C7x üzerinde çalışır.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - `allowedNode.txt`'ye göre 283 düğümün 283'ü tek alt çizge olarak C7x-MMA'da çalışır.
  - CPU'da yalnızca ön işleme (oran koruyarak küçültme ve dolgu) ve son işleme (eşik, kutuların ölçeklenmesi) kalır.
  - Canlı uygulamada küçültme de VPAC MSC donanımında yapılır.
- **Hazır model kullanıldıysa:** TI edgeai-modelzoo, `ONR-OD-8220-yolox-s-lite-mmdet-coco-640x640` (YOLOX mimarisi: Megvii, Apache-2.0; TI edgeai-mmdetection ile eğitilmiş, t3-gem-o1-edgeai paketiyle dağıtılır).

## Sonuçlar

YOLOX-S-lite, Nano sürümüne göre mAP@0.5'i yaklaşık %38 artırdığı için seçildi. 200 görüntülük YOLOX-S-lite değerlendirmesi `olcum/calistir.py` ile, canlı stereo uygulama çalışırken tamamlandı. Hız ve gecikme ölçümü Python ön ve son işlemesini içerir.

| Ölçüm | YOLOX-S-lite 640, teslim | YOLOX-nano-lite 416, ilk deneme |
|---|---|---|
| mAP@0.5 | **0,5009** | 0,3627 |
| mAP@0.5:0.95 | 0,3734 | 0,247 |
| Kesinlik / duyarlılık @0.5 | 0,7421 / 0,5889 | 0,727 / 0,454 |
| Kare/s | 12,57 | 27,99 |
| Gecikme ortalama / p95 | 78,01 / 99,97 ms | 35 / 45 ms |
| C7x çıkarımı ortalama / p95 | 40,66 / 45,00 ms | 11,4 / 13,0 ms |

Canlı sistem ayrıca 20 Aralık 2026'da 2× IMX219 bağlıyken ve GPS takılı değilken atölyede ölçüldü. Aşağıdaki değerler 45 saniyede alınan 642 farklı kareye ait API durum örnekleridir.

| Ölçüm | Sonuç |
|---|---|
| Stereo derinlik | Ortalama 19,9 kare/s |
| Nesne tespiti | Ortalama 19,5 kare/s |
| Haritaya yeni veri ekleme | Ortalama 8,8 kare/s |
| Çekimden HTTP durum yanıtına kadar kare yaşı | Ortalama 107 ms, p95 167 ms |
| Tespit ve derinlik eşleşmesi | Örneklerde 642/642. Motorun açılıştan sonraki ilk dakika kaydında 1.101/1.113 (%98,9). |
| Kullanılabilir görsel konum | 638/642 örnek |
| Kuramsal derinlik duyarlılığı | 4 cm tabanda, 0,25 piksel paralaks hatası varsayımıyla yaklaşık 3 cm @ 2 m, 20 cm @ 5 m, 50 cm @ 8 m |

Canlı atölye kaydında beş sabit sandalye 45 saniye boyunca kimliğini korudu. Kayıttaki durum örnekleri web panelinin hız süzgecinden yeniden geçirildiğinde sandalyelere hareket oku çıkmadı. Sentetik 61 karelik odometri testi hareketsiz görüntü, saf dönüş, öteleme, karışık hareket ve doku kaybını kapsadı. Kutunun yalnız kamera hareketiyle 30 piksel kaydığı testte nesne kimliği korundu. 320 sentetik sabit nesne karesinde hareket oku çıkmadı. Sabit hızdaki sentetik nesnenin iki saniyelik konum tahmininde hata 10 cm'nin altında kaldı.

Hızlandırıcılı ve yalnız CPU çalışmanın karşılaştırması yapılmadı.

### Sınırlamalar ve sonraki adımlar

- **Menzil ve kalibrasyon.** 4 cm taban ve 63 piksel azami dispariteyle kuramsal en yakın derinlik yaklaşık 0,50 m. İşleme üst sınırı 8 m. Nominal kamera parametreleri kullanılıyor. Mercek ve çift kamera kalibrasyonu yapılana kadar mesafeler yaklaşık değerlerdir.
- **Senkron.** Faz kilidi yazılımda çalışıyor. Hızlı kamera hareketinde kayan perde kaynaklı hata artabilir. Yakın zamanlı stereo çifti bulunamadığında o karede 2B takip sürer.
- **Konum ve tahmin.** GPS olmadan konum, görüntüde yeterli sabit doku ile IMU yönelimine bağlıdır. ArduPilot'tan taze yerel EKF konumu gelirse bu kaynak kullanılır. Kısa konum kayıplarında (2 sn'ye kadar) son konum tutulur, birikimli harita silinmez. Tahmin sabit hız varsayımıyla çalışır. Gerçek uçuşta ve GPS ile doğrulama bekliyor.

### Teslim günü yaşanan aksilikler

Sistem (stereo derinlik, nesne tespiti, takip ve 3B saha haritası) atölyede sorunsuz çalışıyordu ve yukarıdaki ölçümler o koşullarda alındı. Teslim günü, kameralar drone gövdesine sabitlenip uçuş donanımıyla birlikte çalıştırılınca beklenmeyen sorunlar çıktı. Bu yüzden 3B harita ve konum doğrulaması uçuşta tamamlanamadı.

- **Motorların kendiliğinden tıklaması.** Motor sinyali yazılımla üretilen DShot sürücüsüyle veriliyordu. Stereo hattı (kamera, SDE, C7x DMA) yüklenince bellek veriyolu gecikmeleri DShot çerçevelerinin yaklaşık dörtte birini bozdu, ESC'ler de bu bozuk çerçevelerle kısa kısa döndü. Çözüm olarak motorlar donanım ePWM çıkışına alındı. ESC kalibrasyonu ve motor yön testi yeniden yapıldı.
- **Karanlık ortamda boş derinlik.** SDE doku filtresi düşük ışıkta derinliğin büyük kısmını sildi, görsel odometri de bu yüzden koptu. Filtre varsayılan olarak kapatıldı ve derinlik doluluğu yaklaşık %45'e çıktı.
- **Hizalamanın kayması.** Çevrimiçi öz-hizalamadaki ölçek terimi yatay paralaksı da bozuyordu. Bu terim yalnız dikey eksene uygulanacak şekilde düzeltildi.
- **Haritanın sıfırlanması ve yön kayması.** Görsel odometri kısa süre kopunca harita sıfırlanıyordu, bu düzeltildi. GPS kartı takılınca kart açılmadığı için uçuş GPS'siz ve pusulasız yapıldı. Bu yüzden yön zamanla kayabiliyor.
- **Sağ kamera.** Taşıma sırasında CSI1 kamerası bir açılışta algılanmadı. Yeniden başlatınca geri geldi.

Bu düzeltmeler teslim saatine kadar yetiştirildi ama uçuşta kapsamlı olarak doğrulanamadı.

## Demo videosu

https://youtube.com/shorts/79EsaLnPbRw

Kesintisiz, kurgusuz canlı çekim: drone gövdesine 45° aşağı bakan iki IMX219 kamera, kart üzerinde stereo derinlik (DMPAC SDE), YOLOX-S nesne tespiti (C7x), takip, görsel odometri ve 3B saha haritası.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Taşıyıcı platform olarak takımın TEKNOFEST İHA gövdesi kullanıldı. Yarışma sürecinde yapılanlar:

- Uçuş kontrolcüsünün T3 Gemstone O1'e taşınması (ArduPilot ve motor çıkışları için kendi DShot çekirdek modülümüz).
- İki kameranın karta bağlanması (CSI1 için IMX219 Device Tree overlay'i).
- VPAC/DMPAC/C7x/Wave5 üzerinde stereo derinlik + nesne tespiti hattının kurulması.
- İki kameranın yazılımla zaman senkronu ve kare eşlemesi, sağ görüntünün çevrimiçi öz-hizalanması.
- Tespit–derinlik–IMU füzyonu, 3B izleme ve tahmin.
- Görsel odometri, voksel 3B harita ve çevrimdışı web arayüzü.

## Kullanılan yapay zekâ araçları

Geliştirme sırasında yapay zekâ destekli kodlama asistanları kullanıldı: kod yazımı ve hata ayıklama (GStreamer/TIOVX hattı, C++ motor, web arayüzü), donanım ve sürücü sorunlarının teşhisi ve dokümantasyon için.

## Takım ve lisans

- **Takım:** Lehim
- **Takım Kaptanı:** [EmreCLSKN](https://github.com/EmreCLSKN)
- **Üyeler:** [EmreCLSKN](https://github.com/EmreCLSKN), [oddself](https://github.com/oddself)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - YOLOX-S-lite modeli: TI edgeai-modelzoo (YOLOX: Megvii, Apache-2.0).
  - COCO 2017 veri seti (eğitim: TI; test-seti: val2017): etiketler CC BY 4.0, görüntüler Flickr kullanım koşulları.
  - T3 Gemstone Edge AI paketi (TIOVX, TIDL, edgeai GStreamer eklentileri): Texas Instruments lisansları.
  - ONNX Runtime: MIT.
  - OpenCV 4.5: Apache-2.0.
  - GStreamer: LGPL-2.1.
  - three.js r147 ve OrbitControls: MIT ([`src/idrak/web/vendor/LICENSE`](src/idrak/web/vendor/LICENSE)).
  - MediaMTX: MIT.
  - ArduPilot: GPL-3.0; ayrı bir program olarak MAVLink üzerinden kullanılır, bu repoda dağıtılmaz.
