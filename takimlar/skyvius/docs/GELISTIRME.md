# Geliştirme süreci, seçimler ve karşılaştırmalar

Bu belge projenin nasıl geliştirildiğini, hangi seçeneklerin neden seçildiğini ve neyle karşılaştırıldığını anlatır. Bütün sayılar T3 Gemstone O1 üzerinde ölçülmüştür; ölçüm koşulu her tablonun altında yazar. Kısa özet ve çalıştırma için ana [README](../README.md).

İçindekiler: [1. Problem ve yöntem](#1-problem-ve-yöntem) · [2. Donanım ve sensörler](#2-donanım-ve-sensörler) · [3. Kartın hazırlanması](#3-kartın-hazırlanması) · [4. Model](#4-model) · [5. Doğruluk](#5-doğruluk) · [6. Hız](#6-hız) · [7. Takip](#7-takip) · [8. Yaklaşma süresi](#8-yaklaşma-süresi) · [9. Kamera kalibrasyonu](#9-kamera-kalibrasyonu) · [10. IMU kullanmama kararı](#10-imu-kullanmama-kararı) · [11. Sınırlar](#11-sınırlar) · [12. Kronoloji](#12-kronoloji)

## 1. Problem ve yöntem

Amaç: takip edilen İHA'nın görüntüdeki kutusunun alanı ya da kenar uzunluğu, belirlenen bir eşiğe ne kadar sürede ulaşacak?

Platformların gerçek boyutu bilinmediği için yöntem **ölçekten bağımsızdır**. Görüntüdeki boyut s ≈ f·S/Z (f odak uzaklığı, S gerçek boyut, Z mesafe). S sabit olduğundan 1/s mesafeyle orantılıdır ve sabit hızla yaklaşan bir nesnede zamanla doğrusal azalır. Bu doğrunun eğiminden:

- çarpışma süresi (TTC): **τ = s / (ds/dt)**
- kutu kenarının s<sub>eşik</sub>'e ulaşmasına kalan süre: **t<sub>eşik</sub> = τ · (1 − s / s<sub>eşik</sub>)** (alan eşiği A için s<sub>eşik</sub> = √A)

Ne drone'un gerçek boyutu ne mesafesi gerekir. Zincir:

```
kamera → tespit (C7x) → takip (kimlik + Kalman) → analiz (TTC, eşiğe kalan süre, manevra, bölge) → ekran / alarm / yayın
```

## 2. Donanım ve sensörler

| Bileşen | Değer |
|---|---|
| Kart | T3 Gemstone O1, TI AM67A (J722S), 4× Cortex-A53, 2× C7x DSP + MMA |
| Yazılım | Ubuntu 22.04.5, çekirdek 6.12.24-ti, t3-gem-o1-edgeai 11.0-3, arm-tidl-j722s 11.0.0-2, onnxruntime-tidl 1.15.0, OpenCV 4.5.4, numpy 1.26.4 |
| Kamera (tek sensör) | e-con See3CAM_24CUG: AR0234 global shutter, USB 3.0 UVC, UYVY 1280×720 |

Kamera için ölçümle belirlenen kurallar:

| Kural | Neden |
|---|---|
| USB 3.0 portu | UYVY 720p'nin 60/120 fps kipleri yalnızca SuperSpeed'de açılır; USB 2.0'da 15 fps (1,84 MB/kare × 60 = 110 MB/s) |
| UYVY, MJPG değil | OpenCV MJPG'yi CPU'da çözüyor: kamera → model MJPG 15,9 FPS, UYVY 27,9 FPS |
| Manuel pozlama (312) | Otomatik pozlamada kamera 15 fps'e düşer |
| Karanlıkta kazanç, pozlama değil | Kazanç pozlama süresini uzatmadan parlatır; uzun pozlama kare hızını çökertir |

Global shutter, pervaneli ve hızlı hareket eden hedefte rolling shutter bozulmasını önler. Kartta IMU ve barometre var; neden kullanılmadıkları [bölüm 10](#10-imu-kullanmama-kararı)'da.

## 3. Kartın hazırlanması

| Sorun | Belirti | Çözüm |
|---|---|---|
| Edge AI yığını yok | onnxruntime, TIDL yok | `t3-gem-o1-edgeai` paketi |
| C7x açılmıyor | `bad phdr ... Failed to load program segments` | Edge AI overlay'i (`k3-am67a-t3-gem-o1-edgeai-apps.dtbo`): varsayılan bellek haritası firmware'in beklediği bölgeleri ayırmıyordu |
| Yanlış video aygıtı | `/dev/video0-1` Wave5 VPU kodeki | Kamera adından otomatik bulunuyor (`ana.py`, `canli_yayin.py`) |
| 15 fps tavanı | Otomatik pozlama, USB 2.0 port | Manuel pozlama, USB 3.0 port |
| Yanlış renk | İlk betik modele BGR veriyordu | Model RGB bekliyor |
| Rastgele TIDL hatası | `Unable to create TX channels` | Açılışta rpmsg yarışı; rpmsg modülleri önce yükleniyor |
| GStreamer yavaş | Bu UVC kamerada 4,8 fps | OpenCV V4L2 yolu |

## 4. Model

### 4.1 Adaylar

İki tek sınıflı (`drone`), 416×416 girdili model kartta yan yana denendi:

| | drone_v2 | **meta8_n (seçilen)** |
|---|---|---|
| Mimari | TI YOLOX-lite (MMDetection) | YOLOv8n, SiLU yerine ReLU (Ultralytics 8.4.237) |
| C7x'e inen düğüm | 271 / 271 | 180 / 180 |
| Kartta son işlem | NMS hızlandırıcıda | DFL kutu çözme + NMS hızlandırıcıda (meta-mimari tip 8) |

ReLU bilinçli bir seçim: TIDL'de SiLU'dan verimli çalışır ve tam offload'u kolaylaştırır. Meta-mimari tip 8 sayesinde TIDL çıkışı doğrudan `[1, 100, 6]` (x1, y1, x2, y2, skor, sınıf) olur; CPU'ya yalnızca giriş hazırlığı ve kutuların geri ölçeklenmesi kalır.

Ön işlemde iki tuzak: model **RGB** bekler, ve YOLOv8 letterbox'ı görüntüyü kareye **ortalar** (YOLOX sol üste yaslar). Geri ölçeklemede aynı kaydırma geri alınmazsa kutular sistematik kayar.

### 4.2 Seçim: mAP@50 değil, kutu kalitesi belirledi

![İki model](grafik/3_modeller.png)

*İlk test seti (100 görüntü, 19 Aralık), C7x, eşik 0,30. mAP@50'de eşitler; kutunun ne kadar iyi oturduğunu ölçen mAP@50-95'te ve kesinlikte meta8_n önde.*

TTC, 1/boyut'un eğimine dayanır; kutu titrerse eğim gürültüye boğulur. Aynı yaklaşma videosunda (bölüm 8), aynı takip koduyla, tek değişken model:

| | drone_v2 | meta8_n |
|---|---|---|
| İlk alarm (doğrusu 4,00 sn) | 0,53 sn (3,47 sn erken, yanlış) | **4,03 sn** |
| Alarm olayı | 6 (açılıp kapanıyor) | **1** |
| TTC bağıl hata, ortanca / p90 | %25,6 / %72,3 | **%5,5 / %16,4** |
| TTC yanlılığı | +0,32 sn | **+0,00 sn** |

Yalnızca mAP@50'ye bakılsaydı drone_v2 seçilirdi. Uygulamanın gerçek ölçütü alarm katmanındaydı.

### 4.3 Kuantizasyonun bedeli

İlk test setinde (100 görüntü, 19 Aralık); son test setindeki karşılaştırma README'nin "Sonuçlar" bölümündedir.

| meta8_n, eşik 0,30 | CPU float32 | C7x INT8 |
|---|---|---|
| mAP@50 | 0,960 | 0,951 |
| mAP@50-95 | 0,758 | 0,729 |
| Kesinlik / duyarlılık | 0,959 / 0,940 | 0,959 / 0,930 |
| Süre / görüntü (ön işlem dahil) | 920,2 ms | 21,2 ms (43×) |

## 5. Doğruluk

**Son test seti (teslim):** 325 görüntü (640×640), 329 drone kutusu, tek sınıf; veri setinin eğitimde kullanılmayan test bölümünden. Görüntülerin hepsi tek tek incelendi: tanınabilir yüz ve stok fotoğraf filigranı yok. Bu setteki sonuçlar README'nin "Sonuçlar" bölümündedir.

**İlk test seti (19 Aralık, değiştirildi):** 100 görüntü (640×640), her birinde 1 drone. Bu sette tanınabilir yüzler ve stok fotoğraf filigranları bulunduğu için (şartname md. 8, lisans) teslimden önce yukarıdaki setle değiştirildi. Aşağıdaki tablo, grafik ve kaçak analizi bu ilk sete aittir. Drone boyutu (√(gen×yük)) en küçük 10, ortanca 94, en büyük 640 piksel.

| Ölçüm | mAP@50 | mAP@50-95 | Kesinlik | Duyarlılık | Doğru / yanlış / kaçan |
|---|---|---|---|---|---|
| Ölçüm aracı, C7x, eşik 0,30 | 0,951 | 0,729 | 0,959 | 0,930 | 93 / 4 / 7 |
| **Resmi betik** (`olcum/calistir.py`) | **0,9456** | – | 0,959 | 0,930 | 93 / 4 / 7 |

Resmi betiğin mAP'i tüm noktalı (VOC) interpolasyonla ve model eşiği 0,01'de hesaplanır; fark yöntemden gelir.

![Eşik taraması](grafik/2_esik.png)

*F1 en yüksek 0,30'da (0,944); canlı uygulamanın önerilen eşiği bu.*

Kaçanların çoğu 40 pikselin altında. Beklenmedik tek kaçak 97 piksellik bir drone (skor 0,11).

## 6. Hız

![Hız](grafik/1_hiz.png)

| Aşama (canlı kamera, 720p UYVY) | Ortalama | p95 |
|---|---|---|
| Kameradan kare okuma (OpenCV, ayrı iş parçacığı) | 43,6 ms | 59,4 ms |
| Tespit toplam (letterbox + C7x + çözme) | 25,6 ms | 30,9 ms |
| Takip | 0,1 ms | 0,2 ms |
| Analiz | 0,0 ms | 0,0 ms |

Darboğaz kamera okuması: kamera 120 fps verebiliyor, OpenCV'nin V4L2 yolu kare başına ~35 ms harcıyor. Okumayı ayrı iş parçacığına almak (kamerada kuyruk dolunca en eski kare atılır: canlı uyarıda bayat kare gecikmedir) ve gereksiz aynalamayı kapatmak tam zinciri **19,0 → 25,6 FPS** yaptı. Tarayıcı yayını açıkken (`--yayin`) 22–24,5 FPS ölçüldü.

## 7. Takip

Takipçi takılabilir bir arayüzle yazıldı (`src/takipciler.py`); altı yöntem aynı tespitlerle kıyaslandı. Kalman takipçileri yalnızca numpy kullanır (kartta scipy yok; Macar ataması elle yazıldı).

**Seçilen `bytetrack_fo`:**

- ByteTrack'in iki turlu eşleştirmesi: önce güvenilir tespitler (skor ≥ 0,30), sonra düşük skorlular (0,10–0,30) yalnızca **onaylı** izleri sürdürür; aday izi ayakta tutamaz. Lens kiri, bulut parçası gibi sabit, zayıf sahte kaynaklar böyle elenir.
- Onay: 10 karenin 6'sında güvenilir tespit; kimlik onaydan sonra verilir.
- Yaklaşma hesabına Kalman'la **filtrelenmiş** boyut verilir; boyutu öngörüden aykırı tek karelik kutular geçmişe yazılmaz.
- Son gözlemden kurtarma: sert dönüşte kimlik yeni bir adaya kaçmaz.

### 7.1 Gerçek uçuş kaydı

Hareketli bir FPV platformundan 1624 karelik (162,5 sn, 10 fps) kayıt meta8_n'den bir kez geçirildi, bütün yöntemler aynı tespitleri gördü. Referans başka bir sistemin çıktısı (kesin doğru değil); anlamlı olan yöntemler arası fark.

![Takipçiler](grafik/4_takipciler.png)

| Yöntem | Bulma % | Uyuşmayan / dk | Sahte iz (kare) | TTC'ye giren boyut titremesi |
|---|---|---|---|---|
| ham model (takipsiz) | 98,3 | 60,6 | – | %5,0 |
| basit | 96,9 | 12,9 | 32 | %5,0 |
| bytetrack_f | 97,4 | 48,7 | 119 | %2,2 |
| **bytetrack_fo** | 97,4 | 16,6 | 32 | **%2,2** |
| kalman_f | 93,9 | 82,3 | 207 | %2,2 (18 kopma) |
| ocsort | 97,6 | 17,0 | 35 | %5,0 |

![Zaman çizelgesi](grafik/7_fpv_zaman.png)

`basit` en az uyuşmayan kutuyu verdi ama kadraj kenarında kimliği kaybediyor ve TTC'ye titrek boyut veriyor. `ocsort` FPV'de iyi ama TTC titremesi yüksek ve sabit kamera senaryolarında zayıf. `bytetrack_f`, düşük skorlarla sahte izleri uzun süre canlı tuttu; `_fo` kuralı bunun için eklendi.

Aynı kayıt tam uygulamayla (`ana.py`, eşik 200 px) işlendiğinde 162 saniyede **tek alarm** çaldı (96. sn), o anda drone gerçekten yaklaşıyor.

### 7.2 Benzetimli sabit kamera senaryoları

7 senaryo × 10 tohum, 25 fps (`src/kiyas_takip.py`). Sayılar sıralama için güvenilir, mutlak değer için değil.

| Senaryo | Ölçüt | basit | bytetrack_f | bytetrack_fo | ocsort |
|---|---|---|---|---|---|
| Yaklaşma (T = 6 sn) | boyut titremesi % | 5,72 | 1,03 | **1,03** | 1,03 |
| | alarm gecikmesi sn / kesinti | −0,14 / 0,70 | +0,00 / 0,10 | **+0,00 / 0,10** | −0,16 / 0,70 |
| Uzak titrek drone (10–16 px) | kapsama % / onay sn | 53,5 / 0,64 | 81,0 / 0,47 | 77,7 / 0,84 | 55,2 / 0,64 |
| Hızlı manevra (500 px/sn) | kapsama % / kimlik değişimi | 58,7 / 7,1 | 85,4 / 0,6 | 84,3 / 0,5 | 47,9 / 1,0 |
| Kalabalık | yanlış iz sn/dk | 22,4 | 34,7 | 24,4 | 24,6 |
| Hepsi | yanlış alarm | 0 | 0 | 0 | 0 |

`bytetrack_fo`'nun tek bedeli: uzak ve skoru eşik çevresinde titreyen drone'da onay ~0,4 sn gecikiyor. Alarm yakın mesafede çaldığı için alarm zamanlaması değişmiyor.

## 8. Yaklaşma süresi

Her iz için (zaman, 1/boyut) noktalarına ağırlıklı en küçük kareler doğrusu uydurulur (`src/analiz.py`):

- **Hızlı tahmin** (alarm verir): ağırlık her 0,3 sn yaşta e kat düşer, 0,9 sn'den eski noktalar katılmaz; iz 0,5 sn görülmeden karar yok.
- **Yavaş tahmin** (yalnızca eğilim): son 3 sn eşit ağırlıklı; karar oranın kendi belirsizliğinin 3 katını aşınca verilir.
- **Manevra ayrımı**: genişlik ve yükseklik ayrı izlenir; gerçek yaklaşma ikisini aynı oranda büyütür, dönüş/eğilme çoğunlukla tek kenarı. Ayrışırsa sahte yaklaşma üretilmez.
- **Benzer hız eşiği** (`--min-buyume`, 0,15 1/sn): kutunun göreli büyüme hızı (ds/dt)/s bunun altındaysa süre hesaplanmaz; benzer hızla gidiliyor demektir. Göreli ölçü olduğu için uzak küçük ve yakın büyük kutuya aynı ölçüyle bakar. 0,15 ≈ TTC 6,7 sn'den uzun.
- **Alarm**: onaylı, bu karede görülen iz için TTC < 2 sn (`--ttc-esik`). Alarm kutunun kırmızıya dönmesiyle gösterilir.

**Doğrulama:** gerçek bir test görüntüsündeki drone, bilinen bir yasayla büyütülerek bilinen cevaplı yaklaşma videosu üretildi (`src/yaklasma_videosu.py`): 42 → 329 piksel, çarpışma anı 6,0 sn, gerçek TTC(t) = 6 − t. Drone'u model kendisi buluyor.

| t (sn) | Gerçek TTC | Tahmin | Hata | Durum |
|---|---|---|---|---|
| 2,00 | 4,00 | 4,04 | +0,04 | yaklaşıyor |
| 4,00 | 2,00 | 2,04 | +0,04 | yaklaşıyor |
| **4,20** | **1,80** | **1,84** | **+0,04** | **ALARM** |
| 4,60 | 1,40 | 1,33 | −0,07 | ALARM |
| 5,00 | 1,00 | 0,95 | −0,05 | ALARM |

Bütün kareler: TTC mutlak hata ortanca 0,11 sn, bağıl hata ortanca %5,5, yanlılık 0,00 sn. Arka planda sabit duran ikinci drone hiç alarm vermedi.

![Video kareleri](grafik/6_video_kareleri.jpg)

*Aynı video kartta `--kenar-esik 200` ile (t = 1,5 / 3,0 / 4,0 / 4,6 sn). İzin ilk saniyesinde, drone 42–60 piksel iken, tahmin titrek (1,5 sn'de 3,0 gösteriyor, doğrusu 4,5); alarm eşiğinin çok üstünde olduğu için yanlış alarm üretmiyor.*

## 9. Kamera kalibrasyonu

Kamera dönüp drone görüntü kenarına kaydığında, perspektif ve lens bozulması yüzünden büyük görünür: bu lensle merkezde 60 px olan nesne sağ kenarın ortasında ~86 × 71 px. Bu, sahte "yaklaşıyor" üretir.

Çözüm (`src/kalibrasyon.py`): kutunun kenar orta noktaları kalibrasyonla bozulmasız ışın yönlerine çevrilir, aradaki açı ölçülür ve "merkezde kaç piksel olurdu" (2·f·tan(θ/2)) olarak yaklaşma hesabına verilir. Açısal boyut dönmeyle değişmez; merkezde piksel boyutuna eşit olduğu için piksel eşikleri aynen kullanılır.

Kalibrasyon: OpenCV satranç tahtası, 1280×720, 64 poz, 29 mm kare, yeniden izdüşüm hatası 0,09 px; fx = 980,6, fy = 982,6; görüş açısı 66,3° × 40,2° (çapraz 73,6°). Aynı kameranın 1920×1200 kalibrasyonu da vardı ama 720p kipi bunun düz küçültmesi değil (fx 932 olurdu, 980 ölçüldü); kullanılmadı.

![Kalibrasyon](grafik/5_kalibrasyon.png)

| Test (`src/test_kalibrasyon.py`) | Piksel boyutu | Açısal boyut |
|---|---|---|
| Sabit drone, kamera 3 sn'de 30° dönüyor: "yaklaşıyor" kararı | 45 / 75 | **0 / 75** |
| Drone 1 m/sn yaklaşırken kamera dönüyor: TTC (gerçek 3,03 sn) | – | **3,07 sn** |
| Merkezde 60×40 px kutu | 60 × 40 | 59,99 × 40,00 |

## 10. IMU kullanmama kararı

ROS 2 / ArduPilot DDS üzerinden IMU eklemek değerlendirildi; eklenmedi:

- Eşik görüntüde tanımlı; fiziksel boyut ya da mesafe gerekmiyor. Ölçekten bağımsız yöntem tam bu soruyu yanıtlıyor.
- Kamera dönmesi görüntü ölçeğini birinci mertebede değiştirmez; kalan etki (perspektif + lens) bölüm 9'daki kalibrasyonla IMU'suz giderildi.
- Düzenekte kamera yerde sabit; gövde hareketi yok.
- Jüri kartında ArduPilot ve ROS 2 yok; değerlendirme IMU'ya bağlı olamaz. Stabilize gimbal varsa gövde IMU'su kameranın dönüşünü de vermez.
- IMU'nun gerçekten işe yarayacağı yerler: kamera bir İHA'ya takılırsa görüş hattı açısal hızı (sabit kerteriz = çarpışma rotası), hızlı dönüşte takipçinin öngörüsü, hareket bulanıklığı. Gerekirse ROS 2 yerine MAVLink (`pymavlink`, ATTITUDE mesajı) çok daha hafif bir yol.

## 11. Sınırlar

- TTC "bu hızla devam ederse" süresidir; drone hızlanırsa gerçek süre kısalır. τ uzadıkça belirsizlik büyür.
- Süre, drone'un kamera hizasına gelme süresidir; yanından geçecek drone için de "yaklaşıyor" diyebilir (görüş hattı açısal hızı henüz kullanılmıyor).
- Kutu görüntü kenarına değince boyut eksik ölçülür.
- 40 pikselin altındaki droneler kaçakların çoğunu oluşturuyor; uzak drone'un onayı ~0,4 sn gecikebilir.
- Kalibrasyon yalnızca aynı kamera, lens, odak ve 1280×720 kipinde geçerli; başka bir kartta (Jetson) yapıldı.
- Hızın sınırı kamera okuması; hızlandırıcının ancak üçte biri kullanılıyor.
- Gerçek drone ile uçuş testi henüz yapılmadı: canlı kamerada elde tutulan drone ile denendi (bulundu, tek kimlikle izlendi, yaklaşma/uzaklaşma yönü doğru), FPV uçuş kaydı ve sentetik yaklaşma videosuyla ölçüldü.

