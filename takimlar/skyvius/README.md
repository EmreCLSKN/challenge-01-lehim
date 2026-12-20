# SKYVİUS: Drone Tespiti, Takibi ve Yaklaşma Süresi Kestirimi

T3 Gemstone O1 üzerinde, USB kameradan alınan görüntüde drone'ları C7x hızlandırıcısında gerçek zamanlı tespit eden, izleri takip eden ve her iz için kutu boyutunun değişiminden yaklaşma süresini (TTC) kestiren, tamamen çevrimdışı çalışan bir uygulama.

Geliştirme süreci, seçimlerin gerekçeleri ve bütün karşılaştırmalar: [docs/GELISTIRME.md](docs/GELISTIRME.md).

## Problem ve kullanım senaryosu

**Problem.** Küçük drone'lar ucuz, hızlı ve yakın mesafede ani belirir; radarda zor görünürler. Bir drone'u görmek tek başına yetmez, asıl soru şudur: *Bu drone bize doğru mu geliyor ve ne kadar zamanımız var?* Mesafeyi doğrudan ölçmek için radar, lidar ya da çift kamera gerekir. Tek kamerada ise drone'un gerçek boyutu bilinmediği için mesafe bulunamaz. Bu proje mesafeyi hiç hesaplamaz: yalnızca drone'un kutusunun (bbox) görüntüde ne kadar hızlı büyüdüğüne bakarak çarpışmaya kalan süreyi bulur ve uyarı verir. Drone'un gerçek boyutunu bilmek gerekmez; tek kamera ve küçük bir kart yeter.

**Sistem ne yapar?** USB kameradan gelen her karede:

1. Drone'ları C7x hızlandırıcısında tespit eder,
2. Her drone'a bir kimlik verip kareler boyunca izler (aynı drone tek iz olarak kalır, sahte izler elenir),
3. Her iz için **çarpışmaya kalan süreyi (TTC)** ve istenirse kutunun belirlenen bir boyuta ulaşmasına kalan süreyi hesaplar,
4. Süre 2 saniyenin altına inince **alarm** verir; isteğe bağlı olarak yasak bölgeye giren drone'u da bildirir,
5. Sonucu HDMI monitörde ya da tarayıcıda gösterir; istenirse işlenmiş videoyu kaydeder (`--kaydet`) ve çıkışta alarm özetini yazar.

**Kullanım senaryoları:**

- **Tesis ve etkinlik alanı koruması:** Yere sabitlenmiş, gökyüzüne bakan kamera (projedeki düzenek budur). Alana yaklaşan drone erken fark edilir ve "kaç saniyede gelir" bilgisiyle görevliye uyarı verilir; sabit duran ya da uzaklaşan drone alarm üretmez.
- **İHA üzerinde çarpışma uyarısı:** Gövdeye takılan kamerayla, yaklaşan başka bir hava aracının uyarısı pilota ya da uçuş kontrolcüsüne iletilir. Kamera döndüğünde oluşan sahte büyümeyi kalibrasyonla açısal boyut ayıklar (aşağıda).
- **İHA yarışmaları ve hedef takibi:** Takımımızın da içinde olduğu İHA yarışmalarında hedef drone'un tespiti, kimlikle takibi ve yaklaşma süresinin kestirimi doğrudan kullanılır.

**Neden uçta (kart üzerinde)?**

- **Bağlantı:** Sahada ağ bağlantısına güvenilemez; sistem internetsiz çalışır.
- **Gecikme:** 2 saniyelik bir uyarıda görüntüyü buluta gönderip yanıt beklemek kabul edilemez. Kartta bir karenin tespiti 17 ms sürer.
- **Gizlilik:** Görüntü kartın dışına çıkmaz.
- **Güç ve boyut:** Küçük ve düşük güçlü bir kart; İHA'ya ya da sahaya kolayca yerleştirilir.

**Başarı ölçütlerimiz:** drone'u doğru bulmak (mAP@0.5), canlı kamerada gerçek zamanlı çalışmak, alarmı zamanında vermek ve sabit ya da uzaklaşan drone için sahte alarm üretmemek. Hepsi kartta ölçülmüştür (bkz. "Sonuçlar").

**Yaklaşma süresi nasıl hesaplanır?** Görüntüdeki boyut, gerçek boyut / mesafe ile orantılıdır. Sabit hızla yaklaşan bir drone için 1/boyut zamanla doğrusal azalır; bu doğrunun sıfıra indiği an çarpışma anıdır. Doğrunun eğiminden çarpışma süresi τ = s / (ds/dt) bulunur; kutu kenarının bir eşiğe (s_eşik) ulaşmasına kalan süre ise τ·(1 − s/s_eşik)'tir (alan eşiği A için s_eşik = √A). Böylece **drone'un gerçek boyutu ya da mesafesi bilinmeden**, yalnızca görüntüden süre kestirilir. Ayrıntı: `src/analiz.py`.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S), C7x hızlandırıcı
- **Kamera:** e-con See3CAM_24CUG (AR0234 global shutter), USB 3.0 UVC (UYVY 1280×720, 60/120 fps kipi; USB 2.0 portunda 15 fps'e düşer). Çözümde kullanılan tek sensör kameradır; karttaki IMU ve barometre kullanılmadı (gerekçe: [docs/GELISTIRME.md](docs/GELISTIRME.md), bölüm 10).
- **Kameranın karta uyarlanması:** Kamera kartın imajında kendiliğinden çalışmadı. UVC çekirdek modülleri eksikti, kuruldu. `/dev/video0-1` kartın video kodeki olduğu için kamera adından otomatik bulunur. Otomatik pozlama ve USB 2.0 portu kare hızını 15 fps'e düşürdüğü için manuel pozlama ve USB 3.0 kullanılır (kamera 1280×720'de 120 fps verir). OpenCV MJPG'yi CPU'da çözdüğü için UYVY seçildi: kamera → model zinciri 15,9'dan 27,9 FPS'e çıktı.


Solda T3 Gemstone O1 (fanlı soğutucuyla), sağda USB 3.0 kablosuyla karta bağlı See3CAM_24CUG kamera bulunuyor.

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum: ek Python ya da apt paketi gerekmez (requirements.txt ve apt.txt boş).
# onnxruntime-tidl 1.15, OpenCV ve NumPy t3-gem-o1-edgeai ortamıyla gelir. Kod, kartta OpenCV 4.5.4 / NumPy 1.26.4
# (19 Aralık temiz kurulum) ve OpenCV 5.1.0 / NumPy 2.2.6 (20 Aralık ölçümleri) ile çalıştırılmıştır.
# Derlenmiş model repoda: model/meta8_n/ (model/*.onnx + artifacts/). Kartta derleme gerekmez.
pip install -r requirements.txt

# Uygulamayı çalıştırma (canlı kamera; hızlandırıcı root ister). Kamera adından otomatik bulunur
# (/dev/video0-1 kartın video kodekidir, kamera değil).
cd takimlar/skyvius/src

# a) Karta HDMI ile takılı monitörde (masaüstü olmayan Minimal imaj).
#    Not: --hdmi bilgisayarda benzetilmiş ekran belleğiyle denendi; demo videosu b) yoluyla çekildi.
sudo -E bash -c 'source /opt/t3-edgeai-env; python3 ana.py --model ../model/meta8_n \
    --kaynak kamera --esik 0.30 --ayna-kapali --kamera-fps 120 --kenar-esik 200 --hdmi'

# b) Ekransız: görüntü aynı ağdaki bir bilgisayarın tarayıcısında, http://KART_IP:8080
sudo -E bash -c 'source /opt/t3-edgeai-env; python3 ana.py --model ../model/meta8_n \
    --kaynak kamera --esik 0.30 --ayna-kapali --kamera-fps 120 --kenar-esik 200 \
    --gosterme --yayin 8080'
# Video dosyasıyla: --kaynak video.mp4 --kaydet cikti.mp4 --gosterme
# Yalnızca kamera görüntüsü (kamerayı yönlendirmek, odak/pozlama; model yok, root gerekmez):
#   python3 canli_yayin.py

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim skyvius
```

`--kenar-esik` kutu kenarının (√(genişlik×yükseklik), piksel) ulaşacağı eşiği verir; ekranda her iz için "esige X.Xs" yazılır (alan eşiği A için √A verin). Kutu göreli olarak saniyede `--min-buyume`'den (0,15) yavaş büyüyorsa süre hesaplanmaz: benzer hızla gidiliyor demektir. `--ttc-esik` (varsayılan 2 sn) çarpışma süresi bundan kısa olunca alarm verir; alarm kutunun kırmızıya dönmesiyle gösterilir. Bütün seçenekler: [src/README.md](src/README.md).

## Model

- **Mimari:** YOLOv8n, SiLU yerine ReLU etkinleştirmeli (TIDL dostu varyant), giriş 416×416, RGB, /255
- **Model biçimi:** ONNX (opset 11), TIDL ile INT8 derlenmiş; meta-mimari tip 8 (prototxt: `model/meta8_n/model/yolov8n_meta8.prototxt`)
- **Model dosyaları:** `model/meta8_n/model/yolov8n_meta8.onnx` (12,6 MB) ve derlenmiş TIDL dosyaları `model/meta8_n/artifacts/` (5 MB), repo içinde; indirme gerekmez
- **Görev türü:** Nesne tespiti (tek sınıf: drone) + çoklu nesne takibi + yaklaşma süresi kestirimi
- **Başarım metriği ve gerekçesi:** mAP@0.5. Görevin amacı drone'un görüntüde bulunması ve yaklaşık yerinin doğru verilmesidir; sıkı kutu hizasından çok varlığın ve konumun doğru bulunması önemlidir, bu yüzden IoU eşiği 0,5 seçildi. mAP, bütün eşiklerdeki kesinlik-duyarlılık dengesini tek sayıda topladığı için çalışma eşiğinden bağımsız bir karşılaştırma verir. Canlı uygulamanın çalışma eşiğindeki (0,30) kesinlik, duyarlılık ve F1 de `ek_metrikler`'e yazılır: yanlış alarm (kesinlik) ve kaçan drone (duyarlılık) sahada doğrudan hissedilen hatalardır. Hesap `src/metrik.py` içindedir.
- **Eğitim verisi:** Seraphim drone alt kümesi (CC BY 4.0): farklı ortam ve ışık koşullarında drone görüntüleri, tek sınıf (`drone`), YOLO biçiminde (`sinif x_merkez y_merkez genislik yukseklik`, normalize) etiketli görüntüler. Toplam 75.134 görüntü: 73.134 eğitim, 2.000 doğrulama. Veri seti repoda paylaşılmamaktadır.
- **Test verisi:** `test-seti/`: 325 görüntü (640×640 JPEG), 329 drone kutusu, tek sınıf; nesne tespiti düzeni (`goruntuler/`, `etiketler/` YOLO `.txt`, `siniflar.txt`). Görüntüler Seraphim'in resmî test bölümündendir; eğitimde ve doğrulamada kullanılmamıştır, eğitim verisiyle ad ve md5 çakışması olmadığı kontrol edilmiştir. Açık ve bulutlu gökyüzü, çim, kum, deniz, köprü, şehir, iç mekân, gece, ürün fotoğrafları ve kumanda ekranı görüntüleri içerir; bir kısmı veri setinin kendisinde döndürülmüş ve gürültülü olarak bulunan zorlu görüntülerdir. Görüntülerin hepsi tek tek incelenmiştir: tanınabilir yüz (şartname md. 8) ve stok fotoğraf filigranı yoktur.
- **Eğitim süreci:** Ultralytics 8.4.237 ile COCO ön-eğitimli `yolov8n` ağırlıklarından, SiLU yerine ReLU etkinleştirmeli model tanımıyla ince ayar (14 Aralık 2026), giriş 416×416, PC'de (Ubuntu 24.04, NVIDIA RTX 4080 Laptop GPU, Python sanal ortamı, ultralytics 8.4.237). Betik: `training/egit_kendi.py`; ayarlar `training/args.yaml`, epoch epoch sonuçlar `training/results.csv`. 30 epoch, batch 32 (73.134 eğitim görüntüsüyle yaklaşık 68.600 iterasyon), tek sınıf; eğitim yaklaşık 1 saat sürdü. Son epoch doğrulama sonucu (2.000 doğrulama görüntüsü, float32): mAP@0.5 0,957, mAP@0.5:0.95 0,659. Ayrıntı: [training/README.md](training/README.md).
- **Hızlandırıcıya derleme:** TI edgeai-tidl-tools ile PC'de (x86) INT8 derleme, meta-mimari tip 8 (`CODE_TYPE_DIST2BBOX`, sigmoid skor, NMS 0,45, `keep_top_k` 100). Ortam: eğitimle aynı PC, Python 3.10, onnxruntime-tidl 1.15.0, onnx 1.14.0, TI edgeai-tidl-tools 11_00_06_00 (r11.0, C7x firmware 11_00_00_00); kartın SDK'sı (11_00_00) ile uyumludur. Betikler: `training/hazirla_meta8.py` (5×5 MaxPool → iki 3×3, meta-mimari prototxt'i) ve `training/compile_meta8.py` (INT8; kalibrasyon için doğrulama bölümünden 30 görüntü). Her derleme, aynı ONNX'in CPU'daki float32 çıktısıyla kutu kutu karşılaştırıldı (`src/test_meta8_kutu.py`).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağın **180 düğümünün 180'i** C7x'te çalışır (`Offloaded Nodes - 180, Total Nodes - 180`); DFL kutu çözme ve NMS de meta-mimari sayesinde hızlandırıcıdadır. CPU'da yalnızca giriş hazırlığı (letterbox ölçekleme, BGR→RGB, /255) ve kutuların özgün görüntü boyutuna geri ölçeklenmesi kalır. Takip (ByteTrack tabanlı, Kalman filtreli) ve yaklaşma hesabı CPU'da numpy ile yapılır.
- **Hızlandırıcıya taşırken çözülen sorunlar:**
    - SiLU aktivasyonlu model C7x'te takıldı; ReLU ile yeniden eğitilen model tamamen hızlandırıcıda çalışır.
    - DFL katmanları (Reshape/Transpose/Softmax) genel katman olarak derlendiğinde tensör şekline göre takılma ve çökme görüldü; meta-mimari tip 8 bu işi TIDL'in kendi YOLOv8 bloğunda yapar.
    - Bu blok kutu girişinde DFL'li 64 kanal (4 kenar × 16) bekler: DFL'siz (reg_max=1) model derlenir ama kutular yanlış çıkar. Bu yüzden DFL'li yapı korunmuş, model DFL'den hemen önce kesilmiştir.
    - 5×5 MaxPool katmanları eşdeğer iki ardışık 3×3 MaxPool'a bölünmüştür.
- **Hazır model kullanıldıysa:** Hazır bir drone modeli kullanılmadı. Model, açık bir drone veri setiyle (Seraphim alt kümesi), Ultralytics YOLOv8n'in COCO ön-eğitimli başlangıç ağırlıklarından ince ayarla eğitildi (AGPL-3.0).

**Model seçimi: TI YOLOX-nano-lite'a göre kazanç.** İlk aday, takım arkadaşlarımızın TI edgeai-modelmaker ile eğittiği YOLOX-nano-lite modeliydi (`drone_v2`, 271/271 düğüm C7x'te). İki model aynı kartta, aynı ilk test setinde (100 görüntü, C7x, eşik 0,30) ve aynı bilinen cevaplı yaklaşma videosunda karşılaştırıldı:

| | YOLOX-nano-lite (`drone_v2`) | YOLOv8n-ReLU (`meta8_n`, seçilen) |
|---|---|---|
| mAP@0.5 | 0,968 | 0,951 |
| mAP@0.5:0.95 (kutunun ne kadar doğru oturduğu) | 0,551 | **0,729** |
| Kesinlik / duyarlılık | 0,873 / 0,960 | **0,959** / 0,930 |
| İlk çarpışma alarmı (doğrusu 4,00 sn) | 0,53 sn (yanlış, 3,47 sn erken) | **4,03 sn** |
| Alarm olayı sayısı | 6 (açılıp kapanıyor) | **1** |
| TTC bağıl hatası, ortanca / p90 | %25,6 / %72,3 | **%5,5 / %16,4** |
| C7x'te model süresi | 9,6 ms | 9,9 ms |

mAP@0.5'te YOLOX biraz önde görünür; ama yaklaşma süresi kutunun boyutundan hesaplandığı için belirleyici olan kutunun doğru oturmasıdır (mAP@0.5:0.95'te +0,18). YOLOX'un titreyen kutuları TTC'yi bozup 3,5 sn erken sahte alarm verdirdi; YOLOv8n-ReLU ile alarm doğru anda ve tek kez geldi, yanlış tespit oranı da düştü (kesinlik 0,873 → 0,959). Hız iki modelde aynıdır. Ayrıntı: [docs/GELISTIRME.md](docs/GELISTIRME.md), bölüm 4.

## Takip ve yaklaşma süresi

- **Takipçi:** `bytetrack_fo` (varsayılan). ByteTrack'in iki aşamalı eşleştirmesi (düşük skorlu tespitler yalnızca var olan izleri sürdürür) ve Kalman filtresi; yaklaşma hesabına filtrelenmiş kutu boyutu verilir, boyutu öngörüden aykırı tespitler yaklaşma geçmişine yazılmaz. Gerçek bir FPV uçuş kaydında (1624 kare) en basit takipçiye göre kutu boyutu titremesini %5,0'dan %2,2'ye indirdi. Karşılaştırma düzeneği: `src/kiyas_takip.py`, `src/senaryo.py`, `src/olcum.py`.
- **Benzer hız eşiği:** kutunun göreli büyüme hızı (ds/dt)/s 0,15 1/sn'nin altındaysa (TTC ≈ 6,7 sn'den uzun) çarpışma süresi ve eşiğe kalan süre gösterilmez. Ölçü piksel hızı değil göreli büyüme olduğu için uzak küçük ve yakın büyük kutuya aynı ölçüyle bakar.
- **Manevra ayrımı:** genişlik ve yükseklik ayrı izlenir. Gerçek yaklaşma ikisini aynı oranda büyütür; dönüş/eğilme çoğunlukla tek kenarı değiştirir. Oranlar ayrışırsa sahte yaklaşma alarmı üretilmez.
- **Kamera kalibrasyonu ve açısal boyut:** Aynı drone, kamera dönüp görüntü kenarına kaydığında perspektif ve lens bozulması yüzünden büyük görünür; kullandığımız lensle merkezde 60 px görünen nesne sağ kenarın ortasında ~86 x 71 px görünür. Bu büyüme sahte "yaklaşıyor" kararı üretir. Bu yüzden kutunun kenar orta noktaları kalibrasyonla bozulmasız ışın yönlerine çevrilir, kutunun açısal boyutu ölçülür ve "merkezde kaç piksel olurdu" olarak yaklaşma hesabına verilir (`src/kalibrasyon.py`). Açısal boyut kameranın dönmesiyle değişmez, yalnızca mesafeyle değişir; bunun için IMU gerekmez. Kalibrasyon: OpenCV satranç tahtası yöntemi, 1280×720, 64 poz, 29 mm kare, yeniden izdüşüm hatası 0,09 px; fx = 980,6, fy = 982,6 piksel; görüş açısı 66,3° yatay, 40,2° dikey, 73,6° çapraz (`src/kalibrasyon_see3cam_1280x720.npz`). Kamerada varsayılan olarak açıktır; kare boyutu kalibrasyonunkinden farklıysa kendiliğinden kapanır, video kaynağında `--kalibrasyon` ile açılır, `--kalibrasyon yok` ile kapatılır.
- **Doğrulama:** `python3 test_takip.py` (17 test), `test_takip_kf.py` (11), `test_olcum.py` (8), `test_kalibrasyon.py` (4); kamera, model ve root gerekmez. `test_kalibrasyon.py`, gerçek kalibrasyonun lens modeliyle 10 m'deki sabit bir drone'u kamera 30° dönerken izler: piksel boyutuyla 75 kararın 45'i sahte "yaklaşıyor", açısal boyutla 0.
- **Sınırlar:** sabit yaklaşma hızı varsayılır; τ uzadıkça (uzak, yavaş drone) belirsizlik büyür. Kutu görüntü kenarına değince boyut eksik ölçülür. Kalibrasyon yalnızca aynı kamera, lens, odak ve çözünürlük kipinde geçerlidir.

## Sonuçlar

Bütün sayılar T3 Gemstone O1 üzerinde ölçülmüştür (Ubuntu 22.04.5, t3-gem-o1-edgeai 11.0-3, SDK 11_00_00; root, internetsiz). Doğruluk `test-seti/` (325 görüntü, 329 drone) ile, C7x sütunu resmi betikle (`sudo python3 olcum/calistir.py --takim skyvius`), CPU sütunu aynı ONNX modelin kartın işlemcisinde float32 çalıştırılmasıyla (`src/degerlendir.py --cpu`), 20 Aralık 2026:

| | C7x (INT8) | Kartın CPU'su (4× Cortex-A53, float32) |
|---|---|---|
| mAP@0.5 | **0,974** | 0,960 |
| Kesinlik / duyarlılık / F1 (eşik 0,30) | 0,962 / 0,933 / 0,948 | 0,951 / 0,939 / 0,945 |
| Doğru / yanlış / kaçan (eşik 0,30) | 307 / 12 / 22 | 309 / 16 / 20 |
| FPS | **60,3** | 2,4 |
| Gecikme ortalama / p95 (ms) | 16,6 / 17,9 | 413,9 / 421,8 |

Süre ölçümü ön işlemi (640×640 görüntünün 416×416'ya letterbox ölçeklenmesi, RGB, /255), çıkarımı ve kutuların geri ölçeklenmesini kapsar; diskten okuma dahil değildir. mAP@0.5 tüm noktalı (VOC) interpolasyonla, model eşiği 0,01'de hesaplanır (`src/metrik.py`). Hızlandırıcı, aynı ön işlemle görüntü başına süreyi 413,9 ms'den 16,6 ms'ye indirir (yaklaşık 25 kat); bu sürenin ~10 ms'si C7x çıkarımı, kalanı CPU'daki ön işlemdir. INT8'e çevirmek doğruluğu düşürmemiştir (mAP@0.5: C7x 0,974, float32 0,960).

**Hızlandırıcının kendi hızı** (`src/fps_olc.py`, 416×416, bellekteki görüntü, 300 tekrar; 180/180 düğüm C7x'te):

| Ölçüm | Değer |
|---|---|
| Yalnız model (C7x) | 9,8 ms → 101,7 FPS |
| Sıralı uçtan uca (ön işlem + model + çözme), tek kare gecikmesi | 16,3 ms (5,8 + 10,0 + 0,5) → 61,4 FPS |
| Paralel akış (ön işlem ayrı iş parçacığında) | 91,7 FPS |

Aynı görüntüde hızlandırıcının kutusu CPU'daki float32 kutuyla karşılaştırıldı (`src/test_meta8_kutu.py`, test setinden `2071.jpg`): merkez 2, kenar boyları 4 piksel içinde aynı.

**Canlı uygulama:** Kamerada tam zincir (kamera + tespit + takip + yaklaşma) 25,6 FPS'tir, tarayıcı yayını açıkken 22–24,5 FPS; sınır modelde değil, OpenCV'nin USB kameradan kare okumasındadır (~35 ms/kare).

![Hız](docs/grafik/1_hiz.png)

**Yaklaşma süresi:** Bilinen cevaplı yaklaşma videosunda (`src/yaklasma_videosu.py`, çarpışma anı 6,0 sn, kartta, meta8_n) ilk alarm 4,03 sn'de (doğrusu 4,00), TTC bağıl hatası ortanca %5,5, p90 %16,4, yanlılık 0,00 sn; arka planda sabit duran ikinci drone 123 kare boyunca hiç alarm vermedi. Gerçek bir FPV uçuş kaydında (162 sn) tek alarm, drone'un gerçekten yaklaştığı anda. Ayrıntı ve takipçi kıyasları: [docs/GELISTIRME.md](docs/GELISTIRME.md).

Bu testin kartta işlenmiş kaydı: [docs/video/yaklasma_suresi_deneme.mp4](docs/video/yaklasma_suresi_deneme.mp4) (5 sn). Yaklaşan drone (#2) için süre her karede azalır ve 2 sn'nin altına inince kutu kırmızıya döner, alarm verilir; sabit duran drone (#3) "sabit" olarak kalır ve alarm üretmez.

## Demo videosu

[Video Bağlantısı](https://youtu.be/VoSEzxJ5VaY?si=-y6GdZDv0D3XAH-L)


## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Takip ve yaklaşma katmanının ilk sürümü bilgisayarda, Ultralytics modeliyle yazıldı; bu yarışmada yapılanlar:

- Kartın hazırlanması: Edge AI yığını, C7x'i açan device tree overlay'i, kamera ve rpmsg sorunlarının çözümü
- Tek sınıflı YOLOv8n-ReLU modelinin eğitimi ve C7x'e tam derlenmesi (DFL ve meta-mimari tip 8 çözümü, 180/180 düğüm)
- Kart tarafı TIDL tespitçisi (`src/tespit_tidl.py`) ve canlı uygulamanın kartta çalışır hâle getirilmesi (kamera boru hattı, tarayıcı yayını, HDMI çıkışı)
- Kalman ve ByteTrack tabanlı takipçiler ve kıyas düzeneği (`src/takip_kf.py`, `src/kiyas_takip.py`)
- Kamera kalibrasyonuyla açısal boyut, benzer hız eşiği, eşiğe kalan süre
- Değerlendirme betiği, test seti, bilinen cevaplı yaklaşma videosuyla TTC doğrulaması ve kartta bütün ölçümler

## Kullanılan yapay zekâ araçları

Claude ve Claude Code (Anthropic): hata ayıklama, TIDL derleme sorunlarının çözümü, eğitim ve derleme betikleri,belgeler ve grafikler için kullanıldı.

## Takım ve lisans

- **Takım:** SKYVİUS
- **Takım Kaptanı:** Azraaygun
- **Üyeler:** Azraaygun, EnesHaksever, tuugbagul, Enesdrdnz, mtayyildiz14
- **Danışman:** Yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLOv8 (başlangıç ağırlıkları ve eğitim kodu): AGPL-3.0, https://github.com/ultralytics/ultralytics
  - TI TIDL çalışma zamanı ve onnxruntime-tidl 1.15: TI, `t3-gem-o1-edgeai` paketiyle gelir
  - ONNX Runtime: MIT; OpenCV: Apache 2.0; NumPy: BSD-3-Clause; PyYAML: MIT; ONNX: Apache 2.0
  - Eğitim ve test veri seti: [Seraphim Drone Detection Dataset](https://huggingface.co/datasets/lgrzybowski/seraphim-drone-detection-dataset), Łukasz Grzybowski (Seraphim Defence Systems), 2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Veri setinin bir alt kümesi kullanılmıştır.
- **T3 Gemstone topluluk forumu:** [tugbagul](https://community.t3gemstone.org/u/tugbagul/summary), [azra_aygun](https://community.t3gemstone.org/u/azra_aygun/activity), [enes_durudeniz](https://community.t3gemstone.org/u/enes_durudeniz/), [enes_haksever](https://community.t3gemstone.org/u/enes_haksever), [mtayyildiz](https://community.t3gemstone.org/u/mtayyildiz)
