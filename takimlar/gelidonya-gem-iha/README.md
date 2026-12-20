# Gelidonya_gem_iha: Gemstone O1 üzerinde havadan insan tespiti

Logitech BRIO kamerasının görüntüsündeki insanları Gemstone O1 üzerinde tespit eden ve işaretlenmiş H.264 görüntüyü QGroundControl'e gönderen uygulama.

## Problem ve kullanım senaryosu

Alçak irtifada aşağı bakan İHA kamerasından insanları yerel olarak tespit ediyoruz. Görüntü işleme ve model çıkarımı Gemstone O1 üzerinde gerçekleşir; bilgisayar yalnızca sonuç videosunu alır. Model nesne kimliği veya yüz tanıması yapmaz. Uçuş güvenliği ve gerçek sahada doğruluk için ayrıca saha testi gerekir.

## Donanım düzeneği

- T3 Gemstone O1, AM67A/J722S ve dahili TIDL hızlandırıcısı.
- USB 3.0 üzerinden Logitech BRIO kamera; test edilen mod 1280×720, NV12, 30 FPS.
- ArduCopter ayrı süreçte CPU 2 ve 3 üzerinde; kamera uygulaması varsayılan olarak CPU 0 ve 1 üzerinde çalışır. Bu çekirdek ayrımı referans jüri ortamında zorunlu değildir.
- QGroundControl, RTP/H.264 görüntüyü UDP 5602 portundan gösterir; model çıkarımında görev almaz.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1, Ubuntu 22.04 ve `t3-gem-o1-edgeai 11.0`. Repo kökünden aşağıdaki komutlar çalıştırılır:

```bash
python3 olcum/kontrol.py --takim gelidonya-gem-iha
sudo python3 olcum/calistir.py --takim gelidonya-gem-iha
```

Ölçüm betiği takım klasörünün kopyasını alır, `kurulum.sh` ile model arşivinin SHA-256 özetini doğrulayıp açar, ardından `degerlendir.sh` ile internet bağlantısı kapalıyken `test-seti/` üzerindeki AP@0.50 değerini hesaplar. Sonuç `sonuclar/<tarih-saat>/gelidonya-gem-iha/cikti/sonuc.json` dosyasına yazılır. Model arşivi repoda bulunduğundan çalışırken indirme gerekmez.

Canlı kamera uygulaması, repo klonlandıktan ve model açıldıktan sonra takım klasöründen başlatılır. Önce `v4l2-ctl --list-devices` ile BRIO'nun gerçek yakalama düğümünü doğrulayın; `/dev/video2` varsayılandır. `--host` değerine görüntüyü alan bilgisayarın IP adresini yazın.

```bash
cd takimlar/gelidonya-gem-iha
sudo bash kurulum.sh
sudo bash src/start_person_brio_nv12_gstinput.sh --host 10.130.22.51 --device /dev/video2 --cpus 0,1 --cv-threads 2
```

QGroundControl'de video kaynağı UDP h.264, port 5602 olmalıdır. IP ve video alıcısı yalnızca canlı gösterim içindir; `degerlendir.sh` bunları kullanmaz. Kaynak kod `src/`, eğitim ve derleme betikleri `training/` altındadır.

## Model

- **Mimari:** Texas Instruments model zoo `ONR-OD-8220` tabanlı YOLOX-S-Lite, tek `person` sınıfı, 640×640 giriş.
- **Model biçimi:** ONNX ve AM67A için önceden üretilmiş TIDL artefaktları; `model/person_yolox_s_lite_sdk11.tar.gz`.
- **Model dosyaları:** ONNX, prototxt, `param.yaml`, `dataset.yaml`, TIDL ağ ve I/O dosyaları arşivdedir. `kurulum.sh` bunları `model/person_yolox_s_lite_sdk11/` altına açar.
- **Görev türü:** Nesne tespiti.
- **Başarım metriği ve gerekçesi:** Tek sınıflı AP@0.50, insan kutularının etiketlerle en az 0.50 IoU örtüşmesini ve güven sırasını birlikte ölçer. Ölçüm betiği 101 noktalı interpolasyon kullanır; küçük nesnelerdeki başarımı tek başına garanti etmez.
- **Eğitim verisi:** TU Graz Semantic Drone Dataset'in kişi çokgenlerinden türetilmiş kutular ve DJI Mini düşük irtifa insan verisinin `Detection/Batch-1` bölümü. Birleştirilmiş yerel sette 1422 eğitim, 189 doğrulama, 129 ayrılmış test görüntüsü vardır; kutular COCO biçiminde tutulmuştur. Eğitim görüntüleri repoda paylaşılmaz.
- **Test verisi:** TU Graz Semantic Drone Dataset. `test-seti/goruntuler` içinde 75 görüntü (eğitimden ayrılmış), `test-seti/etiketler` altında bunların YOLO etiketleri vardır.
- **Eğitim süreci:** Hazır COCO `person` sınıfı ağırlıklarından ince ayar. 50 epoch üst sınırı, erken durdurma, AMP, EMA, batch 4. Seçilen kontrol noktası epoch 45. Kodlar `training/` altındadır; özgün veri ve eğitim ortamı ayrıca gerekir.
- **Hızlandırıcıya derleme:** WSL üzerinde `edgeai-tidl-tools-11_00_06_00`, AM67A hedefi, 8 bit, 50 kalibrasyon görüntüsü ve beş kalibrasyon yinelemesi. Derleme betiği `training/compile_person_tidl.py`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** TIDL oturum açılışında 305/305 ONNX düğümü tek TIDL altgrafına aktarılmıştır. Kamera yakalama, renk dönüşümü, yeniden boyutlandırma, tensör hazırlama, kutu çizimi ve H.264 aktarımı kartın diğer birimlerinde/CPU tarafında yapılır. `CPUExecutionProvider` oturumda geri dönüş sağlayıcı olarak listelidir; bu, 305 düğümün CPU'da çalıştığı anlamına gelmez.
- **Hazır model kullanıldıysa:** TI `ONR-OD-8220` YOLOX-S-Lite başlangıç ağırlıkları. [TI Model Zoo](https://github.com/TexasInstruments/edgeai-modelzoo) açıklaması ve kaynak lisansları esas alınır; bu çalışma TI yazılımının lisansını değiştirmez.

## Sonuçlar

Yerel ayrılmış 129 görüntülük sette float ONNX AP@0.50 **0.957**, AP@0.50:0.95 **0.725**; PC üzerindeki 8 bit TIDL simülatöründe AP@0.50 **0.908**, AP@0.50:0.95 **0.477** ölçülmüştür. Bunlar yarışma `test-seti/` veya jüri kartı sonuçları değildir. Gemstone O1'de canlı TIDL çıkarımı ve görüntü aktarımı çalışmıştır. Yarışma ölçümünün AP/FPS/gecikmesi uygun test seti eklenip `olcum/calistir.py` çalıştırıldığında buraya yazılacaktır.

Önceki ölçümler (yarışma `test-seti/` sonuçları değildir):

| Ölçüm | Ortam | Değer |
| --- | --- | --- |
| AP@0.50 / AP@0.50:0.95 (float ONNX) | PC, 129 görüntü | 0.957 / 0.725 |
| AP@0.50 / AP@0.50:0.95 (8 bit TIDL) | PC simülatörü, 129 görüntü | 0.908 / 0.477 |
| TIDL altgrafı | PC derlemesi | 305/305 ONNX düğümü |
| TIDL çıkarım süresi | Gemstone O1, 720p Python köprüsü | yaklaşık 58–60 ms/kare |
| Kodlanıp gönderilen video | Gemstone O1, NV12 hat, CPU 0–1 | yaklaşık 30 FPS |
| Tespit hızı | Gemstone O1, NV12 hat, CPU 0–1 | yaklaşık 13 FPS |

Canlı kart ölçümleri BRIO kamerasıyla, `src/live_person_brio_nv12_gstinput.py`'ye öncül sürümlerle yapılmıştır; bu dosyanın kart FPS'i yarışma ölçümünde yeniden alınacaktır.

Yarışma ölçümü:

| Ölçüm | Değer |
| --- | --- |
| Yarışma AP@0.50 | Test seti bekleniyor |
| Yarışma FPS | Test seti bekleniyor |
| Yarışma gecikmesi | Test seti bekleniyor |

## Demo videosu

Henüz eklenmedi. Video 30–90 saniye, kesintisiz canlı çalışma çekimi olmalıdır. Görüntüdeki kişilerin rızası ve mahremiyeti doğrulanmalıdır.

## Bu yarışmadaki katkı

Proje bu yarışma için hazırlanmıştır. TI'nin hazır modeline alçak irtifa insan verisiyle ince ayar uygulanmış, AM67A TIDL için derlenmiş ve USB kamera ile canlı aktarım akışına bağlanmıştır.

## Kullanılan yapay zekâ araçları

Kod ve dokümantasyon hazırlığında yapay zekâ asistanından yararlanılmıştır; eğitim, derleme ve kart çıktıları ayrıca gerçek araçlarla ölçülmüştür.

## Takım ve lisans

- **Takım:** Gelidonya_gem_iha (`gelidonya-gem-iha` klasörü).
- **Takım kaptanı:** Yunus Emre Güler ([@yunusemre23023](https://github.com/yunusemre23023)).
- **Takım üyeleri:** Halil Hadra Uzun ([@haliluzun3579](https://github.com/haliluzun3579)); Mehmet Karataşçı ([@mehmetkaratasci](https://github.com/mehmetkaratasci)); Mehmet Deniz Kaya ([@M-Deniz-Kaya](https://github.com/M-Deniz-Kaya)).
- **Danışman:** Başvuru kaydına göre eklenecek.
- **Lisans:** [LICENSE](LICENSE), referans yarışma reposundaki MIT lisansı.
- **Üçüncü taraf model:** [TI EdgeAI Model Zoo](https://github.com/TexasInstruments/edgeai-modelzoo); modelin kendi kaynak lisansı ve kullanım sınırları geçerlidir.
- **Veri setleri:** [TU Graz Semantic Drone Dataset](https://ivc.tugraz.at/research-project/semantic-drone-dataset/); [DJI Mini person veri seti](https://huggingface.co/datasets/Mikiee/Person_Detection_and_Re-Identification_from_Low_Altitude_UAV-based_platform).
- **Kütüphaneler:** TI Edge AI/TIDL çalışma zamanı, ONNX Runtime, GStreamer, OpenCV ve NumPy; karttaki `t3-gem-o1-edgeai` paketinin bileşenleri kullanılır.
