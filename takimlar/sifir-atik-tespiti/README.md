# Sıfır Atık Tespiti: Robot Kol için Uçta Çöp Tespiti

T3 Gemstone O1 üzerinde IMX219 kamerayla beş çöp sınıfını (teneke, pet şişe, kağıt, karton kutu, ambalaj) bulan ve robot kola hedef konumu veren nesne tespit uygulaması.

## Problem ve kullanım senaryosu

Robot kolun çöpü alabilmesi için nesnenin türünü ve görüntüdeki yerini bilmesi gerekir. Uygulama her karede sınıf, güven skoru, kutu ve merkez noktasını JSON satırı olarak verir. Çıkarımın kartta yapılması, ağ gecikmesi olmadan kol hareketine yetişmeyi, internetsiz çalışmayı ve görüntünün karttan çıkmamasını sağlar.

## Donanım düzeneği

- T3 Gemstone O1 (TI AM67A)
- IMX219 kamera, MIPI CSI (CAM0), 1920×1080 ham görüntü; donanım ISP ile işlenip 1280×720'ye küçültülür. (Referans imajın çekirdeğinde `uvcvideo` modülü yoktur, USB webcam kullanılamaz.)

![Düzenek](docs/duzenek.jpg)

(Düzenek fotoğrafı eklenecek.)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Ek Python ya da sistem paketi gerekmez; derlenmiş model `model/` altındadır. Uygulama internet bağlantısı olmadan çalışır.

```bash
# Ortam (root gerekir; sudo tek başına ortam değişkenlerini taşımaz)
sudo su
source /opt/t3-edgeai-env
/usr/local/bin/gem-camera-setup

# Canlı kamera (takım klasöründe)
taskset -c 0,1 python3 src/kamera.py --model model --kaynak imx219 --kaydet cikti.mp4

# test-seti/ ile değerlendirme (repo kök dizininden)
sudo python3 olcum/calistir.py --takim sifir-atik-tespiti
```

## Model

- **Mimari:** YOLOX-nano-lite, giriş 416×416 (TI edgeai-mmdetection, ReLU ve donanıma uygun katmanlar)
- **Model biçimi:** ONNX (opset 11) ve TIDL derleme çıktıları
- **Model dosyaları:** `model/model.onnx`, `model/model.prototxt`, `model/artifacts/`
- **Görev türü:** Nesne tespiti, 5 sınıf
- **Başarım metriği ve gerekçesi:** mAP@0.5. Kolun nesneye yönelmesi için hem sınıf hem yaklaşık konum doğru olmalıdır; metrik ikisini sınıf dengesizliğinden etkilenmeden ölçer.
- **Eğitim verisi:** 5059 eğitim görseli (6355 etiket: TACO 1256, CLICK 923, GreenSnap 2880 görsel) ve 866 doğrulama görseli (1010 etiket). Kaynaklar TACO, CLICK ve GreenSnap'ten seçilen gerçek fotoğraflardır; sınıflar beş sınıfa eşlendi. Sentetik görseller kullanılmadı.
- **Test verisi:** `test-seti/` içinde 240 görsel ve 310 etiket. TACO ve CLICK görselleri, birbirini izleyen kareler aynı bölmede kalacak şekilde 10'luk bloklar halinde ayrıldı; algısal özetle (dhash) test görsellerine çok benzeyen eğitim görselleri çıkarıldı. Biçim: YOLO.
- **Eğitim süreci:** RTX 4050 Laptop (6 GB) üzerinde 150 epoch, yaklaşık 2 saat. Betikler `training/yolox_nano_lite/egitim/` altındadır (sırayla `00`–`09`); önceki başarısız YOLOv8n denemesi `training/arsiv_yolov8/` içindedir.
- **Hızlandırıcıya derleme:** edgeai-tidl-tools 11_00_06_00, `c7x_firmware_version=11_00_00_00`; 8 bit niceleme, ilk evrişim ile 9 tespit başı evrişiminin çıkışı 16 bit; kalibrasyon 12 görsel, 12 yineleme (`training/yolox_nano_lite/egitim/05_derle.py`).
- **Hızlandırıcıda / CPU'da çalışan kısım:** Derleme tek alt graf; 219 düğümün 219'u C7x'te (kutu çözme ve NMS dahil, TIDL tespit katmanı). CPU'da yalnızca görüntü okuma, boyutlandırma ve sonuçların yazılması kalır; bunlar 0. ve 1. çekirdeğe sabitlenir.
- **Not:** Önceki bir çalışma kesildiyse C7x kilitlenebilir (`Node kernel init failed`); kartı yeniden başlatmak çözer.
- **Yedek:** `degerlendir.sh` C7x ile çalışmazsa (ör. TIDL/artifact uyumsuzluğu) CPU'da ONNX Runtime ile yeniden dener ve günlüğe uyarı yazar; bu durumda ölçüm hızlandırıcısızdır.
- **CPU çekirdekleri:** Uygulama CPU işlerini 0. ve 1. çekirdeğe sabitler (`os.sched_setaffinity`, `taskset -c 0,1`); çıkarım C7x'tedir.
- **Hazır model kullanıldıysa:** Başlangıç ağırlıkları TI'ın COCO ile eğitilmiş `yolox_nano_lite_416x416_20220214` modelidir (edgeai-modelzoo, BSD-3-Clause); beş sınıf için ince ayar yapıldı.

## Sonuçlar

**Kartta ölçüldü (T3 Gemstone O1, referans ortam, `sudo python3 olcum/calistir.py --takim sifir-atik-tespiti`): `basarili`, mAP@0.5 = 0,384, çıkarım TIDLExecutionProvider ile C7x'te** (oturum sağlayıcısı günlükte doğrulandı). 

| Test | Çalışma biçimi | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| Doğrulama, epoch 150 | PyTorch | 0,704 | 0,546 |
| Test, 240 görsel | ONNX, kayan nokta (CPU) | 0,377 | 0,249 |
| Test, 240 görsel | derlenmiş model, C7x emülasyonu | 0,388 | 0,261 |
| Test, 240 görsel | derlenmiş model, **kartta C7x** | **0,384** | |

**Kartta hız (C7x, `src/kamera.py`, 240 görsel, kare başına ön işleme + çıkarım + çözme):** ortalama 22,9 ms/kare. Kutu çizme ve 1280×720 video yazma dahil uçtan uca hız 3,5 FPS'tir (kayıt yavaştır, çıkarım değil). `calistir.py` çıktısındaki gerçek FPS ve gecikme `sonuc.json` içindedir.

**Kamera notu:** Geliştirme kartındaki IMX219 sensörü açılışta tanınmadı (`imx219 5-0010: failed to read chip id`, I2C `-121`; reset pini polaritesi yamasına rağmen). USB kamera da kullanılamadı (referans imajda `uvcvideo` modülü yok). Bu nedenle canlı kamera yolu (`--kaynak imx219`) denenemedi; `kamera.py` yalnızca kayıtlı görüntüyle (test seti klasörü) doğrulandı. Demo videosu kayıtlı görüntülerle çekilmiştir ve bu şekilde belirtilmiştir.


Sınıf başına AP50 (emülasyon): teneke 0,47, pet şişe 0,58, kağıt 0,35, karton kutu 0,12, ambalaj 0,42. Test nesnelerinin %44'ü model girişinde 32 pikselden küçüktür ve çoğu kaçırılır; kamera nesneye yakın olmalıdır. Ayrıntı: `training/yolox_nano_lite/`.



## Demo videosu

Demo, kartta C7x üzerinde `src/kamera.py` ile test-seti görüntülerinden (kayıtlı görüntü, canlı kamera değil) çekilmiştir. Video: https://youtu.be/HUxRaWlkAH8

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude Code: model ve veri seti araştırması, veri hazırlama, eğitim, derleme ve kart üzerinde çalışan betiklerin yazılması.

## Takım ve lisans

- **Takım:** Sıfır Atık Tespiti ([takım tanıtımı](TAKIM.md))
- **Takım Kaptanı:** Mustafa İsa Oruçtutan
- **Üyeler:**
  - Mustafa İsa Oruçtutan: takım kaptanı
  - Umut Zaif: gömülü yazılım
  - Muhammed Soysal: görüntü işleme
  - Şeymus Elik: model eğitimi
  - Bedirhan Şakalar: donanım entegrasyonu
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - YOLOX-nano-lite ve edgeai-mmdetection, Texas Instruments: BSD-3-Clause (temeli MMDetection: Apache-2.0)
  - [TACO](http://tacodataset.org): CC BY 4.0
  - [CLICK](https://huggingface.co/datasets/manjt/click_trash_dataset): MIT
  - [GreenSnap](https://huggingface.co/datasets/AhmedKhaled391/GreenSnap-7class-waste): kaynağa göre karışık açık lisanslar (CC BY 4.0, CC0, MIT); ayrıntı veri setinin LICENSE.md dosyasında
