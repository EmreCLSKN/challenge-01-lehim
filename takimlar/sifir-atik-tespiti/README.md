# Sıfır Atık Tespiti

IMX219 kamera görüntüsünde çöpleri tespit edip beş sınıfa ayıran, T3 Gemstone O1 (TI AM67A) üzerinde TIDL ile çalışan uç yapay zekâ uygulaması.

## Problem ve kullanım senaryosu

Atıkların kaynağında doğru ayrıştırılması geri dönüşümün verimini belirler. Uygulama kamera görüntüsündeki çöpü plastik, kağıt, cam, metal ve organik sınıflarında tespit eder. Görüntü buluta gönderilmeden kartta işlendiği için gecikme düşüktür, internet gerekmez ve görüntüler cihazdan çıkmaz.

## Donanım düzeneği

- T3 Gemstone O1 kartı (TI AM67A)
- IMX219 kamera, MIPI CSI ile bağlı

![Düzenek](docs/duzenek.jpg)

(Düzenek fotoğrafı eklenecek.)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum
pip install -r takimlar/sifir-atik-tespiti/requirements.txt
# model/indir.txt içindeki dosyalar olcum/calistir.py tarafından indirilir

# Canlı uygulama (kamera)
python3 takimlar/sifir-atik-tespiti/src/canli.py --model takimlar/sifir-atik-tespiti/model --gst-varsayilan --aruco

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim sifir-atik-tespiti
```

## Model

- **Mimari:** YOLOv8n, giriş boyutu 320×320, 5 sınıf
- **Model biçimi:** ONNX; TIDL ile int8 derlenir
- **Model dosyaları:** Henüz yüklenmedi; yüklenince `model/indir.txt` içinde HuggingFace bağlantısı olacak
- **Görev türü:** nesne tespiti
- **Başarım metriği ve gerekçesi:** mAP@0.5; tespit ve sınıflandırmayı birlikte ölçer. FPS ve gecikme ikincil metriklerdir.
- **Eğitim verisi:** Doldurulacak (kaynak, boyut, etiketleme biçimi, lisans; kendi IMX219 kareleri).
- **Test verisi:** `test-seti/` içinde YOLO biçiminde görüntü ve etiketler olacak; eğitim verisinden ayrı tutulur. Henüz eklenmedi.
- **Eğitim süreci:** Google Colab (T4 GPU); betikler `training/` altında.
- **Hızlandırıcıya derleme:** TIDL (SDK 11.0), `training/tidl_derle.py`.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Ağ grafiği C7x/MMA üzerinde TIDL ile çalışır; ön işleme, NMS ve ArUco çözümü CPU'dadır. Alt graf ayrıntısı derleme raporundan yazılacak.
- **Hazır model kullanıldıysa:** Ultralytics YOLOv8n ön eğitimli ağırlıklar (AGPL-3.0).

## Sonuçlar

Henüz ölçüm yapılmadı.

| | Değer |
|---|---|
| mAP@0.5 | |
| FPS | |
| Gecikme ortalama / p95 (ms) | |

## Demo videosu

Henüz çekilmedi.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude, kod iskeleti ve belgelerin hazırlanmasında kullanıldı.

## Takım ve lisans

- **Takım:** Sıfır Atık Tespiti
- **Takım Kaptanı:** Mustafaisa027
- **Üyeler:** Mustafaisa027
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** Ultralytics YOLOv8 (AGPL-3.0), ONNX Runtime (MIT), OpenCV (Apache-2.0), TI TIDL (TI lisansı). Veri seti lisansı eklenecek.
