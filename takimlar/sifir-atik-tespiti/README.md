# Sıfır Atık Tespiti

IMX219 kamera görüntüsünde çöpleri tespit edip beş sınıfa ayıran, T3 Gemstone O1 (TI AM67A) üzerinde çalışan uç yapay zekâ uygulaması.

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

- **Mimari:** Ultralytics YOLOv8n, giriş boyutu 320×320, 5 sınıf (plastik, kağıt, cam, metal, organik)
- **Model biçimi:** ONNX (`model/sifir_atik_320.onnx`, repoda; ham baş çıktıları, kutu çözümü `src/cikarim.py` içinde)
- **Görev türü:** nesne tespiti
- **Başarım metriği ve gerekçesi:** mAP@0.5; tespit ve sınıflandırmayı birlikte ölçer. FPS ve gecikme ikincil metriklerdir.
- **Eğitim verisi:** TACO (Trash Annotations in Context) veri seti; 60 alt kategori 5 sınıfa eşlendi. 1455 etiketli görüntü, kutu sayıları: plastik 2252, kağıt 497, cam 254, metal 553, **organik yalnızca 8**. Etiketleme biçimi: kutu (COCO'dan YOLO'ya çevrildi). Organik sınıfı bu yüzden güvenilir öğrenilmedi.
- **Test verisi:** `test-seti/` içinde 45 görüntü ve YOLO etiketi (TACO'dan ayrılmış, eğitime ve doğrulamaya girmedi).
- **Eğitim süreci:** Google Colab (T4); `training/veri_hazirla.py` (veri), `training/egit_colab.py` (eğitim, ONNX dışa aktarım).
- **Hızlandırıcı durumu (dürüst özet):** TIDL ile derleme **YOLOv8n için başarılı olmadı** (`TIDL Compute Import Failed`; SiLU→ReLU, MaxPool bölme, baş kesme, 16 bit denenmesine rağmen). Bu nedenle bu teslimde model **CPU'da (ONNX Runtime CPUExecutionProvider)** çalışır; `src/cikarim.py`, `model/` içinde derlenmiş TIDL artifact'ı yoksa doğrudan CPU'ya düşer. Hızlandırıcıda çalışan kısım: **yok**. CPU'da çalışan kısım: ön işleme, ağın tamamı, kutu çözümü ve NMS, ArUco.
- **Hızlandırıcı çalışması (devam eden):** TI'nin doğrulanmış YOLOX-lite ailesiyle TIDL derleme hattı (`training/tidl_derle.py --meta-prototxt ... --onisleme yolox`, çok çekirdek için `--cekirdek-sayisi`, `--cikarim-modu`) hazırlandı. Derleme ortamı TI'nin ResNet18 örneğiyle doğrulandı. Teslime YOLOX modeli girmediyse yukarıdaki CPU sürümü geçerlidir.
- **Hazır model:** Ultralytics YOLOv8n COCO ön eğitimli ağırlıklar (AGPL-3.0), TACO üzerinde ince ayar yapıldı.

## Sonuçlar

Aşağıdaki değerler geliştirme bilgisayarında CPU ile ölçüldü, **kartta ölçülmedi**; kartta `sudo python3 olcum/calistir.py --takim sifir-atik-tespiti` ile yeniden üretilebilir.

| | Değer |
|---|---|
| mAP@0.5 (45 görüntülük test seti) | 0.12 |
| FPS (geliştirme bilgisayarı, CPU) | 78.8 |
| Gecikme ortalama / p95 (ms) | 12.7 / 15.6 |

Düşük mAP; küçük ve dengesiz veri (organik 8 kutu), kısa eğitim ve 45 görüntülük küçük test setinden kaynaklanır.

## Demo videosu

Henüz çekilmedi.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

## Kullanılan yapay zekâ araçları

Claude (Anthropic), kod, eğitim/derleme betikleri ve belgelerin hazırlanmasında kullanıldı.

## Takım ve lisans

- **Takım:** Sıfır Atık Tespiti
- **Takım Kaptanı:** Mustafaisa027
- **Üyeler:** Mustafaisa027
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:** Ultralytics YOLOv8 (AGPL-3.0), ONNX Runtime (MIT), OpenCV (Apache-2.0), TI TIDL (TI lisansı). TACO veri seti (Pedro Proença, Pedro Simões; açıklamalar CC BY 4.0, görüntüler Flickr kaynaklıdır ve çeşitli Creative Commons lisansları altındadır, bkz. tacodataset.org), TI edgeai-tidl-tools / edgeai-yolox (BSD-3-Clause / Apache-2.0).
