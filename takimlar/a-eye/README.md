# Wasteye: yemekhane tepsisinde göz göz artık ölçümü

[![Demo](https://img.shields.io/badge/Demo_Videosu-YouTube_(85_sn)-dc2626?style=flat)](https://youtu.be/R-3bVWCJnTg) [![Kart](https://img.shields.io/badge/Kart-T3_Gemstone_O1-0b7285?style=flat)](https://docs.t3gemstone.org/tr/boards/o1/introduction) [![Hızlandırıcı](https://img.shields.io/badge/C7x_TIDL_11.0-118%2F118_D%C3%BC%C4%9F%C3%BCm_(%25100)-0f766e?style=flat)](model/derleme.json) [![mIoU](https://img.shields.io/badge/Test_mIoU-0.799_(n%3D37)-2f9e44?style=flat)](docs/sonuc_kart_v3.json) [![Hız](https://img.shields.io/badge/Model_Gecikmesi-12.8_ms_%C2%B7_~30_FPS-d97706?style=flat)](docs/sonuc_kart_v3.json) [![Çalışma](https://img.shields.io/badge/%C3%87al%C4%B1%C5%9Fma-%C4%B0nternetsiz_%C2%B7_Kartta-374151?style=flat)](#kurulum-ve-%C3%A7al%C4%B1%C5%9Ft%C4%B1rma) [![3D CAD](https://img.shields.io/badge/3D_Bask%C4%B1-4%C3%97_STL_A%C3%A7%C4%B1k_Kaynak-1d4ed8?style=flat)](donanim/README.md) [![Lisans](https://img.shields.io/badge/Lisans-MIT-2563eb?style=flat)](LICENSE)

Tepsiye yukarıdan bakan kamera görüntüsünü **T3 Gemstone O1**'in **C7x/MMA hızlandırıcısında** çalışan bir anlamsal bölütleme modeliyle işler. Her yemek gözünde kalan yüzdeyi, tahmini artık gramını ve CO₂e karbon ayak izini **tamamen kart üzerinde, görüntü kaydetmeden ve internetsiz** hesaplar.

> ### Jüri Hızlı Vitrin · Video, 2D/3D Tasarımlar ve Kanıtlar
> - **Demo Videosu (85 sn · 1080p · Kesintisiz Canlı Çalışma):** https://youtu.be/R-3bVWCJnTg
> - **Jüri Vitrin Klasörü (Tek Sayfa Özet & Galeri):** [`00-juri-vitrin-ve-video/`](00-juri-vitrin-ve-video/README.md)
> - **2D Teknik Çizim & 5-Göz Şablonu:** [`2d_teknik_cizim.png`](00-juri-vitrin-ve-video/2d_teknik_cizim.png)
> - **Etkileşimli 360° 3D Kasa & Kamera Kolu (`.stl`):** [`Tam Düzenek`](donanim/Wasteye_tam_duzenek.stl) · [`Taban`](donanim/Wasteye_kutu_taban.stl) · [`Göz Izgaralı Kapak`](donanim/Wasteye_kutu_kapak.stl) · [`Kamera Kolu + Buzzer`](donanim/Wasteye_kamera_kolu_ve_buzzer.stl)
> - **Doğrulanmış C7x Sonuçları:** [`sonuc_kart_v3.json`](docs/sonuc_kart_v3.json) · [`derleme.json`](model/derleme.json) *(mIoU **0,7987**, MAE **%6,0**, **118/118** düğüm C7x, **12,75 ms**)*

| Gerçek Düzenek (`docs/duzenek.jpg`) | 3D CAD Montaj & Patlatılmış Görünüm (`docs/3d_montaj.png`) |
|---|---|
| ![Düzenek](docs/duzenek.jpg) | ![3D Montaj](docs/3d_montaj.png) |

| 2D Teknik Çizim & Sistem Mimarisi (`00-juri-vitrin-ve-video/`) | C7x TIDL INT8 Ölçüm Grafikleri (`docs/sonuc_grafikleri.png`) |
|---|---|
| ![2D Teknik Çizim](00-juri-vitrin-ve-video/2d_teknik_cizim.png) | ![Ölçüm Grafikleri](docs/sonuc_grafikleri.png) |

---

## Problem ve kullanım senaryosu

Yemekhanelerde gün sonunda tencere boş kalsa bile öğrenciler tepsilerindeki yemeğin önemli bir kısmını çöpe dökebilir; çöp kovasında ise tüm yemekler birbirine karıştığı için hangi yemekten ne kadar israf edildiği ölçülemez. Ölçülmeyen israf yönetilemediğinden menü ve porsiyon kararları tahmine dayanır.

Wasteye, tepsi iade noktasına yerleştirilen tek bir T3 Gemstone O1 ve kamerayla iade edilen her tepsiyi 1–2 saniye içinde göz göz ölçer: **kalan yüzde**, **tahmini artık gramı** ve **CO₂e karbon ayak izi** günlük CSV raporuna yazılır. Böylece yemekhane yönetimi hangi yemeğin porsiyonunu ya da tarifini değiştireceğini doğrudan veriye göre belirler.

Çıkarımın bulut ya da harici bilgisayar yerine doğrudan **T3-GEM-O1** üzerinde (uçta) yapılmasının gerekçeleri:
- **Gizlilik:** Kamera görüntüsü cihaz dışına çıkmaz, fotoğraf veya video saklanmaz; yalnızca sayısal ölçüm kaydedilir.
- **Altyapı ve maliyet bağımsızlığı:** Bulut sunucu, GPU kirası, internet aboneliği veya pahalı endüstriyel tartı gerekmez. Tek kart + tek kamera + 3B baskı kasa ile tamamen internetsiz çalışır.
- **Gerçek zamanlı hız:** İade edilen tepsi kameranın altında yalnızca 1–2 saniye durur. C7x hızlandırıcısında model çıkarımı **12,75 ms** sürer; canlı sistem kamera hızında (**~30 FPS**) çalışır.

```mermaid
flowchart LR
    CAM["MIPI CSI-2 · Pi Camera 3 (IMX708)"] --> ISP["TI Donanım ISP + Ölçekleyici (512×288)"]
    ISP --> C7X["T3-GEM-O1 · C7x/MMA TIDL INT8 (118/118 Düğüm · 12,8 ms)"]
    C7X --> GOZ["5-Göz Şablon & Boş Zemin/Tepsi Kalibrasyonu"]
    GOZ --> CO2["Artık Gramı & CO₂e Hesabı (Poore & Nemecek 2018)"]
    CO2 --> UI["Yerel Web Arayüzü (:8081) + Günlük CSV (Fotoğraf Saklanmaz)"]
```

---

## Donanım düzeneği

- **Kart:** **T3 Gemstone O1** (TI AM67A / J722S): 4× Cortex-A53, C7x DSP + MMA yapay zekâ hızlandırıcısı.
- **Soğutma:** **T3 Gemstone O1 Aktif Soğutucu** (alüminyum kanatlı heatsink + 35 mm PWM fan), kasa kapağındaki petek göz ızgarasının tam altına hizalanır.
- **Kamera (çevre birimi):** **Raspberry Pi Camera Module 3 (Sony IMX708)**, MIPI CSI-2 şerit kabloyla karta bağlıdır. Görüntü donanım ISP'si (`tiovxisp`) ve donanım ölçekleyicisinden (`tiovxmultiscaler`) geçerek `512×288` boyutunda gelir (`videoconvert` BGR → OpenCV RGB). İstenirse standart USB kamera (`--kaynak 0`) ya da video dosyası da kaynak olarak verilebilir.
- **Sesli geri bildirim yuvası (buzzer):** 3B baskı düzenekte tepsi algılama/kayıt bildirimi için **12 mm piezo buzzer** akustik yuvası ve 40-pin GPIO kablo kanalı bulunur (canlı çıkarım yazılımı buzzer bağlı olmadan da çalışır).
- **Kasa ve 3D tasarım (`donanim/`):** T3 Gemstone O1 taban kasası, göz ızgaralı kapak ve aşağıya bakan ayarlanabilir Pi Camera 3 + 12 mm buzzer kolu açık kaynaklı **4× STL** dosyasıyla paylaşılır ([`donanim/README.md`](donanim/README.md)).
- **Bağlantı ve arayüz:** Laptopa USB Type-C ile bağlandığında yerel tarayıcı arayüzü `http://192.168.7.2:8081` adresinden açılır.

Canlı uygulama için IMX708 ISP kurulum adımları ve TIDL 11.0 teknik notları [`docs/kamera_kurulumu.md`](docs/kamera_kurulumu.md) dosyasındadır (`test-seti/` değerlendirmesi için kamera gerekmez).

![Düzenek](docs/duzenek.jpg)

*Gerçek fiziksel düzenek: 3B baskı Wasteye kasasındaki T3 Gemstone O1, aktif soğutucu ızgarası, MIPI CSI-2 şerit kablo ve aşağıya bakan Raspberry Pi Camera Module 3.*

![3D Montaj ve Patlatılmış Görünüm](docs/3d_montaj.png)

*3B baskıya hazır tam montaj ve patlatılmış iç bileşen görünümü. Etkileşimli 3D STL dosyaları: [`Wasteye_kutu_taban.stl`](donanim/Wasteye_kutu_taban.stl) · [`Wasteye_kutu_kapak.stl`](donanim/Wasteye_kutu_kapak.stl) · [`Wasteye_kamera_kolu_ve_buzzer.stl`](donanim/Wasteye_kamera_kolu_ve_buzzer.stl) · [`Wasteye_tam_duzenek.stl`](donanim/Wasteye_tam_duzenek.stl) · üreteç: [`donanim/model_uret.py`](donanim/model_uret.py).*

---

## Kurulum ve çalıştırma

Referans ortam: **T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04)** + **`t3-gem-o1-edgeai` 11.0** (`/boot/uEnv.txt` içinde `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` etkin). Geliştirme ve kart ölçümü `v2026.3` imajı ve aynı `t3-gem-o1-edgeai 11.0` paketi üzerinde yapıldı.

Kurulum tamamlandıktan sonra hem değerlendirme betiği hem canlı uygulama **internet bağlantısı olmadan** ve yalnızca T3-GEM-O1 üzerinde çalışır.

```bash
# 1. Referans ortam doğrulaması (root + Edge AI ortam değişkenleri)
sudo su
source /opt/t3-edgeai-env
python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"
# Çıktıda TIDLExecutionProvider görünmelidir; doğrulamadan sonra exit ile çıkılabilir.

# 2. Repoyu karta alın (ek pip/apt paketi ve harici model indirmesi gerekmez;
#    numpy, opencv ve onnxruntime-tidl referans ortamda hazırdır, model dosyaları repodadır)
git clone https://github.com/mhdkr2012-ai/challenge-01.git
cd challenge-01

# 3. test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı internetsiz çalıştırır)
sudo python3 olcum/calistir.py --takim a-eye

# 4. Birim ve bütünlük testleri (isteğe bağlı doğrulama: TIDL başlığı, test seti, CO2e, STL)
cd takimlar/a-eye
python3 -m unittest discover -s tests -v

# 5. Canlı uygulama: Pi Camera 3 (arayüz: http://<kart-ip>:8081)
#    Not: sudo python3 ortam değişkenlerini temizlediği için root kabuğunda source edilmelidir.
sudo su -c 'source /opt/t3-edgeai-env && python3 src/canli.py --model-dizini model'

# 6. Canlı uygulama: USB kamera (0 = /dev/video0) ya da video dosyası
sudo su -c 'source /opt/t3-edgeai-env && python3 src/canli.py --model-dizini model --kaynak 0'
```

Açılışta otomatik başlatmak isteğe bağlıdır: [`sistem/wasteye.service`](sistem/wasteye.service) içindeki `WorkingDirectory` satırı klasörün konumuna göre düzenlenip `/etc/systemd/system/` altına kopyalanır ve `sudo systemctl enable --now wasteye` çalıştırılır.

### Proje klasör yapısı

| Yol | İçerik |
|---|---|
| [`00-juri-vitrin-ve-video/`](00-juri-vitrin-ve-video/README.md) | **Jüri vitrin klasörü:** demo videosu bağlantısı, 2D teknik çizim (`2d_teknik_cizim.png`), 3D tasarım galerisi ve hızlı kanıt haritası |
| `degerlendir.sh` | Jüri betiğinin (`olcum/calistir.py`) internetsiz çağırdığı değerlendirme giriş noktası |
| `src/` | Kart üzerinde çalışan çıkarım çekirdeği (`cikarim.py`), değerlendirme (`degerlendir.py`), 5-göz analizi (`bolmeler.py`), CO₂e hesabı (`emisyon.py`), 30 FPS canlı sistem (`canli.py`) ve internetsiz yerel arayüz (`arayuz.html`) |
| `model/` | ONNX modeli (`wasteye_seg.onnx`, 7,6 MB) ve C7x TIDL 11.0 derleme çıktıları (`artifacts/`, `derleme.json`, `model_bilgisi.json`) |
| `test-seti/` | 37 gerçek tepsi fotoğrafı, 37 tek kanallı 8-bit PNG maske, `siniflar.txt` ve MIT lisans notu |
| `training/` | Sıfırdan eğitim, sentetik tabldot üreteci (`sentetik_tepsi.py`), FoodSeg103 hazırlama, ONNX aktarım ve TIDL derleme betikleri |
| `etiketleme/` | Test seti ön-bölütleme ve elle düzeltme betikleri (`duzeltme.json`) |
| `donanim/` | 3B baskıya hazır 4× `.stl` kasa/kol/buzzer modeli, malzeme listesi ve Blender üreteç betiği |
| `tests/` | Emisyon, TIDL `0x20250429` başlığı, 37 test görüntüsü/EXIF temizliği, STL ve arayüz doğrulama testleri |
| `docs/` | Düzenek fotoğrafı, 3D montaj şeması, örnek segmentasyon çıktıları, ölçüm grafikleri, JSON çıktıları ve kamera kurulum notları |
| `sistem/` | Açılışta otomatik başlatma ve `kamera-sunucu` çakışma korumalı `systemd` servis dosyası |

---

## Model

- **Mimari:** MobileNetV2 omurga + hafif FPN kod çözücü ([`training/model_tanimi.py`](training/model_tanimi.py)). Giriş: `1×3×288×512` RGB (`0–255`, `float32`; görüntü normalizasyonu ilk evrişim katmanına katlanmıştır). Çıkış: `1×3×72×128` logit (1/4 çözünürlük). Yalnızca TIDL'in C7x'te çalıştırdığı katmanlar kullanıldı (`Conv`, katlanmış `BatchNorm`, `ReLU/ReLU6`, `Add`, `Resize nearest`).
- **Model biçimi:** ONNX (opset 11) + TIDL 11.0 derleme çıktıları (`model/artifacts/`).
- **Model dosyaları:** Repoda doğrudan yer alır (harici indirme gerekmez): `model/wasteye_seg.onnx` (7,6 MB), `model/artifacts/subgraph_0_tidl_net.bin` (3,7 MB, başlık `0x20250429`), `model/artifacts/subgraph_0_tidl_io_1.bin` (185 KB) ve meta dosyaları.
- **Görev türü:** Anlamsal bölütleme (*semantic segmentation*). Sınıflar (`test-seti/siniflar.txt`): `0 arka_plan`, `1 tepsi`, `2 yemek`; `255` yok sayılan piksel.
- **Başarım metriği ve gerekçesi:** **mIoU** (3 sınıfın ortalama Kesişim/Birleşim oranı). Kalan yemek yüzdesi, yemek ve tepsi maskelerinin alan oranından hesaplanır; bu nedenle üç sınıfın da piksel düzeyinde doğru ayrılması gerekir. Ana metriğe ek olarak `kalan_oran_mae` (gerçek ve tahmin edilen kalan yemek oranı arasındaki ortalama mutlak fark) ve `piksel_dogrulugu` da `sonuc.json` içinde raporlanır.
- **Eğitim verisi:**
  - **FoodSeg103** ([HuggingFace](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103), Apache-2.0): gerçek yemek dokuları ve maskeleri için kullanıldı; 103 yemek sınıfı tek `yemek` sınıfına indirgendi.
  - **6.000 sentetik tepsi görüntüsü:** [`training/sentetik_tepsi.py`](training/sentetik_tepsi.py) ile üretildi. 5 gözlü tabldot tepsi geometrisi çizilip gözlere FoodSeg103'ten kesilen yemek parçaları (dolu, yarım, kırıntı, boş) yerleştirildi; boş gözlere silik sos izi ve kaşık parlaması eklenip `tepsi` sınıfına atandı. Arka plan, ışık, gölge, perspektif ve kamera bulanıklığı rastgele üretildi.
  - Gerçek yemekhane fotoğrafları eğitimde **hiç kullanılmadı**.
- **Test verisi:** `test-seti/` klasöründe yemekhanede çekilmiş **37 gerçek tepsi fotoğrafı** bulunur (bazı kareler aynı tepsinin farklı açılardan çekimidir).
  - Biçim: T3 Gemstone [Segmentasyon](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) biçimi (`siniflar.txt`, `goruntuler/*.jpg`, tek kanallı 8-bit `maskeler/*.png`).
  - Etiketleme: SAM ön-bölütlemesi + renk kuralları + elle düzeltme (`etiketleme/`).
  - Eğitimden ayrım: Bu 37 fotoğrafın hiçbiri model eğitiminde veya TIDL kalibrasyonunda kullanılmadı.
  - Kişisel veri temizliği (şartname md. 8): Kişi/el görünen bölgeler kırpıldı, uygun olmayan kareler çıkarıldı; fotoğraflarda yüz, kimlik ya da EXIF/konum verisi bulunmaz ([`test-seti/README.md`](test-seti/README.md)).
- **Eğitim süreci:**
  - Ortam: Windows PC, Intel Arc GPU (PyTorch XPU).
  - v1: 6.000 adım, yığın 16, AdamW, OneCycleLR (`lr=1e-3`).
  - v3: v2'nin 1.000. adımından, silik izli yeni sentetik veriyle 2.500 adım ince ayar (`lr=2e-4`).
  - Kayıp: Çapraz entropi; FoodSeg103'teki "yemek değil" pikselleri için kısmi etiket kaybı (`-log(p_arka_plan + p_tepsi)`).
  - Tüm betikler ve yeniden üretim adımları [`training/README.md`](training/README.md) içindedir.
- **Hızlandırıcıya derleme:**
  - TI [`edgeai-tidl-tools`](https://github.com/TexasInstruments/edgeai-tidl-tools) 11.0 (`SOC=am67a`, araç sürümü `11_00_06_00`, `c7x_firmware_version=11_00_00_00`, x86-64 Ubuntu 22.04): [`training/tidl_derle.py`](training/tidl_derle.py).
  - 8-bit nicemleme, 24 görüntüyle kalibrasyon (16 sentetik tepsi + 8 FoodSeg103; `test-seti/` kullanılmadı). Derleme ~9 dakika sürer (`model/derleme.json`).
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x/MMA hızlandırıcısı:** Modelin 118 düğümünün **118'i (tamamı, 1 alt grafik)** C7x/MMA hızlandırıcısında çalışır ([`model/derleme.json`](model/derleme.json)).
  - **ARM CPU:** Model katmanı **0** düğüm. CPU'da yalnızca ön işleme (letterbox veya tensör kopyalama), argmax, OpenCV göz analizi (`src/bolmeler.py`) ve CO₂e hesabı (`src/emisyon.py`) çalışır.
- **Hazır model kullanıldıysa:** Omurga olarak `torchvision` ImageNet ön-eğitimli MobileNetV2 (`IMAGENET1K_V1`, BSD-3-Clause) kullanıldı; bölütleme başlığı ve tüm ağırlıklar bu yarışma için eğitildi.

![Test setinden örnekler](docs/ornek_ciktilar.jpg)

*Üstte gerçek tepsi fotoğrafı, ortada elle düzeltilmiş yer gerçeği maskesi, altta modelin tahmini (mavi: tepsi, sarı: yemek).*

### Göz analizi ve CO₂e hesabı (model dışı: `src/bolmeler.py`, `src/emisyon.py`)

1. **Tepsi dikdörtgeni:** Tepsi+yemek maskesinin en büyük bağlı bileşenine döndürülmüş dikdörtgen (`minAreaRect`) oturtulur.
2. **Göz şablonu ve yön seçimi:** 5 gözlü okul tepsisi şablonu (4 yemek gözü + çatal-kaşık gözü) dört yönde denenir. Çatal gözünde ve göz duvarlarında en az yemek bırakan, en-boy oranı şablona uyan yön seçilir; canlı akışta titremeyi önlemek için histerezis uygulanır.
3. **Kalan yüzde, gram ve CO₂e:** Her gözde `kalan oran = yemek alanı / (göz alanı × 0,85)` bulunur; günlük menüdeki porsiyon gramıyla çarpılarak artık gramı, Poore & Nemecek (2018) / Our World in Data ham ürün katsayılarından tarif oranlarıyla hesaplanan faktörle çarpılarak CO₂e bulunur.
4. **Boş zemin ve boş tepsi taraması:** Arayüzdeki tek tuşlu taramalarla boş masa (`kayit/bos_zemin.npy`, LAB uzayı + parlaklık kayması düzeltmesi) ve boş tepsideki yalancı yemek tabanı (`kayit/bos_tepsi.json`) ölçülerek gerçek ölçümlerden düşülür.

---

## Sonuçlar

T3 Gemstone O1 kartında TIDL (C7x/MMA, 8-bit) ile `test-seti/` (37 gerçek tepsi fotoğrafı) üzerinde ölçülen v3 sonuçları ([`docs/sonuc_kart_v3.json`](docs/sonuc_kart_v3.json)):

| | Değer |
|---|---|
| mIoU | **0,7987** (arka plan 0,8231 · tepsi 0,7831 · yemek 0,7897) |
| Kalan oran hatası (`kalan_oran_mae`) | **0,0600** (%6,0) |
| Piksel doğruluğu | 0,8851 |
| Model gecikmesi (yalnız C7x çıkarımı) | **12,75 ms** |
| FPS (test seti, uçtan uca) | 11,21* |
| Gecikme ortalama / p95 (ms, test seti uçtan uca) | 89,18 / 110,50* |
| Canlı sistem (kamera + C7x model + göz analizi + arayüz) | **~30 FPS** (kamera sınırı) |

\* Test setindeki fotoğraflar yüksek çözünürlüklü telefon çekimleridir (en çok 1300 px); bu nedenle uçtan uca sürede ağırlıklı pay JPEG çözme ve CPU yeniden boyutlandırmaya gider. Canlı sistemde donanım ölçekleyici `512×288` kareyi doğrudan verir.

![Gerçek Test Seti Ölçüm Grafikleri](docs/sonuc_grafikleri.png)

**Hızlandırıcı (TIDL INT8) ve CPU (FP32) karşılaştırması:**
- Aynı ONNX modeli PC CPU'sunda (`float32`, [`docs/sonuc_cpu_v3.json`](docs/sonuc_cpu_v3.json)) **mIoU 0,7958** ve **MAE 0,0592** verdi. C7x üzerinde 8-bit nicemleme doğruluğu düşürmedi (mIoU 0,7987).
- Kartın ARM CPU'sunda karşılaştırmalı ölçüm için `python3 src/degerlendir.py --test-seti test-seti --model-dizini model --sonuc /tmp/cpu.json --saglayici cpu` komutu kullanılabilir.

**Model gelişimi:**
- İlk deneme: ~4,5 FPS, mIoU 0,740.
- v1 (sentetik + FoodSeg103): mIoU 0,779, MAE 0,073.
- v3 (silik izli sentetik veri ile ince ayar): **mIoU 0,799**, **MAE 0,060**, yalnız C7x çıkarımı **12,75 ms**.

**Bilinen zayıflıklar:**
- Boş gözdeki koyu sos izleri ve tepside bırakılan beyaz peçete/kaşık parlamaları bazen yemek olarak işaretlenebiliyor.
- Bej masa yüzeyleri boş zemin taraması yapılmazsa tepsiyle karışabiliyor.
- 37 fotoğraf ve 180° döndürülmüş halleriyle yapılan 74 yön testinin 69'unda tepsi yönü doğru bulundu (5 karede ters yön); kadrajda kesilmiş tepsilerde göz yerleşimi kayabiliyor.
- Sistem 2B alan ölçer; gram ve CO₂e değerleri porsiyon katsayılarına dayanan tahminlerdir, tartıyla doğrulanmamıştır.

---

## Demo videosu

- **YouTube bağlantısı:** https://youtu.be/R-3bVWCJnTg

Videoda T3 Gemstone O1 kartı, kamera düzeneği, modelin `TIDLExecutionProvider` ile internetsiz olarak kart üzerinde çalıştığı (`192.168.7.2:8090` yerel arayüzü) ve eğitim/test setinde yer almayan gerçek bir tepsi üzerinde kesintisiz canlı göz bazlı artık ölçümü gösterilir.

---

## Bu yarışmadaki katkı

Proje, takımın önceki OpenCV tabanlı Wasteye yemekhane pilotundan türetilmiştir. Önceki sürüm yalnızca renk ve doku eşiklemesiyle çalışıyor, her yeni yemek menüsü için elle renk kalibrasyonu gerektiriyordu.

Bu yarışma kapsamında yapılanlar:
- Sıfırdan bir derin öğrenme anlamsal bölütleme modeli tasarlandı ve eğitildi (sentetik tabldot üreteci + FoodSeg103 kısmi etiket kaybı).
- Gerçek yemekhane fotoğraflarından etiketli ve kişisel veriden arındırılmış 37 karelik test seti oluşturuldu.
- Model `edgeai-tidl-tools 11.0` ile 8-bit olarak T3 Gemstone O1'in C7x/MMA hızlandırıcısına derlendi (**118/118 düğüm**).
- Göz bazlı şablon oturtma, yön seçimi, boş tepsi/zemin kalibrasyonu ve CO₂e hesabı eklendi.
- Donanım ISP'si (`tiovxisp`) ve ölçekleyicisi (`tiovxmultiscaler`) ile **~30 FPS** çalışan, internetsiz canlı sistem ve tarayıcı arayüzü geliştirildi.
- T3 Gemstone O1, aktif soğutucu, Pi Camera Module 3 ve 12 mm buzzer için açık kaynak 3B baskı kasa + ayarlanabilir kamera kolu (`donanim/`) ve doğrulama test paketi (`tests/`) eklendi.

---

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic) / Claude Code & Gemini:** Eğitim, sentetik veri üretimi, TIDL derleme, canlı çıkarım, arayüz, parametrik 3D CAD betiği ve dokümantasyon geliştirme ile hata ayıklama süreçlerinde kullanıldı.
- **Segment Anything (Meta, `facebook/sam-vit-base`, Apache-2.0):** Yalnızca test seti maskelerinin ön-bölütlemesinde yardımcı araç olarak kullanıldı; tüm maskeler elle denetlenip düzeltildi.

---

## Takım ve lisans

- **Takım:** A-Eye
- **Takım Kaptanı:** mhdkr2012-ai
- **Üyeler:** MrUnknown77777, Mensar10, PlanckOasis
- **Danışman:** var (lise takımı)
- **Etik ve kişisel veriler:** Bu repodaki kod, model, 3D tasarım, belge ve test görüntülerinde kişisel veri, yüz görüntüsü, 18 yaş altı bireylere ait görüntü, konum (EXIF) ya da gizli anahtar bulunmamaktadır.
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın (MIT).
- **Üçüncü taraf model, veri seti ve kütüphaneler:**

| Bileşen | Kaynak | Lisans | Kullanım |
|---|---|---|---|
| FoodSeg103 | [HuggingFace / EduardoPacheco/FoodSeg103](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103) | Apache-2.0 | Eğitim verisi ve sentetik yemek parçaları |
| MobileNetV2 (`IMAGENET1K_V1`) | [PyTorch / torchvision](https://pytorch.org/vision/) | BSD-3-Clause | Ön-eğitimli omurga ağırlıkları |
| Poore & Nemecek (2018) / OWID | [Our World in Data](https://ourworldindata.org/grapher/ghg-per-kg-poore) | CC BY 4.0 | Yemek CO₂e emisyon katsayıları |
| TI `edgeai-tidl-tools` & `onnxruntime-tidl` | [TexasInstruments/edgeai-tidl-tools](https://github.com/TexasInstruments/edgeai-tidl-tools) | BSD-3-Clause / MIT | Model derleme ve kart üzerinde çıkarım |
| OpenCV | [opencv.org](https://opencv.org/) | Apache-2.0 | Görüntü işleme ve kamera akışı |
| NumPy | [numpy.org](https://numpy.org/) | BSD-3-Clause | Sayısal tensör ve metrik hesapları |
| PyTorch & ONNX | [pytorch.org](https://pytorch.org/) · [onnx.ai](https://onnx.ai/) | BSD-3-Clause / Apache-2.0 | Yalnız PC'de eğitim ve ONNX dışa aktarımı |
| Pillow & PyArrow | [python-pillow.org](https://python-pillow.org/) · [arrow.apache.org](https://arrow.apache.org/) | MIT-CMU / Apache-2.0 | Yalnız PC'de veri hazırlama (`training/`) ve testler |
| Segment Anything & Transformers | [Meta SAM](https://github.com/facebookresearch/segment-anything) · [HuggingFace Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | Yalnız test seti ön-etiketleme (`etiketleme/`) |
| `camera-isp-sdk` / `gemstone-o1-imx708` | [t3gemstone/camera-isp-sdk](https://github.com/t3gemstone/camera-isp-sdk) · [muozka/gemstone-o1-imx708](https://github.com/muozka/gemstone-o1-imx708) | MIT / Apache-2.0 | IMX708 kamera ISP kurulumu |
| Blender | [blender.org](https://www.blender.org/) | GPL-3.0 | Yalnız PC'de 3D donanım STL ve montaj görseli üretimi (`donanim/model_uret.py`) |
