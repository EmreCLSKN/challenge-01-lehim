# Wasteye: yemekhane tepsisinde göz göz artık ölçümü

Tepsiye yukarıdan bakan kamera görüntüsünü T3 Gemstone O1'in C7x/MMA hızlandırıcısında çalışan bir anlamsal bölütleme modeliyle işler. Her yemek gözünde kalan yüzdeyi, tahmini artık gramını ve CO₂e değerini tamamen kart üzerinde ve internetsiz hesaplar.

## Problem ve kullanım senaryosu

Okul yemekhanelerinde günde yüzlerce tepsi iade ediliyor; ancak hangi yemekten ne kadarının çöpe gittiği ölçülmüyor. Ölçüm olmadığı için menü planlaması ve porsiyon kararları tahmine dayanıyor.

Wasteye, tepsi iade noktasına yerleştirilen kamerayla iade edilen her tepsiyi gerçek zamanlı ölçer. Her göz için ayrı ayrı kalan yemek yüzdesini, artık gramını ve artığın karbon ayak izini (CO₂e) hesaplayıp yalnızca sayısal sonuçları günlük CSV raporuna yazar.

Çıkarımın bulut ya da harici bilgisayar yerine doğrudan **T3-GEM-O1** üzerinde (uçta) yapılmasının gerekçeleri:
- **Gizlilik:** Kamera görüntüsünde kullanıcıların elleri ve tepsileri bulunabilir. Görüntü cihaz dışına çıkmaz, fotoğraf veya video saklanmaz; yalnızca sayısal ölçüm kaydedilir.
- **Altyapı bağımsızlığı:** Yemekhane ortamında kesintisiz ağ bağlantısı garanti değildir. Kurulumdan sonra sistem tamamen internetsiz ve tek başına çalışır.
- **Gerçek zamanlı hız:** İade edilen tepsi kameranın altında yalnızca 1–2 saniye durur. C7x hızlandırıcısında model çıkarımı 12,8 ms sürer; canlı sistem kamera hızında (~30 FPS) çalışır.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A / J722S): 4× Cortex-A53, C7x DSP + MMA yapay zekâ hızlandırıcısı.
- **Kamera (çevre birimi):** Raspberry Pi Camera Module 3 (Sony IMX708), MIPI CSI-2 bağlantısıyla kartın kamera arayüzüne bağlıdır. Görüntü kartın donanım ISP'si (`tiovxisp`) ve donanım ölçekleyicisinden (`tiovxmultiscaler`) geçerek 512×288 boyutunda gelir (`videoconvert` BGR → OpenCV RGB). İstenirse USB kamera (`--kaynak 0`) ya da video dosyası da kaynak olarak verilebilir.
- **Kasa ve montaj:** T3 Gemstone O1 ve aşağıya bakan kamera kolu 3B baskı kasa ile tepsi iade noktasına sabitlenir.
- **Bağlantı ve arayüz:** Laptopa USB Type-C ile bağlandığında yerel tarayıcı arayüzü `http://192.168.7.2:8081` adresinden açılır (çıkarım tamamen kartta yapılır, internet gerekmez).

Canlı uygulama için IMX708 kameranın ISP kurulumu bir kez yapılır: T3'ün [`camera-isp-sdk`](https://github.com/t3gemstone/camera-isp-sdk/tree/main/sensors/imx708) deposundaki IMX708 tanımı ve [ISP kurulum belgesi](https://docs.t3gemstone.org/tr/boards/o1/isp/installation) izlenir. Geliştirme kartında aynı sensör topluluk paketi [`gemstone-o1-imx708`](https://github.com/muozka/gemstone-o1-imx708) ile kuruldu. `test-seti/` ile değerlendirme için kamera bağlantısı gerekmez.

![Düzenek](docs/duzenek.jpg)

*3B baskı kasadaki T3 Gemstone O1 kartı ve MIPI CSI-2 şerit kabloyla bağlı aşağıya bakan Raspberry Pi Camera Module 3.*

![Test setinden örnekler](docs/ornek_ciktilar.jpg)

*Üstte gerçek tepsi fotoğrafı, ortada elle düzeltilmiş yer gerçeği maskesi, altta modelin tahmini (mavi: tepsi, sarı: yemek).*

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

# 4. Canlı uygulama: Pi Camera 3 (arayüz: http://<kart-ip>:8081)
#    Not: sudo python3 ortam değişkenlerini temizlediği için root kabuğunda source edilmelidir.
cd takimlar/a-eye
sudo su -c 'source /opt/t3-edgeai-env && python3 src/canli.py --model-dizini model'

# 5. Canlı uygulama: USB kamera (0 = /dev/video0) ya da video dosyası
sudo su -c 'source /opt/t3-edgeai-env && python3 src/canli.py --model-dizini model --kaynak 0'
```

Açılışta otomatik başlatmak isteğe bağlıdır: `sistem/wasteye.service` içindeki `WorkingDirectory` yolu klasörün konumuna göre düzenlenip `/etc/systemd/system/` altına kopyalanır ve `sudo systemctl enable --now wasteye` komutu çalıştırılır.

Değerlendirme betiği (`degerlendir.sh`) ve canlı uygulama (`src/canli.py`) çalışma sırasında hiçbir ağ ya da harici sunucu çağrısı yapmaz.

## Model

- **Mimari:** MobileNetV2 omurga + hafif FPN kod çözücü (`training/model_tanimi.py`). Giriş: `1×3×288×512` RGB (`0–255`, `float32`; görüntü normalizasyonu ilk evrişim katmanına katlanmıştır). Çıkış: `1×3×72×128` logit (1/4 çözünürlük). Yalnızca TIDL'in C7x'te çalıştırdığı katmanlar kullanıldı (`Conv`, katlanmış `BatchNorm`, `ReLU/ReLU6`, `Add`, `Resize nearest`).
- **Model biçimi:** ONNX (opset 11) + TIDL 11.0 derleme çıktıları (`model/artifacts/`).
- **Model dosyaları:** Repoda doğrudan yer alır (harici indirme gerekmez): `model/wasteye_seg.onnx` (7,6 MB), `model/artifacts/subgraph_0_tidl_net.bin` (3,7 MB), `model/artifacts/subgraph_0_tidl_io_1.bin` (185 KB) ve meta dosyaları.
- **Görev türü:** Anlamsal bölütleme (*semantic segmentation*). Sınıflar (`test-seti/siniflar.txt`): `0 arka_plan`, `1 tepsi`, `2 yemek`; `255` yok sayılan piksel.
- **Başarım metriği ve gerekçesi:** **mIoU** (3 sınıfın ortalama Kesişim/Birleşim oranı). Kalan yemek yüzdesi, yemek ve tepsi maskelerinin alan oranından hesaplanır; bu nedenle her üç sınıfın da piksel düzeyinde doğru ayrılması gerekir. Ana metriğe ek olarak `kalan_oran_mae` (gerçek ve tahmin edilen kalan yemek oranı arasındaki ortalama mutlak fark) ve `piksel_dogrulugu` da `sonuc.json` içinde raporlanır.
- **Eğitim verisi:**
  - **FoodSeg103** ([HuggingFace](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103), Apache-2.0): gerçek yemek dokuları ve maskeleri için kullanıldı; 103 yemek sınıfı tek `yemek` sınıfına indirgendi.
  - **6.000 sentetik tepsi görüntüsü:** `training/sentetik_tepsi.py` ile üretildi. 5 gözlü tabldot tepsi geometrisi çizilip gözlere FoodSeg103'ten kesilen yemek parçaları (dolu, yarım, kırıntı, boş) yerleştirildi; boş gözlere silik sos izi ve kaşık parlaması eklenip `tepsi` sınıfına atandı. Arka plan, ışık, gölge, perspektif ve kamera bulanıklığı rastgele üretildi.
  - Gerçek yemekhane fotoğrafları eğitimde **hiç kullanılmadı**.
- **Test verisi:** `test-seti/` klasöründe yemekhanede çekilmiş **37 gerçek tepsi fotoğrafı** bulunur (bazı kareler aynı tepsinin farklı açılardan çekimidir).
  - Biçim: T3 Gemstone [Segmentasyon](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats) biçimi (`siniflar.txt`, `goruntuler/*.jpg`, tek kanallı 8-bit `maskeler/*.png`).
  - Etiketleme: SAM ön-bölütlemesi + renk kuralları + elle düzeltme (`etiketleme/`).
  - Eğitimden ayrım: Bu 37 fotoğrafın hiçbiri model eğitiminde veya TIDL kalibrasyonunda kullanılmadı.
  - Kişisel veri temizliği (şartname md. 8): Kişi/el görünen bölgeler kırpıldı, uygun olmayan kareler çıkarıldı ve tüm fotoğrafların EXIF/konum üst verileri bulunmamaktadır.
- **Eğitim süreci:**
  - Ortam: Windows PC, Intel Arc GPU (PyTorch XPU).
  - v1: 6.000 adım, yığın 16, AdamW, OneCycleLR (`lr=1e-3`).
  - v3: v2'nin 1.000. adımından, silik izli yeni sentetik veriyle 2.500 adım ince ayar (`lr=2e-4`).
  - Kayıp: Çapraz entropi; FoodSeg103'teki "yemek değil" pikselleri için kısmi etiket kaybı (`-log(p_arka_plan + p_tepsi)`).
  - Tüm betikler ve yeniden üretim adımları `training/` altındadır ([training/README.md](training/README.md)).
- **Hızlandırıcıya derleme:**
  - TI [`edgeai-tidl-tools`](https://github.com/TexasInstruments/edgeai-tidl-tools) 11.0 (`SOC=am67a`, araç sürümü `11_00_06_00`, x86-64 Ubuntu 22.04): `training/tidl_derle.py`.
  - 8-bit nicemleme, 24 görüntüyle kalibrasyon (16 sentetik tepsi + 8 FoodSeg103; `test-seti/` kullanılmadı). Derleme ~9 dakika sürer (`model/derleme.json`).
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **C7x/MMA hızlandırıcısı:** Modelin 118 düğümünün **118'i (tamamı, 1 alt grafik)** C7x/MMA hızlandırıcısında çalışır (`model/derleme.json`).
  - **ARM CPU:** Model katmanı **0** düğüm. CPU'da yalnızca ön işleme (letterbox veya tensör kopyalama), argmax, OpenCV göz analizi (`src/bolmeler.py`) ve CO₂e hesabı (`src/emisyon.py`) çalışır.
- **Hazır model kullanıldıysa:** Omurga olarak `torchvision` ImageNet ön-eğitimli MobileNetV2 (`IMAGENET1K_V1`, BSD-3-Clause) kullanıldı; bölütleme başlığı ve tüm ağırlıklar bu yarışma için eğitildi.

### Göz analizi ve CO₂e hesabı (model dışı: `src/bolmeler.py`, `src/emisyon.py`)

1. **Tepsi dikdörtgeni:** Tepsi+yemek maskesinin en büyük bağlı bileşenine döndürülmüş dikdörtgen (`minAreaRect`) oturtulur.
2. **Göz şablonu ve yön seçimi:** 5 gözlü okul tepsisi şablonu (4 yemek gözü + çatal-kaşık gözü) dört yönde denenir. Çatal gözünde ve göz duvarlarında en az yemek bırakan, en-boy oranı şablona uyan yön seçilir; canlı akışta titremeyi önlemek için histerezis uygulanır.
3. **Kalan yüzde, gram ve CO₂e:** Her gözde `kalan oran = yemek alanı / (göz alanı × 0,85)` bulunur; günlük menüdeki porsiyon gramıyla çarpılarak artık gramı, Poore & Nemecek (2018) / Our World in Data ham ürün katsayılarından tarif oranlarıyla hesaplanan faktörle çarpılarak CO₂e bulunur.
4. **Boş zemin ve boş tepsi taraması:** Arayüzdeki tek tuşlu taramalarla boş masa (`kayit/bos_zemin.npy`, LAB uzayı + parlaklık kayması düzeltmesi) ve boş tepsideki yalancı yemek tabanı (`kayit/bos_tepsi.json`) ölçülerek gerçek ölçümlerden düşülür.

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

\* Test setindeki fotoğraflar yüksek çözünürlüklü telefon çekimleridir (en çok 1300 px); bu nedenle uçtan uca sürede ağırlıklı pay JPEG çözme ve CPU yeniden boyutlandırmaya gider. Canlı sistemde donanım ölçekleyici 512×288 kareyi doğrudan verir.

**Hızlandırıcı (TIDL INT8) ve CPU (FP32) karşılaştırması:**
- Aynı ONNX modeli PC CPU'sunda (`float32`, [`docs/sonuc_cpu_v3.json`](docs/sonuc_cpu_v3.json)) **mIoU 0,7958** ve **MAE 0,0592** verdi. C7x üzerinde 8-bit nicemleme doğruluğu düşürmedi (mIoU 0,7987).
- Kartın ARM CPU'sunda karşılaştırmalı ölçüm için `python3 src/degerlendir.py --test-seti test-seti --model-dizini model --sonuc /tmp/cpu.json --saglayici cpu` komutu kullanılabilir.

**Model gelişimi:**
- İlk deneme: ~4,5 FPS, mIoU 0,74.
- v1 (sentetik + FoodSeg103): mIoU 0,779, MAE 0,073.
- v3 (silik izli sentetik veri ile ince ayar): mIoU 0,799, MAE 0,060, yalnız C7x çıkarımı 12,8 ms.

**Bilinen zayıflıklar:**
- Boş gözdeki koyu sos izleri ve tepside bırakılan beyaz peçete/kaşık parlamaları bazen yemek olarak işaretlenebiliyor.
- Bej masa yüzeyleri boş zemin taraması yapılmazsa tepsiyle karışabiliyor.
- 37 fotoğraf ve 180° döndürülmüş halleriyle yapılan 74 yön testinin 69'unda tepsi yönü doğru bulundu (5 karede ters yön); kadrajda kesilmiş tepsilerde göz yerleşimi kayabiliyor.
- Sistem 2B alan ölçer; gram ve CO₂e değerleri porsiyon katsayılarına dayanan tahminlerdir, tartıyla doğrulanmamıştır.

## Demo videosu

- **YouTube bağlantısı:** *(30–90 sn kesintisiz, kurgusuz canlı çalışma çekimi yüklendikten sonra eklenecektir.)*

Videoda T3 Gemstone O1 kartı, kamera düzeneği ve modelin eğitim/test setinde yer almayan gerçek bir tepsi üzerinde canlı ve gerçek zamanlı çalışması tek çekimde gösterilir.

## Bu yarışmadaki katkı

Proje, takımın önceki OpenCV tabanlı Wasteye yemekhane pilotundan türetilmiştir. Önceki sürüm yalnızca renk ve doku eşiklemesiyle çalışıyor, her yeni yemek menüsü için elle renk kalibrasyonu gerektiriyordu.

Bu yarışma kapsamında yapılanlar:
- Sıfırdan bir derin öğrenme anlamsal bölütleme modeli tasarlandı ve eğitildi (sentetik tabldot üreteci + FoodSeg103 kısmi etiket kaybı).
- Gerçek yemekhane fotoğraflarından etiketli ve kişisel veriden arındırılmış 37 karelik test seti oluşturuldu.
- Model `edgeai-tidl-tools 11.0` ile 8-bit olarak T3 Gemstone O1'in C7x/MMA hızlandırıcısına derlendi (118/118 düğüm).
- Göz bazlı şablon oturtma, yön seçimi, boş tepsi/zemin kalibrasyonu ve CO₂e hesabı eklendi.
- Donanım ISP'si (`tiovxisp`) ve ölçekleyicisi (`tiovxmultiscaler`) ile ~30 FPS çalışan, internetsiz canlı sistem ve tarayıcı arayüzü geliştirildi.

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic) / Claude Code & Gemini:** Eğitim, sentetik veri üretimi, TIDL derleme, canlı çıkarım, arayüz ve dokümantasyon geliştirme ile hata ayıklama süreçlerinde kullanıldı.
- **Segment Anything (Meta, `facebook/sam-vit-base`, Apache-2.0):** Yalnızca test seti maskelerinin ön-bölütlemesinde yardımcı araç olarak kullanıldı; tüm maskeler elle denetlenip düzeltildi.

## Takım ve lisans

- **Takım:** A-Eye
- **Takım Kaptanı:** mhdkr2012-ai
- **Üyeler:** emirselahattindemirci78-max *(diğer takım üyelerinin GitHub kullanıcı adları PR öncesinde eklenecektir)*
- **Danışman:** var (lise takımı)
- **Etik ve kişisel veriler:** Bu repodaki kod, model, belge ve test görüntülerinde kişisel veri, yüz görüntüsü, 18 yaş altı bireylere ait görüntü, konum (EXIF) ya da gizli anahtar bulunmamaktadır.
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
| Pillow & PyArrow | [python-pillow.org](https://python-pillow.org/) · [arrow.apache.org](https://arrow.apache.org/) | MIT-CMU / Apache-2.0 | Yalnız PC'de veri hazırlama (`training/`) |
| Segment Anything & Transformers | [Meta SAM](https://github.com/facebookresearch/segment-anything) · [HuggingFace Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | Yalnız test seti ön-etiketleme (`etiketleme/`) |
| `camera-isp-sdk` / `gemstone-o1-imx708` | [t3gemstone/camera-isp-sdk](https://github.com/t3gemstone/camera-isp-sdk) · [muozka/gemstone-o1-imx708](https://github.com/muozka/gemstone-o1-imx708) | MIT / Apache-2.0 | IMX708 kamera ISP kurulumu |
