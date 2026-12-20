# Wasteye: yemekhane tepsisinde göz göz artık ölçümü

Tepsiye yukarıdan bakan kamera görüntüsünü kartın C7x hızlandırıcısında çalışan bir segmentasyon modeliyle işler. Her yemek gözünde kalan yüzdeyi, artık gramını ve CO₂e değerini internetsiz hesaplar.

## Problem ve kullanım senaryosu

Okul yemekhanesinde günde yüzlerce tepsi iade ediliyor. Hangi yemekten ne kadarının çöpe gittiği ölçülmüyor. Bu yüzden menü ve porsiyon kararları tahmine dayanıyor.

Wasteye, tepsi iade noktasına konan bir kamerayla her tepsiyi ölçer. Ölçüm her göz için ayrı yapılır ve şu değerleri verir: kalan yüzde, artık gramı ve artığın karbon ayak izi (CO₂e). Sonuçlar günlük CSV rapora yazılır.

Ölçümün kartta (uçta) yapılmasının nedenleri:
- **Gizlilik:** Görüntüde öğrencilerin elleri ve tepsileri var. Görüntü cihazdan çıkmaz, fotoğraf saklanmaz. Yalnızca sayısal sonuç kaydedilir.
- **Altyapı:** Yemekhanede güvenilir internet yok. Sistem internetsiz çalışır.
- **Hız:** Tepsi kameranın altında 1-2 saniye durur. Kart saniyede 30 kare işler.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A): 4× Cortex-A53, C7x DSP + MMA hızlandırıcı.
- **Kamera:** Raspberry Pi Camera Module 3 (Sony IMX708), MIPI CSI-2 ile bağlı. Görüntü kartın ISP'sinden (`tiovxisp`) ve donanım ölçekleyicisinden (`tiovxmultiscaler`) geçip doğrudan 512×288 RGB olarak gelir. USB kamera ya da video dosyası da kullanılabilir (`--kaynak`).
- **Bağlantı:** Laptopa USB Type-C ile bağlanır. Arayüz tarayıcıda `http://192.168.7.2:8081` adresinde açılır. Kart açılınca sistem kendiliğinden başlar.

Canlı uygulama için kameranın ISP kurulumu bir kez yapılır: T3'ün [`camera-isp-sdk`](https://github.com/t3gemstone/camera-isp-sdk/tree/main/sensors/imx708) deposundaki IMX708 tanımı ve [kurulum belgesi](https://docs.t3gemstone.org/tr/boards/o1/isp/installation) izlenir. Geliştirme kartında aynı sensör topluluk paketi [`gemstone-o1-imx708`](https://github.com/muozka/gemstone-o1-imx708) ile kuruldu. `test-seti/` ile değerlendirme için kamera gerekmez.

![Test setinden örnekler](docs/ornek_ciktilar.jpg)

*Üstte fotoğraf, ortada elle düzeltilmiş gerçek maske, altta modelin tahmini (mavi: tepsi, sarı: yemek).*

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Geliştirme ve ölçüm v2026.3 imajında yapıldı.

Kurulumdan sonra uygulama internet bağlantısı olmadan çalışır.

```bash
# Kurulum: ek paket ya da model indirme gerekmez (numpy, opencv ve onnxruntime-tidl referans ortamda hazır)
git clone https://github.com/mhdkr2012-ai/challenge-01.git
cd challenge-01

# test-seti/ ile değerlendirme (repo kök dizininden)
sudo python3 olcum/calistir.py --takim a-eye

# Canlı uygulama: Pi Camera 3 (arayüz: http://<kart-ip>:8081)
cd takimlar/a-eye
sudo bash -c 'source /opt/t3-edgeai-env; python3 src/canli.py --model-dizini model'

# Canlı uygulama: USB kamera (0 = /dev/video0) ya da video dosyası
sudo bash -c 'source /opt/t3-edgeai-env; python3 src/canli.py --model-dizini model --kaynak 0'
```

Açılışta otomatik başlatmak isteğe bağlıdır: `sistem/wasteye.service` içindeki `WorkingDirectory` satırı klasörün yerine göre düzeltilip dosya `/etc/systemd/system/` altına kopyalanır ve `sudo systemctl enable --now wasteye` çalıştırılır.

Değerlendirme betiği (`degerlendir.sh`) ağ çağrısı yapmaz. Canlı uygulama da internete bağlanmaz.

## Model

- **Mimari:** MobileNetV2 omurga + hafif FPN kod çözücü. Giriş 1×3×288×512 RGB (0-255, float). Çıkış 1×3×72×128 logit (1/4 çözünürlük).
- **Model biçimi:** ONNX (opset 11) + TIDL derleme çıktıları (`model/artifacts/`).
- **Model dosyaları:** `model/wasteye_seg.onnx` (7,6 MB) ve `model/artifacts/` repoda.
- **Görev türü:** Anlamsal bölütleme (semantic segmentation). Sınıflar: 0 arka plan, 1 tepsi, 2 yemek; 255 yok sayılır.
- **Başarım metriği ve gerekçesi:** mIoU (3 sınıf ortalaması). Kalan yüzde, yemek ve tepsi maskelerinin alanından hesaplanır. Bu yüzden iki maskenin piksel düzeyinde doğru olması gerekir. Ek metrik olarak `kalan_oran_mae` raporlanır: tahmin edilen ve gerçek kalan oran arasındaki ortalama mutlak fark. Bu, kullanıcının gördüğü sayının hatasıdır.
- **Eğitim verisi:**
  - **FoodSeg103** (Apache-2.0): yemek dokusu ve maskesi için; 103 sınıf "yemek" sınıfına indirgendi.
  - **6.000 sentetik tepsi görüntüsü:** `training/sentetik_tepsi.py` ile üretildi. Okul tepsisi geometrisi (5 göz) çiziliyor. Gözlere FoodSeg103'ten kesilen yemek parçaları konuyor. Boş gözlere de silik leke ve kaşık izi ekleniyor, bunlar "tepsi" olarak etiketleniyor. Arka plan, ışık, gölge, perspektif ve kamera bulanıklığı rastgele.
  - Gerçek fotoğraflar eğitimde **kullanılmadı**.
- **Test verisi:** `test-seti/` içinde takımın okul yemekhanesinde çektiği 37 gerçek tepsi fotoğrafı var. Bazı kareler aynı tepsinin farklı çekimidir.
  - Kişi görünen kısımlar kırpıldı; kırpılamayan ve karanlık kareler çıkarıldı. Fotoğraflarda kişisel veri yoktur.
  - Maskeler SAM ön-bölütlemesi + renk kuralları + elle düzeltmeyle hazırlandı (`etiketleme/`).
  - Biçim: segmentation (`goruntuler/*.jpg`, `maskeler/*.png`, `siniflar.txt`).
  - Bu fotoğraflar eğitimde hiç kullanılmadı.
- **Eğitim süreci:**
  - Ortam: Windows PC, Intel Arc GPU (PyTorch XPU).
  - v1: 6.000 adım, yığın 16, AdamW, OneCycle lr 1e-3.
  - v3: v2'nin 1.000. adımından, silik izli yeni sentetik veriyle 2.500 adım ince ayar, lr 2e-4.
  - Kayıp: çapraz entropi. FoodSeg103'te "yemek değil" pikselleri için kısmi etiket kaybı (arka plan ya da tepsi olabilir).
  - Betikler ve adımlar `training/` altında ([training/README.md](training/README.md)).
- **Hızlandırıcıya derleme:**
  - TI `edgeai-tidl-tools` (11.0, x86 Ubuntu 22.04, WSL içinde): `training/tidl_derle.py`.
  - 8 bit nicemleme, 24 görüntüyle kalibrasyon (16 sentetik tepsi + 8 FoodSeg103; gerçek test fotoğrafı kullanılmadı). Derleme ~7 dakika sürer.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - Modelin 118 düğümünün **118'i C7x/MMA'da** çalışır, CPU'da düğüm kalmaz (`model/derleme.json`).
  - CPU'da yalnızca şunlar çalışır: görüntüyü tensöre kopyalama, argmax, göz analizi (OpenCV) ve CO₂e hesabı.
- **Hazır model kullanıldıysa:** Omurga ImageNet ön-eğitimli MobileNetV2 (torchvision, BSD-3-Clause). Model bu yarışma için eğitildi.

### Göz analizi ve CO₂e (model dışı, `src/bolmeler.py`, `src/emisyon.py`)

1. **Tepsi dikdörtgeni:** Tepsi maskesinin en büyük parçasına döndürülmüş dikdörtgen (`minAreaRect`) oturtulur.
2. **Göz şablonu:** 5 gözlü okul tepsisi şablonu dört yönde denenir: 4 yemek gözü ve çatal-kaşık gözü. Çatal gözünde ve göz duvarlarında en az yemek bırakan yön seçilir. En-boy oranı uymayan yönler cezalandırılır, ani yön değişimine de histerezis cezası uygulanır.
3. **Kalan yüzde:** Her göz için hesaplanır: göz içindeki yemek alanı / (göz alanı × 0,85 dolu kaplama).
4. **Gram:** Kalan yüzde × menüdeki porsiyon gramı.
5. **CO₂e:** Gram × yemeğin katsayısı.
   - Katsayılar Poore & Nemecek (2018) ham ürün değerlerinden (Our World in Data, CC BY 4.0) tarif oranlarıyla hesaplanır.
   - Örnek: etli türlü 12,5, pirinç pilavı 1,9, mercimek çorbası 0,3 kg CO₂e/kg.
6. **Menü:** Arayüzden seçilir ve `kayit/menu.json` dosyasına yazılır.
7. **Boş tepsi taraması:** Arayüzdeki "Boş tepsiyi tara" düğmesi, boş tepside 2 sn boyunca her gözde görülen yalancı yemek oranını (silik iz, leke) `kayit/bos_tepsi.json` dosyasına yazar. Sonraki ölçümlerde bu oran düşülür: `(oran - taban) / (1 - taban)`. Taramadaki tepsi günlük kayda yazılmaz. Bir gözde %35'ten fazla yemek görünürse tarama reddedilir.
8. **Boş zemin taraması:** Eski OpenCV sürümündeki "boş masayı öğren" özelliğinin karşılığı. Kameranın altı boşken "Boş zemini tara" düğmesi zemini (128×72 LAB, 2 sn medyan) `kayit/bos_zemin.npy` dosyasına yazar. Sonra zeminden farklı olmayan pikseller model ne derse desin arka plan sayılır (bej masayı tepsi sanma hatası için). Parlaklık kayması görüntü kenarından ölçülüp düzeltilir, farklı bölgenin içindeki delikler doldurulur. Görüntü taramada kıpırdarsa kayıt yapılmaz. Eşik: `canli.py` içinde `ZEMIN_ESIK`.

## Sonuçlar

Kartta, TIDL (C7x) ile, `test-seti/` (37 gerçek tepsi fotoğrafı) üzerinde, v3 modeli (`docs/sonuc_kart_v3.json`):

| | Değer |
|---|---|
| mIoU | **0,799** (arka plan 0,823 · tepsi 0,783 · yemek 0,790) |
| Kalan oran hatası (MAE) | **0,060** (%6) |
| Piksel doğruluğu | 0,885 |
| Model gecikmesi (yalnız C7x çıkarımı) | **12,8 ms** |
| FPS / gecikme ort. / p95 (test seti, uçtan uca) | 11,2 / 89 ms / 111 ms* |
| Canlı sistem (kamera + model + göz analizi + arayüz) | **~30 FPS** (kamera sınırı) |

\* Test setindeki fotoğraflar telefon çözünürlüğünde (en çok 1300 px). Bu yüzden JPEG çözme ve yeniden boyutlandırma, değerlendirme süresinin çoğunu alır. Canlı sistemde kamera 512×288 kareyi doğrudan verir.

**Hızlandırıcı / CPU karşılaştırması:**
- Aynı model PC CPU'sunda (ONNX Runtime, float32) mIoU 0,796 verdi. 8 bit nicemleme doğruluğu düşürmedi.
- Kartın ARM CPU'sunda hız ölçümü yapılmadı. Karşılaştırma için `src/degerlendir.py --saglayici cpu` kullanılabilir.

**Gelişim:** İlk sürüm 4,5 FPS ve mIoU 0,74 idi. v1 modeli mIoU 0,779 ve MAE 0,073 verdi. v3 modeli mIoU 0,799 ve MAE 0,060 verdi.

**Bilinen zayıflıklar:**
- Boş gözdeki silik izler bazen yemek sayılıyor.
- Tepside bırakılan peçete ve kaşıktaki parlama yemek sanılabiliyor (yukarıdaki örneklerde görülüyor).
- Bej masa bazen tepsi sanılıyor.
- Tepsinin yönü bazen ters bulunuyor: test fotoğrafları ve 180° döndürülmüş hâlleriyle yapılan 74 denemenin 5'inde. Kadrajda kesilmiş tepsilerde göz yerleşimi de kayabiliyor.
- Sistem alan ölçer, hacim ölçmez. Gram değeri tahmindir, tartıyla doğrulanmadı.

## Demo videosu

[Bağlantı eklenecek.]

## Bu yarışmadaki katkı

Proje, takımın COP31 pilotundaki OpenCV tabanlı Wasteye sisteminden türetildi. O sistem renk ve doku eşiklemesiyle çalışıyordu. Her menü için elle kalibrasyon gerekiyordu.

Bu yarışma süresinde yapılanlar:
- Sıfırdan bir segmentasyon modeli eğitildi: sentetik tepsi üreteci + FoodSeg103.
- Gerçek tepsi fotoğraflarından etiketli bir test seti hazırlandı.
- Model TIDL ile C7x'e derlendi.
- Göz bazlı analiz ve CO₂e hesabı eklendi.
- Donanım ISP'si ve ölçekleyicisiyle 30 FPS çalışan yeni bir canlı sistem ve arayüz yazıldı.

## Kullanılan yapay zekâ araçları

- **Claude (Anthropic), Claude Code:** Eğitim, sentetik veri, TIDL derleme, canlı sistem ve arayüz kodunun yazılmasında kullanıldı. Kart üzerinde hata ayıklama ve hız iyileştirmesinde de kullanıldı.
- **SAM (Segment Anything, Meta, Apache-2.0):** Test seti maskelerinin ön-bölütlemesinde kullanıldı. Maskeler renk kurallarıyla birleştirildi ve elle düzeltildi.

## Takım ve lisans

- **Takım:** A-Eye
- **Takım Kaptanı:** mhdkr2012-ai
- **Üyeler:** [GitHub kullanıcı adları]
- **Danışman:** var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - FoodSeg103 (Apache-2.0)
  - MobileNetV2 ImageNet ağırlıkları (torchvision, BSD-3-Clause)
  - Poore & Nemecek 2018 / Our World in Data (CC BY 4.0)
  - TI edgeai-tidl-tools ve onnxruntime-tidl (BSD-3-Clause / MIT)
  - OpenCV (Apache-2.0)
  - PyTorch (BSD-3-Clause)
  - Segment Anything (Apache-2.0, yalnız etiketlemede)

