# BEAT Duba Göz

İnsansız deniz aracının (İDA) kamerasından gelen görüntüde parkur dubalarını beş renk sınıfıyla, internet ya da harici hızlandırıcı olmadan, tamamen T3 Gemstone O1 kartı üzerinde gerçek zamanlı tespit eden yapay zekâ çözümü.

## Problem ve kullanım senaryosu

TEKNOFEST İnsansız Deniz Aracı yarışmasında tekne, parkuru dubaların rengine göre otonom geçer: turuncu dubalar parkur kenarını, sarı dubalar engelleri, kırmızı, yeşil ve siyah şamandıralar hedefleri gösterir. Teknenin karar verebilmesi için kameradaki her dubanın yerini ve rengini her karede bulması gerekir.

Çıkarımın tekne üzerindeki kartta (uçta) yapılmasının gerekçesi:
- Su üstünde güvenilir internet bağlantısı yoktur. Görüntüyü kıyıya ya da buluta göndermek gecikme ve bağlantı kopması riski getirir.
- Dümen kararı birkaç yüz milisaniye içinde verilmelidir. Uzak sunucuya gidip gelen görüntü bu süreyi aşar.
- Kartın kendi hızlandırıcısı (C7x/MMA, 4 TOPS), tespit ağını teknenin güç ve ağırlık sınırları içinde çalıştırır.

## Donanım düzeneği

Görüntü, T3 Gemstone kartına bağlı kameradan alınır. [Kameranın model adı ve bağlantı şekli (USB / MIPI CSI) eklenecek.]

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Kartın bu ortama göre hazırlanması: [docs/kart-kurulum.md](docs/kart-kurulum.md).

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır. Ek Python ya da sistem paketi gerekmez: numpy, OpenCV ve TIDL sağlayıcılı ONNX Runtime referans ortamla gelir (kartta `src/ortam_raporu.py` ile doğrulanacak).

Model dosyaları repoda değildir; HuggingFace'ten `model/indir.txt` ile SHA256 doğrulamalı indirilir. Jüri betiği (`olcum/calistir.py`) bunu kendisi yapar, ardından `kurulum.sh` TIDL dosyalarını `model/artifacts/` altına taşır. Uygulamayı elle çalıştırmak için aynı iki adım:

```bash
sudo su
source /opt/t3-edgeai-env

# Model dosyalarını indir ve SHA256 özetlerini doğrula (internet gerekir; yalnızca bir kez)
cd takimlar/beat
while read -r ad adres ozet; do
  case "$ad" in ""|\#*) continue ;; esac
  curl -fL -o "model/$ad" "$adres" && echo "$ozet  model/$ad" | sha256sum -c -
done < model/indir.txt
bash kurulum.sh
cd ../..

# Kartın yazılım ortamını raporla (salt okunur; hızlandırıcının görünüp görünmediğini de gösterir)
python3 takimlar/beat/src/ortam_raporu.py --json /tmp/ortam_raporu.json

# Uygulamayı çalıştırma (canlı kamera; görüntü tarayıcıdan izlenir, Ctrl+C ile durur)
python3 takimlar/beat/src/kamera.py --kaynak 0
# Bilgisayardan izlemek için (yayın varsayılan olarak yalnızca kartın kendisine açıktır):
#   bilgisayarda: ssh -L 8080:localhost:8080 gemstone@<kart-ip>   ->   tarayıcıda http://localhost:8080
# Video dosyasıyla:            --kaynak video.mp4 --dongu
# Çizimli videoyu kaydetmek:   --kayit demo.mp4

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim beat
```

Kartsız çalışan testler (metrik hesabı, değerlendirme akışı, ön ve son işleme, kamera okuma):

```bash
python3 takimlar/beat/src/test_olcum.py
python3 takimlar/beat/src/test_cikarim.py
python3 takimlar/beat/src/test_kamera.py
```

Değerlendirme `sonuc.json`'ın yanına `tahminler.json`'ı da yazar: her test görüntüsü için tespit edilen kutular. Aynı repo başka bir kartta çalıştırıldığında yalnızca metriğin değil kutuların da aynı çıktığı bu dosyayla karşılaştırılabilir.

## Model

- **Mimari:** YOLO11s (Ultralytics), tek aşamalı, çapasız nesne tespit ağı, 9,4 milyon parametre. Yapısı: C3k2 bloklu omurga, SPPF, C2PSA dikkat bloğu, P3/P4/P5 (adım 8/16/32) ölçeklerinde ayrık kafa, DFL kutu çözümü (16 kutucuk). Kartta giriş 640×384: 16:9 kare oran korunarak 640×360'a sığdırılır, alta 24 satır dolgu eklenir. Eğitim 1280 girişle yapıldı; 1280×736 da derlendi, ama hesabı yaklaşık 4 kat olduğu için 640×384 seçildi (karşılaştırma: [training/README.md](training/README.md)).
- **Model biçimi:** ONNX (opset 17), ham kafa çıktılı (kutu çözümü ve NMS ağın dışında), TIDL ile 8 bit derlenmiş. `model/indir.txt` TIDL 11_00_08_00 derlemesini indirir; 11_00_00_00 derlemesi de aynı HuggingFace deposundadır. [Hangisinin kullanılacağı, referans ortamdaki kartta hangisinin yüklendiğine göre kesinleşecek.]
- **Model dosyaları:** HuggingFace'te ([ayberj/beat-duba-goz](https://huggingface.co/ayberj/beat-duba-goz)); bağlantılar ve SHA256 özetleri [model/indir.txt](model/indir.txt)'de. Ayrıntı: [model/README.md](model/README.md).
- **Görev türü:** Nesne tespiti, 5 sınıf: `orange_buoy` (0), `yellow_buoy` (1), `red_buoy` (2), `green_buoy` (3), `black_buoy` (4).
- **Başarım metriği ve gerekçesi:** mAP@0.5.
  - Görev, dubanın hem yerini hem rengini (sınıfını) doğru bulmayı gerektirir. Yanlış renk, teknenin yanlış taraftan geçmesi demektir.
  - mAP@0.5 hem kaçırılan dubaları (anma) hem de yanlış alarmları (kesinlik) tüm güven eşiklerinde birlikte ölçer ve nesne tespitinde yaygın, karşılaştırılabilir bir ölçüttür.
  - 0,5 örtüşme eşiği, uzaktaki birkaç piksellik dubalarda küçük kutu kaymalarının sonucu bozmaması için seçildi.
  - Ek olarak `sonuc.json`'a şunlar yazılır: mAP@0.5:0.95, 0,25 güvende kesinlik ve anma, FPS, gecikme (ortalama ve p95).
  - Hesap `src/olcum.py` içindedir ve pycocotools'un COCOeval akışını izler.
- **Eğitim verisi:** TEKNOFEST 2026 İDA şartnamesindeki duba ölçü ve renklerine göre Blender'da üretilmiş sentetik görüntüler (3B geometriden otomatik YOLO etiketi) ve gerçek bir parkur videosundan alınmış kareler. [Videonun kaynağı ve kullanım izni eklenecek.] Etiketleme biçimi YOLO (sınıf, merkez x/y, genişlik, yükseklik; 0-1 aralığında). Eğitim 1488 görüntü (1350 sentetik, 138 gerçek) ve 8978 kutu; doğrulama 161 görüntü (150 sentetik, 11 gerçek) ve 860 kutu. Eğitim kutularının sınıf dağılımı: turuncu 3946, sarı 3625, kırmızı 473, yeşil 461, siyah 473.
- **Test verisi:** `test-seti/` klasöründe 100 etiketli kare (1280×720 JPEG, YOLO etiketi; 661 kutu: turuncu 356, sarı 237, kırmızı 27, yeşil 21, siyah 20). **Görüntüler sentetiktir:** Blender'da kurulan tek bir duba parkurunun 500 karelik kesintisiz videosundan her 5. kare. Etiketler 3B geometriden otomatik üretildi. Sahne eğitimden sonra, ayrı bir yerleşim ve duba geometrisiyle kuruldu ve eğitimde kullanılmadı; ancak su, gökyüzü ve kıyı eğitimdeki sentetik verinin Blender kütüphanesinden gelir. Bu yüzden sonuç, gerçek deniz görüntüsündeki başarımın ölçüsü değildir. Eğitim verisiyle kopya denetiminde (`training/sizinti_kontrol.py`) birebir kopya çıkmadı; 9 karede fark özeti eşiğin altında kaldı, gözle bakılan örnekler farklı sahnelerdir (ortak yanları ufuk ve su). Ayrıntı: [test-seti/README.md](test-seti/README.md).
- **Eğitim süreci:** COCO üzerinde ön eğitimli `yolo11s.pt`'den ince ayar. Ultralytics 8.4.35, 1280 giriş, en çok 300 epoch (30 epoch iyileşme yoksa erken durma), batch 16, tek GPU, seed 0, deterministik. Ayarların tamamı checkpoint'in içinden okunarak [training/egitim_ayarlari.yaml](training/egitim_ayarlari.yaml)'a yazıldı. Eğitim sonundaki doğrulama: mAP@0.5 0,968, mAP@0.5:0.95 0,919 (doğrulama kümesi eğitimle aynı kaynaklardan; test sonucu değildir).
- **Hızlandırıcıya derleme:** `training/yolo_disa_aktar.py` ağı ham kafa çıktılı ONNX'e aktarır. Bu sırada SPPF'teki 5×5 MaxPool, bit bit aynı sonucu veren iki 3×3 MaxPool'a çevrilir ve şekil çıkarımı uygulanır. Ardından `training/tidl_derle.py` TI edgeai-tensorlab ortamında (Ubuntu 22.04) TIDL araçlarıyla, hedef AM67A, 8 bit niceleme ve 12 kalibrasyon karesiyle derler. Kalibrasyon kareleri doğrulama verisinden alınır, test setinden alınmaz.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **Hızlandırıcıda (C7x/MMA):** ağın tamamı (evrişimler, C2PSA dikkat bloğu, SPPF, kafa evrişimleri). 640×384 girişte 308 düğümün 308'i C7x'te, CPU'ya düşen düğüm yok, desteklenmeyen katman yok, tek alt grafik; 6,47 GMAC. TI benzeticisinin (perfsim) ağ için tahmini 11_00_08_00 ile 38,1 ms, 11_00_00_00 ile 55,7 ms / kare; kartta ölçülecek.
  - **CPU'da (ARM Cortex-A53, `src/cikarim.py`):** görüntünün küçültülüp doldurulması, DFL kutu çözümü, sınıf başına NMS (IoU 0,7) ve kutuların özgün görüntüye ölçeklenmesi.
  - Ölçülen gecikme bu adımları içerir, görüntünün diskten okunmasını içermez.
  - [Kartta ölçülen süre dağılımı eklenecek.]
- **Hazır model kullanıldıysa:** Ultralytics `yolo11s.pt` (COCO ön eğitimli) başlangıç ağırlığı olarak kullanıldı; lisansı AGPL-3.0 (aşağıda).

## Sonuçlar

[`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar kartta ölçüldükten sonra eklenecek.]

| | Değer |
|---|---|
| mAP@0.5 | |
| FPS | |
| Gecikme ortalama / p95 (ms) | |

**Bilgisayarda ön ölçüm (kart sonucu değildir):** aynı kod ve `model.onnx`, derlenmemiş hâliyle bilgisayar CPU'sunda sentetik `test-seti/` üzerinde mAP@0.5 0,873, mAP@0.5:0.95 0,705; 0,25 güvende kesinlik 0,595, anma 0,790. 8 bitlik TIDL derlemesi (11_00_08_00) TI'ın bilgisayar benzetiminde mAP@0.5 0,860, mAP@0.5:0.95 0,629; kesinlik 0,621, anma 0,766. Benzetimin hızı kartın hızını göstermez.

Hızlandırıcılı ve yalnız CPU'da çalışmanın karşılaştırması (`--saglayici cpu`) da buraya eklenecek.

## Demo videosu

[YouTube bağlantısı eklenecek.]

## Bu yarışmadaki katkı

Duba tespit modeli, takımın TEKNOFEST 2026 İnsansız Deniz Aracı yarışması için yaptığı çalışmadan gelir: sentetik veri üretimi ve YOLO11s eğitimi Ağustos 2026'da, bu yarışmadan önce yapıldı. Bu yarışma süresinde yapılanlar:

- **Karta taşıma ve hızlandırıcıya uyarlama:** ham kafa çıktılı dışa aktarma ve 5×5 MaxPool'un bit bit aynı karşılığı (`training/yolo_disa_aktar.py`), TIDL derleme betiği (`training/tidl_derle.py`).
- **Kartta çıkarım:** kutu çözümü ve NMS numpy ile yazıldı (`src/cikarim.py`). Aynı 111 doğrulama görüntüsünde Ultralytics'in kendi doğrulaması mAP@0.5 0,582, bu hat (ONNX, CPU) 0,578 verdi.
- **Değerlendirme hattı ve metrik hesabı:** `src/degerlendir.py`, `src/olcum.py`.
- **Canlı kamera uygulaması:** `src/kamera.py`.
- **Kart sınama araçları:** ortam raporu ve paket sınaması (`src/ortam_raporu.py`, `src/paket_sina.py`, `src/deneme.py`).
- **Sızıntı denetimi:** eğitim-test kopya denetimi (`training/sizinti_kontrol.py`).

[Kart ölçümleri eklenecek.]

## Kullanılan yapay zekâ araçları

Claude Code (Anthropic): veri hazırlama ve dönüştürme betiklerinin yazılması, ONNX/TIDL dönüştürme adımları, çıkarım/değerlendirme/kamera kodu ile testlerinin taslağı ve bu README'nin taslağı için kullanıldı. Üretilen kod ve sonuçlar takım tarafından çalıştırılıp doğrulandı.

## Takım ve lisans

- **Takım:** beat
- **Takım Kaptanı:** klashain
- **Üyeler:** klashain, AyberkTheGrift
- **Danışman:** Var
- **Lisans:** Bu repodaki kod ve belgeler referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın. **Model ağırlıkları bu lisansın dışındadır:** aşağıya bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - **YOLO11s (Ultralytics) ve ön eğitimli `yolo11s.pt` ağırlıkları:** AGPL-3.0, https://github.com/ultralytics/ultralytics. Teslim edilen duba modeli (`best.pt` ve ondan türetilen `model.onnx` ile TIDL dosyaları) bu ağırlıklardan ince ayarla elde edildiği için AGPL-3.0 lisansına tabidir.
  - Ultralytics Python kütüphanesi (yalnız eğitim ve ONNX'e aktarmada; kartta kullanılmaz), AGPL-3.0, https://github.com/ultralytics/ultralytics
  - COCO 2017 (ön eğitim verisi, Ultralytics tarafından): etiketler CC BY 4.0, görüntüler Flickr kullanım koşulları, https://cocodataset.org
  - ONNX Runtime (kartta referans ortamla gelen TI derlemesi), MIT, https://github.com/microsoft/onnxruntime
  - NumPy, BSD-3-Clause, https://github.com/numpy/numpy
  - OpenCV, Apache-2.0, https://github.com/opencv/opencv
  - Pillow (OpenCV yoksa görüntü okuma), MIT-CMU, https://github.com/python-pillow/Pillow
  - TI edgeai-tidl-tools (modelin TIDL'e derlenmesi; `model/artifacts/` bu araçların çıktısıdır), Texas Instruments Text File License, https://github.com/TexasInstruments/edgeai-tidl-tools
  - TI edgeai-tensorlab (derleme ortamı), BSD-3-Clause, https://github.com/TexasInstruments/edgeai-tensorlab
