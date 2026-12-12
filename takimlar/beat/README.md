# BEAT Drone Göz

İnsansız hava aracı görüntülerinde **Taşıt** nesnelerini, internet ya da harici hızlandırıcı olmadan, tamamen T3 Gemstone O1 kartı üzerinde gerçek zamanlı tespit eden yapay zekâ çözümü.

## Problem ve kullanım senaryosu

Arama-kurtarma, afet sonrası hasar tespiti ve sınır/alan güvenliği gibi görevlerde drone'dan alınan görüntüdeki araçların hızla bulunması gerekir. Bu görevlerin yapıldığı sahada çoğu zaman güvenilir internet bağlantısı yoktur; görüntüyü buluta ya da yer istasyonuna göndermek gecikme, bant genişliği ve veri gizliliği sorunları doğurur.

Çıkarımı drone üzerindeki kartta (uçta) yapmak bu sorunları ortadan kaldırır: görüntü karttan çıkmaz, sonuç milisaniyeler içinde elde edilir ve bağlantı koptuğunda da sistem çalışmaya devam eder. Kartın kendi hızlandırıcısına (C7x/MMA) sığacak boyutta, takımın kendi tespit ağı Beyaz kullanılır; ağın tamamı hızlandırıcıda çalışır.

## Donanım düzeneği

[Kamera henüz belirlenmedi; kullanılan kamera, model adı ve bağlantı şekli (USB / MIPI CSI) eklenecek.]

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0. Kartın bu ortama göre hazırlanması: [docs/kart-kurulum.md](docs/kart-kurulum.md).

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır. Ek Python ya da sistem paketi gerekmez: numpy, OpenCV ve TIDL sağlayıcılı ONNX Runtime referans ortamla gelir (kartta `src/ortam_raporu.py` ile doğrulanacak).

```bash
sudo su
source /opt/t3-edgeai-env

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

- **Mimari:** Beyaz, takımın kendi geliştirdiği tek aşamalı, çapasız (anchor-free) nesne tespit ağı. Yapısı: C2f (CSP) bloklu omurga ve SPPF, PAN-FPN boynu, P3/P4/P5 (adım 8/16/32) ölçeklerinde ayrık kafa. Kutu dağılım odaklı (DFL, 16 kutucuk) çözülür. Giriş 640×384: 16:9 kare oran korunarak 640×360'a küçültülür, alta 24 satır dolgu eklenir. [Boy (s) ve GMAC son model derlenince yazılacak.]
- **Model biçimi:** ONNX (opset 17), ham çıktılı. TIDL 11_00_08_00 ile 8 bit derlenmiş.
- **Model dosyaları:** `model/` altında ([model/README.md](model/README.md)): `model.onnx`, `model_bilgisi.json`, `artifacts/`, `derleme.json`. [Son model eklenecek.]
- **Görev türü:** Nesne tespiti, 1 sınıf: Taşıt (0).
- **Başarım metriği ve gerekçesi:** mAP@0.5.
  - Görev, nesnenin konumunu ve sınıfını birlikte doğru bulmayı gerektirir.
  - mAP@0.5 hem kaçırılan nesneleri (geri çağırma) hem de yanlış alarmları (kesinlik) tüm güven eşiklerinde birlikte ölçer ve nesne tespitinde yaygın kullanılan, karşılaştırılabilir bir ölçüttür.
  - 0.5 örtüşme eşiği, birkaç piksellik kutu kaymasının büyük etki yarattığı küçük nesneler için uygundur.
  - Ek olarak `sonuc.json`'a şunlar yazılır: mAP@0.5:0.95, 0,25 güvende kesinlik ve anma, FPS, gecikme (ortalama ve p95).
  - Hesap `src/olcum.py` içindedir ve pycocotools'un COCOeval akışını izler.
- **Eğitim verisi:** TEKNOFEST Yapay Zekâ yarışması drone görüntüleri (Taşıt etiketli kareler), YOLO biçiminde. [Kullanılan oturumlar, görüntü ve kutu sayısı eklenecek.]
- **Test verisi:** [`test-seti/` klasöründeki verinin kaynağı, boyutu ve biçimi eklenecek. Test verisi eğitimde hiç kullanılmamış ayrı bir uçuştan seçilecek; kopya denetimi `training/sizinti_kontrol.py` ile yapılıp sonucu buraya yazılacak.]
- **Eğitim süreci:** Beyaz Studio, hedef cihaz T3 Gemstone (kutu görevi, P3-P5, 640 giriş), tek NVIDIA dizüstü GPU. [Adım sayısı, doğrulama mAP'ı eklenecek.] Hat ve derleme ayrıntıları `training/README.md`'de.
- **Hızlandırıcıya derleme:** model kutu çözümü olmadan ONNX'e aktarılır. Aktarmada şekil çıkarımı uygulanır ve 5×5 MaxPool, bit bit aynı iki 3×3 MaxPool'a çevrilir. Ardından TI edgeai-tensorlab ortamında (WSL Ubuntu 22.04) TIDL araçları 11_00_08_00 ile, hedef AM67A, 8 bit niceleme ve 12 kalibrasyon karesiyle derlenir.
- **Hızlandırıcıda / CPU'da çalışan kısım:**
  - **Hızlandırıcıda (C7x/MMA):** ağın tamamı. Aynı hatta derlenen deneme modelinde 289 düğümün 289'u, tek alt grafik.
  - **CPU'da (ARM Cortex-A53, `src/cikarim.py`):** görüntünün küçültülüp doldurulması, DFL kutu çözümü, sınıf başına NMS (IoU 0,7) ve kutuların özgün görüntüye ölçeklenmesi.
  - Ölçülen gecikme bu adımları içerir, görüntünün diskten okunmasını içermez.
  - [Kartta ölçülen dağılım eklenecek.]
- **Hazır model kullanıldıysa:** [Son eğitimin başlangıç ağırlıkları eklenecek.]

## Sonuçlar

[`olcum/calistir.py` ile `test-seti/` üzerinde elde edilen sonuçlar kartta ölçüldükten sonra eklenecek.]

| | Değer |
|---|---|
| mAP@0.5 | |
| FPS | |
| Gecikme ortalama / p95 (ms) | |

Hızlandırıcılı ve yalnız CPU'da çalışmanın karşılaştırması (`--saglayici cpu`) da buraya eklenecek.

## Demo videosu

[YouTube bağlantısı eklenecek.]

## Bu yarışmadaki katkı

Proje, takımın TEKNOFEST Yapay Zekâ yarışması için yaptığı drone görüntülerinde nesne tespiti çalışmasından türetilmiştir. Bu yarışma süresinde yapılanlar:

- **Karta derleme:** Beyaz ağı TIDL'e uyarlandı. Ham çıktılı dışa aktarma, şekil çıkarımı ve 5×5 MaxPool'un bit bit aynı karşılığı sayesinde ağın tamamı hızlandırıcıda çalışıyor.
- **Hedef cihaz seçeneği:** modeli eğitirken karta uygun boyutta tutan ve eğitim bitince otomatik derleyen bir seçenek Beyaz Studio'ya eklendi.
- **Kartta çıkarım:** kutu çözümü ve NMS numpy ile yazıldı; Beyaz'ın kendi tespitiyle birebir aynı sonucu verdiği doğrulandı (`src/cikarim.py`).
- **Değerlendirme hattı ve metrik hesabı:** `src/degerlendir.py`, `src/olcum.py`.
- **Canlı kamera uygulaması:** `src/kamera.py`.
- **Kart sınama araçları:** ortam raporu ve paket sınaması (`src/ortam_raporu.py`, `src/paket_sina.py`).
- **Sızıntı denetimi:** eğitim-test kopya denetimi (`training/sizinti_kontrol.py`).

[Son modelin eğitimi ve kart ölçümleri eklenecek.]

## Kullanılan yapay zekâ araçları

Claude Code (Anthropic): veri hazırlama ve dönüştürme betiklerinin yazılması, eğitim denemelerinin planlanması ve izlenmesi, ONNX/TIDL dönüştürme adımları, çıkarım/değerlendirme/kamera kodu ile testlerinin taslağı ve bu README'nin taslağı için kullanıldı. Üretilen kod ve sonuçlar takım tarafından çalıştırılıp doğrulandı.

## Takım ve lisans

- **Takım:** beat
- **Takım Kaptanı:** klashain
- **Üyeler:** klashain, AyberkTheGrift
- **Danışman:** Var
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - Ultralytics YOLO, AGPL-3.0, https://github.com/ultralytics/ultralytics
  - VisDrone2019-DET, yalnızca akademik/araştırma amaçlı kullanım, https://github.com/VisDrone/VisDrone-Dataset
  - TEKNOFEST Yapay Zekâ yarışması veri seti, TEKNOFEST kullanım koşulları
  - TI edgeai-tidl-tools, BSD-3-Clause, https://github.com/TexasInstruments/edgeai-tidl-tools
