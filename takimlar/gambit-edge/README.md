# gambit-edge: Kamerayla tahtayı okuyan internetsiz satranç oyuncusu ve antrenörü

Tepeden bakan bir kamera sıradan bir satranç tahtasını okur. Her kare T3-GEM-O1'in hızlandırıcısında 13 sınıftan birine ayrılır, hamle kurallara göre bulunur ve Stockfish karşılık verir. Sonuç HDMI ekranda gösterilir.

## Problem ve kullanım senaryosu

Akıllı satranç tahtaları pahalıdır ve taşların altında sensör ister. Telefon uygulamaları ise oyuncuyu ekrana bağlar ve çoğu buluta görüntü gönderir. gambit-edge herhangi bir tahtayı ve takımı, yalnızca bir kamera ve O1 kartıyla akıllı hale getirir:

- **Bilgisayara karşı oyna:** siz tahtada oynarsınız, kart hamleyi okur, motorun cevabı ekranda okla gösterilir, siz tahtada yaparsınız.
- **Antrenör:** iki kişi oynar. Her hamle değerlendirilir, hata yapılırsa en iyi hamle gösterilir.
- **Kayıt:** oyun kendiliğinden PGN olarak kaydedilir (turnuva, kulüp, ders).

**Neden uçta:** Kulüp ve okul gibi ortamlarda internet her zaman yoktur. Görüntünün sürekli buluta gönderilmesi gecikme ve gizlilik sorunu yaratır (kamerada oyuncuların elleri ve ortam görünür). Hamle tespiti saniyede birkaç kez 64 karenin sınıflandırılmasını gerektirir. Bu iş kartın C7x/MMA hızlandırıcısında yapılır, motor ve kurallar CPU'da çalışır. Böylece cihaz tek başına, internetsiz ve düşük güçle çalışır.

## Donanım düzeneği

- T3 Gemstone O1 (TI AM67A)
- Kamera: tahtanın tam üstünde, ~60 cm yükseklikte sabit bir kola bağlı. Bağlantı türü ve model düzenek kurulunca yazılacak.
- Satranç tahtası ve takımı, masa lambası
- HDMI ekran, klavye (kalibrasyon ve mod seçimi için)

![Düzenek](docs/duzenek.jpg)

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Değerlendirme (degerlendir.sh) referans ortam dışında paket istemez.
# Canlı demo için kurulum (kartta, internet varken bir kez):
sudo apt install stockfish=14.1-1
pip install chess==1.11.2

# Uygulamayı çalıştırma (internetsiz)
sudo su; source /opt/t3-edgeai-env
cd takimlar/gambit-edge
python3 src/kalibre.py --kamera 0                 # kamera sabitlendikten sonra bir kez: köşeler a8,h8,h1,a1
python3 src/canli.py --kamera 0 --mod oyna --renk beyaz --tam-ekran
python3 src/canli.py --kamera 0 --mod antrenor
python3 src/canli.py --kamera 0 --mod kayit

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gambit-edge
```

Canlı uygulamada `u` son hamleyi geri alır, `n` yeni oyun başlatır, `q` çıkar.

## Model

- **Mimari:** MobileNetV2-lite (TI Edge AI Model Maker, `mobilenet_v2_lite`), giriş 128×128 RGB, 13 sınıf.
- **Model biçimi:** ONNX + TIDL artefaktları (INT8).
- **Model dosyaları:** `model/` (`model/model.onnx`, `artifacts/`, `param.yaml`). Eğitim betiği `training/egit.sh` derlenen paketi buraya açar.
- **Görev türü:** Görüntü sınıflandırma. Tahta perspektif düzeltilip 64 kareye bölünür ve her kare ayrı sınıflandırılır: `bos`, `beyaz_piyon`, `beyaz_at`, `beyaz_fil`, `beyaz_kale`, `beyaz_vezir`, `beyaz_sah` ve aynıları siyah için. Kesit, karenin çevresinde yarım kare bağlamla alınır (taşın tepesi komşu kareye taşabilir).
- **Başarım metriği ve gerekçesi:** `kare_dogrulugu`, yani 13 sınıfta kare doğruluğu. Tahtanın okunması tamamen kare okumalarına dayandığı için uygulama başarısını en doğrudan bu belirler. Boş kareler çok olduğundan makro F1 ve sınıf başına doğruluk da raporlanır. Test setindeki tam tahtalar için `tahta_tam_dogruluk` (64 karenin hepsi doğru) hesaplanır. Uygulamada hamle, `python-chess` ile yalnızca geçerli hamleler arasından okumaya en uygun olan seçilerek bulunur. Böylece tek tük yanlış okunan kareler yanlış hamleye yol açmaz (benzetimde her karede 3 kare yanlış okunsa da hamlelerin %98'i doğru bulundu).
- **Eğitim verisi:**
  1. **Ön eğitim: chesscog sentetik veri seti** (Wölflein & Arandjelović, 2021; [DOI 10.17605/OSF.IO/XF3KA](https://doi.org/10.17605/OSF.IO/XF3KA), CC BY 4.0). Yaklaşık 4.900 adet 3B render içerir, her görüntüde FEN ve tahtanın 4 köşesi vardır. `training/chesscog_hazirla.py` köşeleri sıralar ve hangi köşenin a8 olduğunu taş kutularından bulur. Ardından tahtayı düzeltip 64 kareyi kendiliğinden etiketler. Boş karelerin yalnızca %25'i tutulur.
  2. **Kendi verimiz (O1 kamerasıyla):** `training/topla.py` ile "rehberli oyun" yöntemi kullanılır. Ekran rastgele (alma ağırlıklı) bir hamle gösterir, hamle tahtada yapılıp fotoğraf çekilir. Pozisyonun FEN'i bilindiği için 64 kare elle etiketleme olmadan etiketlenir.
- **Test verisi:** `test-seti/`. Tamamı O1 kamerasıyla, eğitim verisinden **ayrı bir oturumda** ve farklı ışıkta çekilir (`topla.py --bolum test`). Biçim: sınıflandırma (`siniflar.txt` + `goruntuler/<sinif>/*.jpg`). `training/test_seti_hazirla.py` en fazla 500 kesit seçer: birkaç tahtanın 64 karesinin tamamı, kalanı sınıf dengeli. Dosya adı `<oturum-no>_<kare>.jpg` biçimindedir.
- **Eğitim süreci:** Ubuntu 22.04 bilgisayarda, TI Edge AI Model Maker (`edgeai-tensorlab`, CPU, PyTorch 2.4) ile yapılır. ImageNet ön eğitimli MobileNetV2-lite üzerinde önce chesscog kesitleriyle, sonra kendi verimizle eklenerek eğitilir. Ayarlar `training/config.yaml` dosyasında (15 epok, batch 64, lr 0.005, giriş 144→128 crop). Sınıf başına en fazla 3.000 örnek alınır. Tüm akış: `training/egit.sh`.
- **Hızlandırıcıya derleme:** Model Maker'ın derleme aşaması (edgeai-benchmark + TIDL tools 11.0, AM67A) kullanılır. INT8 nicemleme ve kalibrasyon eğitim kesitleriyle yapılır. Çıktı onnxruntime için TIDL artefaktlarıdır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Sınıflandırıcının tüm katmanları (konvolüsyonlar, BN birleşik, ReLU6, ortalama havuzlama, tam bağlı katman) `TIDLExecutionProvider` ile C7x/MMA'da çalışır. CPU'da şunlar kalır: kamera okuma, perspektif düzeltme ve kare kesme (OpenCV), ön işleme (yeniden boyutlandırma), softmax, hamle tespiti (`python-chess`) ve Stockfish. Derleme sonrası katman dağılımı `model/artifacts/` altındaki `allowedNode.txt` ve `runtimes_visualization.svg` dosyalarındadır.
- **Hazır model kullanıldıysa:** ImageNet ön eğitimli MobileNetV2-lite ağırlıkları (TI Edge AI Model Maker / edgeai-tensorlab, BSD-3-Clause). Model bu çalışmada 13 sınıf için yeniden eğitilmiştir.

## Sonuçlar

`olcum/calistir.py` ile `test-seti/` üzerinde ölçülen sonuçlar kart geldikten sonra buraya yazılacak. `degerlendir.sh` aynı modeli hem TIDL'de hem CPU'da çalıştırıp karşılaştırmayı `ek_metrikler` içine yazar.

| | Değer |
|---|---|
| kare_dogrulugu | |
| makro F1 | |
| tahta_tam_dogruluk | |
| FPS (kare kesiti) | |
| Gecikme ortalama / p95 (ms, kesit başına) | |
| Tahta başına gecikme (64 kesit, ms) | |
| CPU ile hızlanma | |

## Demo videosu

Video çekildikten sonra eklenecek.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

Yaklaşım (köşe tespiti, kare sınıflandırma, yeni takıma az örnekle uyarlama) chesscog çalışmasından esinlenmiştir. Kod bu çalışma için sıfırdan yazılmıştır. Özgün katkılar şunlardır: AM67A hızlandırıcısına uyarlama, rehberli oyunla otomatik etiketleme, geçerli hamle kısıtlı okuma ve oyun/antrenör uygulaması.

## Kullanılan yapay zekâ araçları

Claude (Anthropic) ve Claude Code; kodun yazılmasında, geliştirme ortamının kurulumunda ve dokümantasyonda kullanıldı.

## Takım ve lisans

- **Takım:** gambit-edge (bireysel katılım)
- **Takım Kaptanı:** [Mustafasaidsulak](https://github.com/Mustafasaidsulak)
- **Üyeler:** [Mustafasaidsulak](https://github.com/Mustafasaidsulak)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - chesscog sentetik veri seti, Wölflein & Arandjelović (2021), [OSF](https://doi.org/10.17605/OSF.IO/XF3KA), CC BY 4.0 (yalnızca eğitimde kullanıldı, repoda yok)
  - TI Edge AI Model Maker / edgeai-tensorlab ve MobileNetV2-lite ön eğitimli ağırlıkları, BSD-3-Clause
  - [python-chess](https://github.com/niklasf/python-chess), GPL-3.0
  - [Stockfish](https://stockfishchess.org), GPL-3.0 (apt paketi, ayrı süreç olarak UCI ile kullanılır)
  - OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime (MIT)
