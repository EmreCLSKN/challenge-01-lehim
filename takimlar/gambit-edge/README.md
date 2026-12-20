# gambit-edge: Kamerayla tahtayı okuyan internetsiz satranç oyuncusu ve antrenörü

Sıradan bir satranç tahtası, tepeden bakan tek bir kamera ve T3-GEM-O1 kartıyla "akıllı tahtaya" dönüştürülür. Tahtanın 64 karesi kartın hızlandırıcısında okunur, yapılan hamle kurallar çerçevesinde bulunur ve Stockfish karşılık verir. İnternet bağlantısı gerekmez, görüntü kartın dışına çıkmaz.

![Akış](docs/akis.png)

> **Kısaca:** Kare sınıflandırıcı bu proje için iki aşamada eğitildi. Önce yaklaşık 4.900 sentetik tahta görüntüsünden kesilen karelerle eğitim yapıldı. Ardından gerçek bir tahtada **tek tek çekilen 121 fotoğrafla** (7.744 kare) ince ayar yapıldı. Modelin hiç görmediği gerçek karelerde doğruluk ince ayarla **%88,0'dan %99,8'e** çıktı. Model AM67A için INT8 TIDL'e derlendi. 103 katmanın tamamı tek bir alt grafikte hızlandırıcıya yerleşti.

## Problem ve kullanım senaryosu

Satranç kulüplerinde ve okullarda oynanan oyunların kaydı çoğunlukla elle tutulur, kimi zaman hiç tutulmaz. Sensörlü "akıllı tahtalar" bu işi görür, ancak pahalıdır ve kendi taş takımlarını ister. Telefon uygulamaları ise oyuncuyu ekrana bağlar ve görüntüyü çoğu zaman buluta gönderir. Bu projede, ortamda zaten bulunan tahta ve takımın olduğu gibi kullanılması hedeflendi. Bunun için yalnızca bir kamera ve O1 kartı gerekir.

Üç kullanım biçimi düşünüldü:

- **Bilgisayara karşı oyun:** Oyuncu hamlesini tahtada yapar. Kart hamleyi okur, Stockfish'in cevabı ekranda okla gösterilir ve cevap oyuncu tarafından tahtaya uygulanır.
- **Antrenör:** İki kişi oynarken her hamle değerlendirilir. Ciddi bir hata yapıldığında daha iyi hamle gösterilir.
- **Kayıt:** Oyun kendiliğinden PGN olarak kaydedilir. Kulüp maçlarında ve derslerde bu kayıt sonradan incelenebilir.

**Neden uçta?** Kulüp salonu ya da sınıf gibi yerlerde internet her zaman bulunmaz. Kameranın görüş alanına oyuncuların elleri ve çevre de girer, bu yüzden görüntünün buluta gönderilmesi gizlilik açısından da istenmez. Bir hamlenin fark edilmesi için saniyede birkaç kez 64 karenin ayrı ayrı sınıflandırılması gerekir. Bu yük kartın C7x/MMA hızlandırıcısına verilir, kurallar ve oyun motoru CPU'da çalışır. Böylece cihaz tek başına, düşük güçle ve gecikmesiz çalışabilir.

## Donanım düzeneği

- **Kart:** T3 Gemstone O1 (TI AM67A)
- **Kamera:** Hikrobot MV-CU020-90UC (2048×1200, renkli, USB3 Vision), karta USB 3 ile bağlanır ve tahtanın tam üstüne sabitlenir. Kamera UVC değildir; görüntü açık kaynak Aravis kütüphanesi (`aravis-tools`, `gir1.2-aravis-0.8`) ile alınır. Ham Bayer görüntü OpenCV ile renkliye çevrilir.
- **Tahta ve takım:** Açık mavi ve koyu yeşil kareli rulo turnuva tahtası, plastik Staunton takımı
- **Ekran:** HDMI ekran ya da kartın yayınladığı web sayfası. Mod seçimi ve kalibrasyon için klavye kullanılır.

Eğitim verisi toplanırken telefon tahtanın üstüne, masa kenarına dayanarak yerleştirildi. Çekim sırasında telefonun biraz kayabileceği öngörüldü. Bu yüzden her fotoğraf boş tahta fotoğrafına göre yeniden hizalandı (aşağıda anlatılıyor).

<p align="center"><img src="docs/bos-tahta.jpg" alt="Veri toplama düzeneğinden boş tahta görüntüsü" width="340"></p>

*O1 ve kameranın yer aldığı düzenek fotoğrafı, kart kurulduktan sonra eklenecek.*

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışmalıdır.

```bash
# Kurulum
# Değerlendirme (degerlendir.sh) referans ortamın dışında hiçbir paket istemez;
# requirements.txt ve apt.txt bu yüzden boştur, model dosyaları model/ altındadır.
# Canlı demo için yalnızca kartta, internet varken bir kez:
sudo apt install stockfish=14.1-1
pip install chess==1.11.2

# Uygulamayı çalıştırma (internetsiz)
# TIDL'in görünmesi için root'a "sudo su" ile geçilmeli; "sudo python3" ortam değişkenlerini siler
sudo su
source /opt/t3-edgeai-env
cd takimlar/gambit-edge
python3 src/kalibre.py --kamera 0                 # kamera sabitlendikten sonra bir kez: köşeler a8, h8, h1, a1
python3 src/canli.py --kamera 0 --mod oyna --renk beyaz --tam-ekran
python3 src/canli.py --kamera 0 --mod antrenor
python3 src/canli.py --kamera 0 --mod kayit

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim gambit-edge
```

Canlı uygulamada `u` son hamleyi geri alır, `n` yeni oyun başlatır, `q` çıkar. Modelin hangi birimde çalıştığı (TIDL ya da CPU) ve tahta başına süre ekranın durum satırında gösterilir. `TIDLExecutionProvider` bulunamazsa model CPU'da çalıştırılır ve bu durum uyarı olarak yazdırılır.

## Model

- **Mimari:** MobileNetV2-lite (TI Edge AI Model Maker, `mobilenet_v2_lite`). Giriş 128×128 RGB kare kesiti, çıkış 13 sınıf.
- **Model biçimi:** ONNX + TIDL artefaktları (INT8).
- **Model dosyaları:** `model/` (`model/model/model.onnx`, `model/artifacts/`, `model/param.yaml`). Paket `training/egit.sh` tarafından derlenip buraya açılır.
- **Görev türü:** Görüntü sınıflandırma. Tahta görüntüsü perspektif düzeltmesiyle kare biçimine getirilir ve 64 kareye bölünür. Her kare şu sınıflardan birine atanır: `bos`, `beyaz_piyon`, `beyaz_at`, `beyaz_fil`, `beyaz_kale`, `beyaz_vezir`, `beyaz_sah` ve siyah için aynı altısı. Uzun taşların tepesi komşu kareye taşabildiğinden kesit, karenin çevresinde yarım kare pay bırakılarak alınır.
- **Başarım metriği ve gerekçesi:** `kare_dogrulugu`, yani 13 sınıfta doğru okunan karelerin oranı. Tahtanın okunması tamamen tek tek kare okumalarına dayandığı için uygulamanın başarısını en doğrudan bu ölçü belirler. Gerçek oyunda karelerin çoğu boştur, bu yüzden yalnız doğruluğa bakmak yanıltıcı olabilir. Bunu dengelemek için makro F1 ve sınıf başına doğruluk da raporlanır. Test setindeki tam tahtalar için ayrıca `tahta_tam_dogruluk` (64 karenin hepsinin doğru okunması) hesaplanır.
- **Eğitim verisi:** İki kaynaktan oluşur, ayrıntıları aşağıda verilmiştir.
  1. **chesscog sentetik veri seti** (Wölflein & Arandjelović, 2021; [DOI 10.17605/OSF.IO/XF3KA](https://doi.org/10.17605/OSF.IO/XF3KA), CC BY 4.0). Yaklaşık 4.900 adet 3B render içerir, her birinde FEN ve tahtanın 4 köşesi bulunur. Bu görüntülerden yaklaşık 141.000 eğitim karesi kendiliğinden kesildi (`training/chesscog_hazirla.py`).
  2. **Gerçek tahtada tek tek çekilen fotoğraflar.** 121 bilinen pozisyon sırayla tahtaya dizildi ve her biri ayrı ayrı fotoğraflandı. Böylece 7.744 kare, elle tek bir etiket girilmeden etiketlendi.
- **Test verisi:** `test-seti/`. Biçim sınıflandırmadır (`siniflar.txt` + `goruntuler/<sinif>/*.jpg`). `training/test_seti_hazirla.py` en fazla 500 kesit seçer: birkaç tahtanın 64 karesinin tamamı alınır, kalan kesitler sınıflar dengelenerek seçilir. Dosya adı `<fotoğraf>_<kare>.jpg` biçimindedir. **Bu teslimdeki test seti geçicidir:** eğitimde hiç kullanılmayan 15 telefon fotoğrafından (her 8. adım: 8, 16, …, 120) seçilen 500 kesittir. Final teslimine kadar O1'e bağlı kamerayla, eğitim verisinden ayrı bir oturumda ve farklı ışıkta çekilen bir test setiyle değiştirilecektir.
- **Eğitim süreci:** Ubuntu 22.04 bilgisayarda, TI Edge AI Model Maker (`edgeai-tensorlab`, PyTorch 2.4, yalnızca CPU) ile iki aşamada yapıldı. Önce sentetik karelerle eğitim yapıldı (12 epok, yaklaşık 2 saat). Ardından bu ağırlıklardan devam edilerek gerçek fotoğraflarla ince ayar yapıldı (8 epok, yaklaşık 30 dakika). Ayrıntılar aşağıdadır. Tüm akış `training/egit.sh` ile yeniden üretilebilir.
- **Hızlandırıcıya derleme:** Model Maker'ın derleme aşaması kullanıldı (edgeai-benchmark + TIDL tools 11.0, AM67A, C7x firmware 11_00_00_00). INT8 nicemleme için kalibrasyon eğitim kesitleriyle yapıldı. Derlenen `subgraph_0_tidl_net.bin` dosyasının sürüm işareti `0x20250429` olarak doğrulandı; bu değer kartın firmware'iyle uyumludur.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafiğindeki **103 düğümün 103'ü** tek bir TIDL alt grafiğinde, C7x/MMA üzerinde çalışır: 52 konvolüsyon, 35 ReLU, 11 toplama, ortalama havuzlama, tam bağlı katman ve giriş dönüşümü (`model/artifacts/allowedNode.txt`, `runtimes_visualization.svg`). CPU'da şunlar kalır: kamera okuma, perspektif düzeltme ve kare kesme (OpenCV), kesitlerin yeniden boyutlandırılması, softmax, hamle tespiti (`python-chess`) ve Stockfish.
- **Hazır model kullanıldıysa:** Satranç için hazır bir model kullanılmadı. Eğitimin başlangıç noktası olarak yalnızca ImageNet ile ön eğitilmiş MobileNetV2-lite ağırlıkları alındı (TI Edge AI Model Maker / edgeai-tensorlab, BSD-3-Clause). 13 sınıflı sınıflandırıcı bu çalışmada eğitildi.

### Veri: gerçek tahtada tek tek çekilen fotoğraflar

Sentetik veri iyi bir başlangıç sağladı, ancak gerçek tahtada yetersiz kaldı (aşağıdaki "önce" sonuçlarına bakın). Bu yüzden gerçek bir tahtadan veri toplanmasına karar verildi. Kareler tek tek elle etiketlenmedi; bunun yerine çekilecek pozisyonlar önceden belirlendi:

1. Boş tahtadan başlayan **121 adımlık bir dizi** hazırlandı (`training/telefon_dizisi.json`). Dizide önce taşlar tek tek dizilir, ardından alma hamleleri ve şahlar içeren gerçekçi bir oyun oynanır. Her adımın FEN'i bellidir. Her taş türünün hem açık hem koyu karelerde yer almasına dikkat edildi.
2. Çekim için küçük bir web sayfası yazıldı (`training/cekim/`). Sayfa telefonda açılır, sıradaki hamleyi büyük bir tahta çiziminde gösterir ve geri sayım bitince fotoğrafı kendisi çeker. Fotoğraf arka planda bilgisayara gönderilirken bir sonraki pozisyon hemen ekrana gelir. Böylece telefon elle tutulmadan, adım başına yaklaşık 2 saniyede 121 fotoğraf çekildi.
3. `training/telefon_hazirla.py` boş tahta fotoğrafında tahtanın 4 köşesini kendiliğinden bulur. Telefon çekim sırasında az da olsa kayabildiği için diğer her fotoğraf ORB öznitelikleriyle boş tahtaya hizalanır. Ardından tahta düzeltilir, 64 kare kesilir ve FEN'den gelen etiketle kaydedilir. Hiçbir fotoğrafta hizalama uyarısı çıkmadı, ızgaralar ayrıca adım adım gözle denetlendi.

![Ham fotoğraf ve düzeltilmiş, otomatik etiketlenmiş tahta](docs/foto-ve-izgara.jpg)

*Solda 40. adımın ham fotoğrafı, sağda düzeltilmiş tahta. Kırmızı ızgara kesim sınırlarını, yeşil harfler FEN'den kendiliğinden gelen etiketleri gösterir.*

![Her sınıftan gerçek kare kesitleri](docs/kesitler.jpg)

*Gerçek fotoğraflardan kesilen kareler. Kesit karenin çevresinde pay bırakılarak alındığı için komşu taşlar da kısmen görünür; modelin ortadaki kareye bakması bu sayede öğrenilir.*

Değerlendirmenin güvenilir olması için her 8. adım (8, 16, …, 120) eğitimden tamamen ayrıldı. Bu 15 fotoğraf açılış, oyun ortası ve oyun sonundan gelir ve 960 kare içerir (210'u taşlı). Kalan 106 fotoğraf (6.784 kare) eğitimde kullanıldı.

### Eğitim ve ince ayar

Eğitim iki aşamada yapıldı. İki aşamada da aynı mimari ve aynı derleme zinciri kullanıldı:

| | 1. aşama: eğitim | 2. aşama: ince ayar |
|---|---|---|
| Başlangıç ağırlıkları | ImageNet (MobileNetV2-lite) | 1. aşamanın sonucu |
| Veri | chesscog sentetik kareleri, sınıf başına en fazla 1.500 | sentetik (sınıf başına en fazla 400) + gerçek fotoğraflar |
| Epok başına örnek | ~19.500 | ~7.200 |
| Epok / öğrenme oranı | 12 / 0,005 | 8 / 0,001 |
| Süre (12 çekirdekli CPU) | ~2 saat | ~30 dakika |

Ortak ayarlar şunlardır: batch 64; giriş 144 piksele büyütülüp 128 piksel kırpılır; rastgele kırpma alanı en az %50; TrivialAugment (ışık, renk, küçük dönmeler). İnce ayarda sentetik verinin bir kısmı bilerek tutuldu. Amaç, model gerçek tahtaya uyarlanırken farklı takımlardan öğrendiklerinin unutulmamasıydı. Öğrenme oranı da aynı nedenle beşte birine düşürüldü.

![Eğitim eğrisi](docs/egitim-egrisi.png)

*Doğrulama doğruluğu. 1. aşamada doğrulama sentetik karelerle, 2. aşamada sentetik ve ayrılmış gerçek karelerin karışımıyla yapıldı. Bu yüzden iki eğri doğrudan karşılaştırılmamalıdır.*

Asıl kazanç, modelin hiç görmediği 15 gerçek fotoğrafta görüldü. Yalnız sentetik veriyle eğitilen model bir karenin dolu mu boş mu olduğunu neredeyse kusursuz ayırıyordu, ama taş türünü sık karıştırıyordu. Örneğin beyaz şah siyah şah, siyah at da fil ya da kale sanılıyordu. En çok zorlanılan yer koyu karelerdeki taşlardı. İnce ayardan sonra bu karışıklıkların hepsi giderildi:

![İnce ayar öncesi ve sonrası](docs/once-sonra.png)

| Ayrılmış gerçek kareler (960) | Yalnız sentetik | İnce ayar sonrası |
|---|---|---|
| Siyah taş, koyu kare (54) | %38,9 | **%100** |
| Siyah taş, açık kare (68) | %67,6 | **%100** |
| Beyaz taş, koyu kare (43) | %27,9 | **%100** |
| Beyaz taş, açık kare (45) | %40,0 | **%100** |
| Boş kare (750) | %99,7 | %99,7 |
| **Tümü** | **%88,0** | **%99,8** |

Kalan tek hata, iki boş karenin siyah piyon olarak okunmasıdır.

### Hamle tespiti

Tek bir karenin yanlış okunmasının yanlış hamleye yol açmaması için hamle doğrudan kare okumalarından çıkarılmaz. Önceki pozisyondan yapılabilecek bütün geçerli hamleler `python-chess` ile üretilir. Her aday hamle için oluşacak tahta, modelin 64 kare için verdiği olasılıklarla puanlanır ve en uygun aday seçilir. Puan katmanlıdır. Önce karenin boş ya da dolu olduğuna, doluysa taşın rengine, en son taşın türüne bakılır; tür en düşük ağırlığı alır. Böylece model bir taşın türünden emin olamasa bile hamleyi büyük ölçüde boşalan ve dolan kareler belirler. Hiçbir aday "hamle yapılmadı" durumundan yeterince iyi değilse hamle kabul edilmez ve bir sonraki görüntü beklenir. Bu durum, örneğin el hâlâ tahtanın üstündeyken ortaya çıkar.

121 adımlık gerçek dizideki 119 hamlenin hepsi doğru bulundu. Modelin görmediği 15 adımda da sonuç 15/15 oldu. Yalnız sentetik veriyle eğitilen model bile taş türlerini karıştırmasına rağmen bu yöntemle 119 hamlenin 119'unu buldu.

## Sonuçlar

Aşağıdaki O1 sonuçları referans ortamda (Minimal v2026.1 + `t3-gem-o1-edgeai` 11.0) `sudo python3 olcum/calistir.py --takim gambit-edge` ile, internetsiz ölçüldü. `degerlendir.sh` aynı modeli hem TIDL'de hem CPU'da çalıştırır ve karşılaştırmayı `ek_metrikler` içine yazar.

| | O1, TIDL (C7x/MMA) | O1, yalnız CPU | Ön ölçüm (bilgisayar CPU'su) |
|---|---|---|---|
| kare_dogrulugu | **0,996** | 0,994 | 0,998 |
| makro F1 | 0,968 | | 0,999 |
| tahta_tam_dogruluk | 3/4 tahta | | 3/4 tahta |
| FPS (kare kesiti) | **163,7** | 10,8 | 787 (float) |
| Gecikme ortalama / p95 (ms, kesit başına) | 4,89 / 6,47 | 92,4 / – | 1,17 / 1,77 |
| Tahta başına gecikme (64 kesit, ms) | 313 | ~5.900 | 75 |
| TIDL / CPU hızlanması | **18,9×** | 1× | |

Üç sütunda da aynı 500 kesit kullanıldı: ayrılmış 15 gerçek fotoğraftan `test_seti_hazirla.py` ile seçildi (4 tam tahta dahil). Bu kesitler eğitimde kullanılmadı. Ancak eğitim verisiyle aynı tahta, takım, ışık ve telefon kamerasından geldikleri için asıl test setinden daha kolay sayılmalıdır. O1'de INT8 TIDL ile doğruluk kaybı yok denecek kadar azdır (0,996 ve CPU'da 0,994). Makro F1'deki düşüş, test setinde yalnız 2 örneği bulunan beyaz vezir sınıfındaki tek hatadan gelir. Kesitler şimdilik tek tek işlenmektedir; tahta başına süre toplu işlemeyle kısaltılabilir. Final teslimine kadar asıl sınav, O1'e bağlı kamerayla farklı ışıkta çekilecek test seti olacaktır.

## Demo videosu

Video kart üzerinde çekildikten sonra bağlantısı buraya eklenecek.

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir.

Yaklaşım (tahta köşeleri, kare sınıflandırma, yeni bir takıma az örnekle uyarlama) chesscog çalışmasından esinlenmiştir. Kodun tamamı bu çalışma için yazıldı. Yarışma süresinde yapılanlar şunlardır:

- Kare sınıflandırıcının Edge AI Model Maker ile iki aşamada eğitilmesi ve AM67A için INT8 TIDL'e derlenmesi
- Gerçek tahtada bilinen pozisyonlarla, elle etiket girilmeden veri toplanması: otomatik çekim sayfası, köşe bulma ve fotoğraf hizalama
- Geçerli hamlelerle sınırlı, katmanlı puanlamaya dayanan hamle tespiti
- Oyun, antrenör ve kayıt modlarıyla kart üzerinde çalışan uygulama

## Kullanılan yapay zekâ araçları

Claude (Anthropic) ve Claude Code kullanıldı. Kodun yazılmasında, eğitim ortamının kurulmasında, deneylerin yürütülmesinde ve dokümantasyonda yardımcı olarak yararlanıldı. Veri toplama düzeneği, fotoğraf çekimi ve sonuçların denetimi takım tarafından yapıldı.

## Takım ve lisans

- **Takım:** gambit-edge (bireysel katılım)
- **Takım Kaptanı:** [Mustafasaidsulak](https://github.com/Mustafasaidsulak)
- **Üyeler:** [Mustafasaidsulak](https://github.com/Mustafasaidsulak)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - chesscog sentetik veri seti, Wölflein & Arandjelović (2021), [OSF](https://doi.org/10.17605/OSF.IO/XF3KA), CC BY 4.0 (yalnızca eğitimde kullanıldı, repoda yok)
  - TI Edge AI Model Maker / edgeai-tensorlab ve MobileNetV2-lite ImageNet ağırlıkları, BSD-3-Clause
  - [python-chess](https://github.com/niklasf/python-chess), GPL-3.0
  - [Stockfish](https://stockfishchess.org), GPL-3.0 (apt paketi, ayrı süreç olarak UCI ile kullanılır)
  - OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime (MIT)
  - Web panelindeki taş görselleri (`src/taslar/`): RhosGFX taş seti, [lichess](https://github.com/lichess-org/lila/tree/master/public/piece/rhosgfx) deposundan, CC0 1.0
