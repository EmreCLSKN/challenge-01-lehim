# gambit-edge: Gerçek tahtayı kamerayla okuyan internetsiz satranç rakibi

Sıradan bir satranç tahtasının üstüne bir kamera konur ve T3-GEM-O1 kartına bağlanır. Kart tahtayı okur, yaptığınız hamleyi anlar ve Stockfish ile karşılık verir. Bilgisayarın hamlesi küçük OLED ekranda ve web sayfasında gösterilir; hamleyi tahtada siz yaparsınız. İnternet, bilgisayar ya da özel bir tahta gerekmez.

![Akış](docs/akis.png)

## Problem ve kullanım senaryosu

Sensörlü "akıllı tahtalar" pahalıdır ve kendi taşlarını ister. Telefon uygulamaları ise oyuncuyu ekrana bağlar ve görüntüyü çoğu zaman buluta gönderir. Bu projede evdeki ya da kulüpteki tahta olduğu gibi kullanılır. Gereken tek ek donanım, bir kamera ve O1 kartıdır.

- **Bilgisayara karşı oyun:** Hamlenizi tahtada yaparsınız. Kart hamleyi okur, Stockfish düşünür ve cevabını ekrana yazar. Siz bu hamleyi tahtaya uygularsınız, kart da doğru uygulandığını kontrol eder.
- **Kayıt:** Oynanan hamleler sırayla tutulur ve web sayfasında listelenir.

**Neden kartta?** Kulüp salonu ya da sınıfta internet her zaman olmaz. Kamerayı buluta açmak da istenmez, çünkü görüntüye oyuncuların elleri ve çevre de girer. Bir hamleyi fark etmek için 64 karenin saniyede birkaç kez ayrı ayrı sınıflandırılması gerekir. Bu iş kartın hızlandırıcısına (C7x/MMA) verilir. Böylece cihaz tek başına, düşük güçle çalışır.

## Donanım düzeneği

| Parça | Ayrıntı |
|---|---|
| Kart | T3 Gemstone O1 (TI AM67A) |
| Kamera | Hikrobot MV-CU020-90UC (2048×1200, renkli, USB3 Vision). Tahtanın tam üstüne sabitlenir. UVC olmadığı için görüntü açık kaynak Aravis kütüphanesiyle alınır. |
| Ekran | 0,96" SSD1306 OLED (128×64, SPI). Üst şerit sarı, alt bölüm mavi. İsteğe bağlıdır; aynı bilgiler web sayfasında da görünür. |
| Tahta ve taşlar | Açık mavi / koyu yeşil rulo turnuva tahtası, plastik Staunton takımı |

OLED bağlantısı (40 pinli başlık): VCC → 1, GND → 6, DIN → 19, CLK → 23, CS → 24, DC → 22, RES → 13.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + `t3-gem-o1-edgeai` 11.0. Kurulumdan sonra her şey internetsiz çalışır.

**Değerlendirme (jüri):** ek paket gerekmez. `requirements.txt` ve `apt.txt` bu yüzden boştur.

```bash
sudo python3 olcum/calistir.py --takim gambit-edge
```

**Oyun (demo):** oyun için kartta bir kez Stockfish, python-chess ve kamera kütüphanesi kurulur:

```bash
sudo apt install stockfish=14.1-1 aravis-tools gir1.2-aravis-0.8
sudo pip install chess==1.11.2
```

Paneli elle başlatmak için:

```bash
sudo su
source /opt/t3-edgeai-env        # TIDL'in görünmesi için gerekli; "sudo python3" ortamı siler
cd takimlar/gambit-edge
python3 src/panel.py             # web sayfası: http://<kart-adresi>:8080
```

Kart açılınca kendiliğinden başlaması için:

```bash
sudo cp src/gambit-panel.service /etc/systemd/system/
sudo systemctl enable --now gambit-panel
```

Jüri ölçümünü aynı kartta çalıştırmadan önce servis `sudo systemctl stop gambit-panel` ile durdurulmalıdır, çünkü ikisi aynı anda kamerayı ve hızlandırıcıyı kullanamaz.

**Oyun akışı:**

1. Kamera ilk kez kurulduğunda web sayfasında tahtanın dört köşesine (a8, h8, h1, a1) tıklanır.
2. Taşlar başlangıç dizilişine dizilir. Tahta tanınınca oyun kendiliğinden başlar; beyazla siz oynarsınız.
3. Hamlenizi yaparsınız. Ekranda "DÜŞÜNÜYOR" yazar ve bir çember döner.
4. Bilgisayarın hamlesi taş ikonu ve Türkçe notasyonla gösterilir (ör. **Af3#**). Altında sizin son hamleniz yazar.
5. Hamleyi tahtada yaptığınızda yeşil tik çıkar ve sıra size geçer. Yeni oyun için taşlar yeniden dizilir.

Notasyon Türkçedir: Ş (şah), V (vezir), K (kale), F (fil), A (at).

Bir hamle, tahtayla tam olarak uyuşmadan kabul edilmez. Bilgisayarın hamlesi beklenirken de yalnızca o hamle kabul edilir. Böylece tahtaya giren el ya da yarım kalan bir taş yanlış hamle olarak okunmaz.

**Gösterim senaryosu:** Kısa bir demo için bilgisayar siyahla oynarken önce bilinen bir açılış tuzağını (Blackburne Shilling gambiti) dener. Beyaz bu yoldan giderse 7. hamlede mat olur. Beyaz başka bir hamle yaparsa oyuna Stockfish en yüksek seviyede devam eder. Her iki durumda da hamleler kameradan, kartta okunur.

## Model

- **Mimari:** MobileNetV2-lite (TI Edge AI Model Maker, `mobilenet_v2_lite`). Giriş 128×128 RGB kare kesiti, çıkış 13 sınıf.
- **Model biçimi:** ONNX + TIDL artefaktları (INT8). Dosyalar `model/` altındadır.
- **Görev türü:** Görüntü sınıflandırma. Tahta perspektif düzeltmesiyle düzleştirilir ve 64 kareye bölünür. Her kare `bos` ya da 12 taş sınıfından birine (6 beyaz, 6 siyah) atanır. Uzun taşların tepesi komşu kareye taşabildiği için kesit, karenin çevresinde biraz pay bırakılarak alınır.
- **Başarım metriği ve gerekçesi:** `kare_dogrulugu`, yani doğru okunan karelerin oranı. Tahtayı okumak tamamen tek tek kare okumalarına dayandığı için başarıyı en doğrudan bu ölçü gösterir. Karelerin çoğu boş olduğundan makro F1 ve `tahta_tam_dogruluk` (64 karenin hepsinin doğru olması) da raporlanır.
- **Eğitim verisi:** Üç kaynaktan gelir.
  1. **chesscog sentetik veri seti** ([DOI 10.17605/OSF.IO/XF3KA](https://doi.org/10.17605/OSF.IO/XF3KA), CC BY 4.0). Yaklaşık 4.900 adet 3B render; bunlardan ~141.000 kare kendiliğinden kesildi.
  2. **Telefonla çekilen 121 fotoğraf** (7.744 kare). Bilinen pozisyonlar sırayla tahtaya dizildi ve her biri fotoğraflandı. Etiketler pozisyondan geldiği için hiçbir kare elle etiketlenmedi.
  3. **O1'e bağlı kamerayla çekilen 21 fotoğraf** (1.344 kare). Web panelindeki rehberli toplama sayfası her adımda birkaç taşın nereye konacağını gösterir ve tahta beklenen duruma gelince fotoğrafı kendisi çeker.
- **Test verisi:** `test-seti/` (sınıflandırma biçimi, 500 kesit). Eğitimde hiç kullanılmayan telefon fotoğraflarından seçildi. Bu şimdilik geçici bir test setidir: final teslimine kadar O1 kamerasıyla, ayrı bir oturumda ve farklı ışıkta çekilecek bir setle değiştirilecektir.
- **Eğitim süreci:** Bilgisayarda (yalnız CPU), Edge AI Model Maker ile üç adımda yapıldı. Her adım bir öncekinin ağırlıklarından devam eder ve sentetik verinin bir kısmını korur:

  | Adım | Veri | Modelin görmediği gerçek karelerde doğruluk |
  |---|---|---|
  | 1. Sentetik eğitim (12 epok) | sentetik | telefon: %88,0 |
  | 2. Telefon ince ayarı (8 epok) | sentetik + telefon | telefon: **%99,8**; O1 kamerası: %82,3 |
  | 3. O1 kamerası ince ayarı (8 epok) | sentetik + telefon + O1 kamerası | O1 kamerası: **%100** (192/192); telefon: %99,7 |

  Yalnız sentetik veriyle eğitilen model dolu ve boş kareyi neredeyse kusursuz ayırıyordu, ama taş türlerini karıştırıyordu. En çok zorlandığı yer koyu karelerdeki taşlardı. Gerçek fotoğraflarla yapılan ince ayar bu karışıklığı giderdi. Tüm akış `training/egit.sh` ile yeniden üretilebilir.

  ![İnce ayar öncesi ve sonrası](docs/once-sonra.png)

- **Hızlandırıcıya derleme:** Model Maker'ın derleme aşaması kullanıldı (TIDL tools 11.0, AM67A, C7x firmware `11_00_00_00`). INT8 kalibrasyonu eğitim kesitleriyle yapıldı. `subgraph_0_tidl_net.bin` sürüm işareti `0x20250429` olarak doğrulandı; bu değer kartın firmware'iyle uyumludur.
- **Hızlandırıcıda / CPU'da çalışan kısım:** ONNX grafiğinin **103 düğümünün 103'ü** tek bir TIDL alt grafiğinde, C7x/MMA üzerinde çalışır (`model/artifacts/allowedNode.txt`). CPU'da kalanlar: kamera okuma, perspektif düzeltme ve kare kesme (OpenCV), softmax, hamle tespiti (python-chess), Stockfish, web sayfası ve OLED.
- **Hazır model kullanıldıysa:** Satranç için hazır bir model kullanılmadı. Başlangıç noktası olarak yalnızca ImageNet ile ön eğitilmiş MobileNetV2-lite ağırlıkları alındı (TI edgeai-tensorlab, BSD-3-Clause).

**Hamle tespiti:** Hamle doğrudan kare okumalarından çıkarılmaz. Önceki pozisyondan yapılabilecek bütün geçerli hamleler üretilir. Her hamlenin sonunda oluşacak tahta, modelin kare olasılıklarıyla puanlanır. Puanda önce karenin boş ya da dolu olduğuna, sonra taşın rengine, en son türüne bakılır. Böylece tek bir karenin yanlış okunması yanlış hamleye yol açmaz. 121 adımlık telefon dizisindeki 119 hamlenin hepsi doğru bulundu.

![Ham fotoğraf ve düzeltilmiş, otomatik etiketlenmiş tahta](docs/foto-ve-izgara.jpg)

## Sonuçlar

O1 kartında, referans ortamda ve internetsiz olarak `sudo python3 olcum/calistir.py --takim gambit-edge` ile ölçüldü. Ölçümde geçici test seti (500 kesit) ve 2. adımın modeli kullanıldı:

| | O1, TIDL (C7x/MMA) | O1, yalnız CPU |
|---|---|---|
| kare_dogrulugu | **0,996** | 0,994 |
| FPS (kare kesiti) | **163,7** | 10,8 |
| Gecikme ortalama / p95 (ms, kesit başına) | 4,89 / 6,47 | 92,4 |
| TIDL / CPU hızlanması | **18,9×** | 1× |

INT8'e geçişte doğruluk kaybı yok denecek kadar azdır. Canlı oyunda 64 kare, kamera okuma ve perspektif düzeltme dahil yaklaşık 0,4 saniyede okunur. Bir hamle art arda iki okumada aynı görülünce kabul edilir.

## Demo videosu

YouTube (liste dışı): *bağlantı eklenecek*

Videoda kart, kamera ve OLED aynı karededir. Oyun kesintisiz oynanır; her hamle kameradan, kartta okunur.

## Bu yarışmadaki katkı

Proje bu yarışma için sıfırdan geliştirildi. Yaklaşım (tahta köşeleri → kare sınıflandırma → yeni bir takıma az örnekle uyarlama) chesscog çalışmasından (Wölflein & Arandjelović, 2021) esinlenmiştir; kodun tamamı bu çalışmada yazıldı.

- Kare sınıflandırıcının üç adımda eğitilmesi ve AM67A için INT8 TIDL'e derlenmesi
- Elle etiket girmeden veri toplama: telefon için otomatik çekim sayfası, O1 kamerası için rehberli toplama
- Geçerli hamlelerle sınırlı, katmanlı puanlamaya dayanan hamle tespiti
- Kartta tek başına çalışan oyun: web paneli, OLED ekran, kendiliğinden başlayan servis

## Kullanılan yapay zekâ araçları

Bu projede **Claude** (Anthropic) ve **Claude Code** yoğun olarak kullanıldı. Kodun büyük bölümü, eğitim ortamının ve kartın kurulumu, deneylerin yürütülmesi, OLED arayüzü ve bu README dahil belgeler bu araçlarla hazırlandı. Fikir ve kararlar, donanım düzeneği, fotoğraf çekimleri, oyun testleri ve sonuçların denetimi takıma aittir.

## Takım ve lisans

- **Takım:** gambit-edge (bireysel katılım)
- **Takım Kaptanı:** [Mustafasaidsulak](https://github.com/Mustafasaidsulak)
- **Üyeler:** [Mustafasaidsulak](https://github.com/Mustafasaidsulak)
- **Danışman:** yok
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - chesscog sentetik veri seti, Wölflein & Arandjelović (2021), [OSF](https://doi.org/10.17605/OSF.IO/XF3KA), CC BY 4.0. Yalnızca eğitimde kullanıldı, repoda yok.
  - TI Edge AI Model Maker / edgeai-tensorlab ve MobileNetV2-lite ImageNet ağırlıkları, BSD-3-Clause
  - [python-chess](https://github.com/niklasf/python-chess), GPL-3.0 (yalnız demo; ayrı kurulur)
  - [Stockfish](https://stockfishchess.org), GPL-3.0 (yalnız demo; apt paketi, ayrı süreç olarak UCI ile kullanılır)
  - Aravis (LGPL-2.1, kamera), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), ONNX Runtime (MIT)
  - Web panelindeki taş görselleri (`src/taslar/`): RhosGFX taş seti, [lichess](https://github.com/lichess-org/lila/tree/master/public/piece/rhosgfx) deposundan, CC0 1.0
  - OLED'deki taş ikonları bu proje için çizildi. Yazılar sistemde kurulu DejaVu Sans yazı tipiyle basılır (serbest lisans).
