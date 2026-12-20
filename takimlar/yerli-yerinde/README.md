# Yerli Yerinde

Yerli Yerinde, 12 gözlü bir montaj kitini tek bir doğru örnekle karşılaştırarak **eksik, fazla ve yanlış parçaları** işaretler. Parça sayısı doğru olsa bile yerleri karışan iki ya da üç parçayı ayırır ve operatöre adım adım düzeltme önerisi verir.

> **60 saniyelik prova** · [Kurulumdan](#kurulum-ve-çalıştırma) sonra `takimlar/yerli-yerinde` klasörüne girin. Windows üzerinde [Yerli-Yerinde-Baslat.cmd](Yerli-Yerinde-Baslat.cmd) dosyasını, Linux veya macOS üzerinde `python3 baslat.py` komutunu çalıştırın. Sentetik prova kamera izni istemeden açılır.
> 1. **İkili yer değişimi (eşit parça sayısı)** · **Yer Değişimi** senaryosunu seçin. Parça sayısı referansla aynı olduğu hâlde iki yanlış göz işaretlenir. **Yer Değiştir** aracıyla A2 ve B3 gözlerine dokunun. Model değişen kareyi yeniden işler ve `KİT TAMAM` kararını verir.
> 2. **Üçlü karışıklık** · **Doğru** senaryosuna geçip **Yer Değiştir** aracıyla önce A1 ve A2, ardından A2 ve A3 gözlerini değiştirin. Ekrandaki iki öneriyi sırayla uygulayın. Model her adımda yeni görüntüyü yeniden değerlendirir. [330 düzenin sınanması ve sınırlar](docs/DONGU.md)

![Karışık prova senaryosunda A2 eksik, B3 yanlış ve C2 fazla](docs/prova.png)

## Problem ve kullanım senaryosu

Parça sayısı tutsa da yanlış göze konulan bir bileşen, montaj sırasında duraklamaya veya yeniden paketlemeye yol açar. Atölyede doğru kiti hazırlayan operatör tek bir referans alır. Sonraki kitlerde model her gözü bu referansla karşılaştırır. Yeni bir kit düzeni için yeniden eğitim gerekmez.

Amaç, paket kapanmadan operatöre anlaşılır ve doğrudan uygulanabilir bir düzeltme sunmaktır. Canlı uygulamada kamera kareleri yalnızca bellekte tutulur ve diske yazılmaz. Doğrudan USB kamera modunda internet gerekmez. Tüm çıkarım, üretim görüntülerini dışarı göndermeden hedef kart üzerinde çalışacak biçimde tasarlandı.

## Donanım düzeneği

- **Hedef kart** · T3 Gemstone O1 (TI AM67A / J722S, 4× ARM Cortex-A53, 4 GB RAM, Dual C7x+MMA 4 TOPS).
- **Hizalama altlığı** · Dört köşesinde `DICT_4X4_50` ArUco işaretleri (`7, 13, 27, 41`) ve 55 mm aralıklı 12 göz bulunan A4 yatay altlık ([docs/altlik.pdf](docs/altlik.pdf)).
- **Girdi seçenekleri** ([src/app.py](src/app.py), [docs/CANLI.md](docs/CANLI.md))
  1. **Doğrudan kart USB kamerası (`cv2.VideoCapture`)** · O1 USB portuna bağlı standart UVC kamera, yalnızca kullanıcı başlattığında açılır.
  2. **Yerel tarayıcı kamerası (`getUserMedia`)** · Yalnızca yerel `127.0.0.1` sunucusuna bellek içi JPEG kare gönderir. Uzaktan O1 erişiminde SSH port yönlendirmesiyle tüm hizalama ve çıkarım O1 üzerinde çalışır.
  3. **Etkileşimli sentetik prova (`model/prova/`)** · Kamera izni istemeden 6 sentetik senaryo (`ok`, `missing`, `extra`, `swap`, `wrong`, `mixed`) ve hücre düzenleme ile gerçek motoru sınar.

Fiziksel T3 Gemstone O1 üzerinde 288 çiftlik çevrimdışı CPU, TIDL ve yerel resmî betik ölçümleri tamamlanmıştır (`faba859` 3 tur, `bcefdda` tek tur ve nihai donanım doğrulamalı `00ba6f1` sürümü; [docs/olcum-o1/ozet.json](docs/olcum-o1/ozet.json)). `bcefdda` sürümünde yerel `127.0.0.1` SSH tüneliyle canlı O1 `TIDL EP` bağlantısında basılı mat A4 altlık ve gerçek parçalarla kesintisiz `76,8 sn` demo kaydı alınmıştır ([Demo videosu](#demo-videosu)); bağımsız sayısal saha doğruluk ölçümü ayrıca yapılmamıştır ve uzaktan tünel videosunun organizasyon kabulü beklenmektedir. Gerçek kamera saha adımları [docs/SAHA.md](docs/SAHA.md), O1 kurulumu ve kart ölçümleri [docs/O1.md](docs/O1.md) dosyasındadır.

## Kurulum ve çalıştırma

**Bilgisayarda prova** için Python 3.10–3.12 önerilir. Ortamda NumPy ve ArUco destekli OpenCV varsa başlatıcı doğrudan çalışır. Temiz bir Windows kurulumu için `takimlar/yerli-yerinde` klasöründe aşağıdaki komutları çalıştırın.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Yerli-Yerinde-Baslat.cmd
```

Linux veya macOS üzerinde aynı klasörde bir sanal ortam oluşturun.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 baslat.py
```

**O1 üzerinde** önce [kart hazırlığını](docs/O1.md) tamamlayın. Referans ortam T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai 11.0` (`arm-tidl-j722s`, `t3-onnxruntime`, `/opt/t3-edgeai-env`) paketleridir. Referans imajda `ensurepip` bulunmadığı için sanal ortamı resmî ölçüm betiği gibi `--without-pip` ile oluşturun. Aşağıdaki komutları `takimlar/yerli-yerinde` klasöründe çalıştırın. Kartta sunucu açıkken ölçüm yapacaksanız önce Ctrl+C ile sunucuyu durdurun.

```bash
# Kurulum (O1 üzerinde sistem t3-onnxruntime paketini koruyarak)
source /opt/t3-edgeai-env
python3 -m venv --system-site-packages --without-pip "$HOME/.venvs/yerli-yerinde"
source "$HOME/.venvs/yerli-yerinde/bin/activate"
python3 -m pip install -r requirements.txt

# Kartı ve TIDL motorunu tek sentetik çiftle sınayın
python3 src/o1_hazir.py

# Yerel kontrol istasyonunu çalıştırma (127.0.0.1:8080, stdlib HTTP)
python3 src/app.py --host 127.0.0.1 --port 8080 --backend auto

# Ctrl+C ile istasyonu durdurun, ardından depo kökünden resmî ölçümü başlatın
deactivate
cd ../..
python3 olcum/kontrol.py --takim yerli-yerinde
sudo python3 olcum/calistir.py --takim yerli-yerinde
```

Kart kontrolünde hata alırsanız [çıkış kodları tablosuna](docs/O1.md#tek-komutla-ilk-kontrol) bakın. Uygulama `auto` modunda CPU ile de açılır. TIDL doğrulaması için `o1_hazir.py` komutunun başarıyla tamamlanması ve kartın teyit edilmesi gerekir.

[Canlı kullanım ve SSH tüneli](docs/CANLI.md) · [O1 kurulumu ve ölçüm](docs/O1.md) · [Tek komutlu O1 kanıt aracı](src/kart_olc.py) · [Teslim hazırlıkları](docs/TESLIM.md)

## Model

- **Mimari** · Sıfırdan eğitilmiş kompakt tam evrişimli (fully convolutional) gömme ağı ([training/train.py](training/train.py)). Üç adet `stride=2` evrişim bloğu (`3→16`, `16→24`, `24→32`, `3×3`), üç adet `stride=1` blok (`32→48` `3×3`, `48→64` `1×1`, `64→80` `1×1`, her birinde `BatchNorm2d + ReLU`), ardından üç ardışık `AvgPool2d(2, 2)` ve `Conv2d(80→32, 1×1)` yer alır. Toplam **35.936 parametre** içerir. Sabit girdi `rgb` (`float32`, `[0..1]`, 1 − beyaz dengeli RGB, NCHW `1×3×192×256`), sabit çıktı `slots` (`float32`, `1×32×3×4`) biçimindedir. Kanal 0 doluluk lojitini, kanallar 1..31 CPU tarafında birim uzunluğa getirilen parça vektörünü taşır. Dinamik şekil ve özel operatör yoktur.
- **Model biçimi** · Statik ONNX (`opset 12`). İlk dışa aktarımda PyTorch ve OpenCV arasındaki en büyük mutlak fark `5,72e-6` oldu. 8×8 ortalama havuzlama, aynı ağırlıklarla ardışık üç 2×2 adıma ayrıldı ve 288 çiftteki tüm kararlar korundu. TIDL 11.0 (AM67A / J722S) derlemesi [training/compile_tidl.py](training/compile_tidl.py) ile yapılır.
- **Model dosyaları** · [model/yerli-yerinde.onnx](model/yerli-yerinde.onnx) (~144 KB) ve eğitim özeti [model/yerli-yerinde.json](model/yerli-yerinde.json) doğrudan repoda yer alır.
- **Görev türü** · 12 gözlü tek örnekli (one-shot) görsel değişim ve parça doğrulama (`ok`, `missing`, `extra`, `wrong` sınıfları ile bire-bir eşleşmelerde yer değişimi ve taşıma önerisi). Karar eşiği `0,20` değeriyle [src/core.py](src/core.py) içindedir.
- **Başarım metriği ve gerekçesi** · **Hata makro F1** (`missing`, `extra`, `wrong` sınıflarının makro F1 ortalaması, [src/evaluate.py](src/evaluate.py)). Bir kitteki gözlerin çoğu normalde `ok` olduğundan salt doğruluk (accuracy) yanıltıcıdır. Hata makro F1 eksik, fazla ve yanlış parçaların kaçırılmamasını ve yanlış alarm üretilmemesini dengeli biçimde ölçer. Ek olarak sınıf bazlı F1, 12/12 tam eşleşme (`tam_eslesme`), kaçan kit, yanlış alarm, çizim/fotoğraf alt kırılımları ve piksel taban çizgisi (`piksel_makro_f1`) raporlanır.
- **Eğitim verisi** · Dış eğitim fotoğrafı kullanılmamıştır. Yalnızca [training/shapes.py](training/shapes.py) içindeki prosedürel `specimen(seed, side=64)` üreticisiyle `0..5999` tohum aralığında 6.000 sentetik parça silüeti, %20 boş göz, döndürme, kayma, yapay gölge, bulanıklık, aydınlatma gradyanı ve sensör gürültüsü artırmalarıyla oluşturulmuştur.
- **Test verisi** · [test-seti/](test-seti/) klasöründe toplam **288 örnek** (yan yana iki 4:3 görüntü, referans + kontrol çifti ve 12 gözlü `0..3` etiket vektörü) bulunur.
  - `192` çizim çiftini (`k000..k191`) eğitimden ayrı bir çizim programı olan [training/bench.py](training/bench.py) üretir. Test bölümünün parça kimlikleri ve rastgelelik tohumları ayrıdır. Benzer geometriler eğitimde de bulunabilir.
  - `96` fotoğraf parçalarından oluşturulan yapay kit çifti (`p000..p095`, `training/photo_pairs.py`) CC0 lisanslı `Gray3` gerçek bileşen fotoğraflarından (`1734` adet, SHA256 doğrulamalı), doğrulama bölümünden ayrı kaynak dosyalarla oluşturulmuştur.
  - Fotoğraf test ve doğrulama kaynakları piksel özetiyle ayrılır. İlk eşik denemesinde bulunan sekiz yinelenen kare ve düzeltilmiş doğrulama sonuçları [deney kaydında](docs/DENEY.md#kaynak-görüntüsü-denetimi) açıklanmıştır.
- **Eğitim süreci** · [training/train.py](training/train.py) ile `PyTorch 2.11.0+cu128` (`cuda`), `3600` adım, `boards_per_view=10` (120 göz/görünüm), `AdamW` + `OneCycleLR`, kontrastif (InfoNCE / kosinüs) + doluluk BCE kaybı, tohum `2026`, toplam süre `50,53` saniye ([model/yerli-yerinde.json](model/yerli-yerinde.json)).
- **AM67A derlemesi** · [INT16 çalışma dosyaları](model/artifacts/) pakete dahildir. TI 11.0 araçları ağın 16 ONNX düğümünü tek C7x alt grafiğine atadı. Kalibrasyonda 50 prosedürel tahta kullanıldı. [Derleme seçenekleri ve sınırlar](docs/TIDL.md)
- **İş bölümü** · Ağ TIDL yolunda C7x için derlenmiştir. ArUco hizalama, beyaz dengesi ve düzeltme kararları CPU üzerinde çalışır. `--backend auto` paket dosyaları ile `TIDLExecutionProvider` birlikte varsa TIDL seçer, yoksa OpenCV CPU kullanır. Kartta hızlandırıcıyı doğrulamak için `--backend tidl` seçin, bu yol hatada durur.
- **Hazır model kullanıldıysa** · Hazır veya ön-eğitimli ağırlık kullanılmamıştır. Model bu yarışma için sıfırdan eğitilmiştir.

## Sonuçlar

Aşağıdaki ölçümler hem bilgisayar CPU / TI SDK 11.0 AM67A INT16 host emülasyonu hem de fiziksel **T3 Gemstone O1** kartı (`Linux/aarch64`, `J722S`, `Ubuntu 22.04.5 LTS`, `t3-gem-o1-edgeai 11.0-3`, `arm-tidl-j722s 11.0.0-2`, `t3-onnxruntime 1.15.0-3`) üzerindeki doğrulamaları içerir ([docs/olcum-o1/ozet.json](docs/olcum-o1/ozet.json)). Her ölçüm grubu, çalıştırıldığı kaynak commit (`faba859`, `bcefdda` veya `00ba6f1`) ile ayrı etiketlenmiştir; yalnızca `README.md` güncellemesi içeren sonraki belge commit'i üzerinde ayrıca yeni donanım ölçümü koşulmamıştır. Bağımsız sayısal saha ölçümü ([docs/SAHA.md](docs/SAHA.md)) ayrıca alınmamıştır.

| Sınama | Kapsam | Hata makro F1 | 12/12 tam eşleşme | Kaçan kit | Yanlış alarm |
|---|---|---:|---:|---:|---:|
| Ana test seti (PC CPU ve fiziksel O1 CPU / TIDL / yerel resmî) | 288 çift (3.456 göz) | %99,29 | 282 / 288 | 3 / 216 | 0 / 72 |
| Aynı 288 çiftte piksel farkı taban çizgisi | 288 çift (3.456 göz) | %73,31 | — | — | — |
| Zor sentetik ayrık set ([ayri-test.json](docs/olcum-pc/ayri-test.json)) | 120 çift (yarı çözünürlük, sert gölge, JPEG) | %98,04 | 113 / 120 | 2 / 90 | 3 / 30 |
| Kör sentetik kamera sınaması (CPU ve TIDL INT16 emülasyon) | 240 çift (720p/1080p, 8 yeni nesne) | %99,92 | 239 / 240 | 0 / 160 | 0 / 80 |

### Fiziksel T3 Gemstone O1 ölçümü (3 seri tur, aynı 288 çift / 3.456 göz, `faba859`)

| Koşu (aynı 288 sabit çift × 3 seri tur) | Motor | Hata makro F1 | 12/12 tam | Ort. süre medyan (aralık) | p95 medyan (aralık) | Çift/sn medyan (aralık) |
|---|---|---:|---:|---:|---:|---:|
| `src/kart_olc.py` (O1 CPU) | `OpenCV CPU` | %99,29 | 282 / 288 | `83,75` ms (`83,11–85,27`) | `84,82` ms (`84,37–89,42`) | `11,94` (`11,73–12,03`) |
| `src/kart_olc.py` (O1 TIDL, 16/16 INT16) | `TIDL EP` | %99,29 | 282 / 288 | **`55,63` ms** (`55,52–56,31`) | **`56,22` ms** (`56,09–57,17`) | **`17,98`** (`17,76–18,01`) |
| Yerel `olcum/calistir.py` (`internetsiz`, `basarili`) | `TIDL EP` | %99,29 | 282 / 288 | `55,69` ms (`55,67–56,12`) | `56,37` ms (`56,33–59,05`) | `17,96` (`17,82–17,96`) |

**Hız, eşitlik ve ölçüm kapsamı** · Fiziksel O1 üzerinde `TIDL EP`, aynı karttaki `OpenCV CPU` yoluna göre medyan **`1,51×`** hızlanma (`1,49×–1,51×`; `83,75 → 55,63` ms) sağladı. Yerel kartta internetsiz çalıştırılan `olcum/calistir.py` üç turda da `basarili` döndü (kurulum medyan `10,49` sn [`10,44–14,41`], çalıştırma medyan `35,87` sn [`35,87–36,11`]). Tüm 3 turda `O1 CPU`, `O1 TIDL`, yerel `olcum/calistir.py` ve PC kaydı arasında `tests/sonuc_kontrolu.py --birebir` ile **`0 / 3.456` göz farkı** doğrulandı. Turlar aynı 288 sabit çift üzerinde **seri (ardışık)** koşulmuştur (`3×288` ayrı veri seti değildir); turlar arasında zorunlu soğuma aralığı, sıcaklık veya güç kaydı alınmamıştır. `olcum/calistir.py` sonuçları `faba859` temiz sürümünde yerel kartta bizim çalıştırdığımız doğrulama koşularıdır ve **jüri kararı değildir**. Bilgisayar tarafında kaydedilen Windows x86-64 OpenCV 5.0 CPU `evaluate.py` koşusu ([sonuc.json](docs/olcum-pc/sonuc.json), `encode(ref) + encode(now) + classify()`, `compare()` hariç: ort. `17,36` ms, p95 `22,21` ms, `57,59` çift/sn) ile [EYLEM.md](docs/EYLEM.md) içindeki ayrı PC CPU `compare()` ek yükü ölçümü (`7,711 → 7,751` ms) birbirinden bağımsız PC koşularıdır ve fiziksel O1 hızını temsil etmez. TI SDK 11.0 INT16 host emülasyonu da 240 çiftlik kör sentetik kamera sınamasında (`0 / 2.880` göz farkı, `0 / 240` eylem farkı) OpenCV CPU ile birebir eşleşti. [Altı derleme seçeneği ve ölçüm ortamı](docs/TIDL.md) · [Kör sentetik kamera raporu](docs/kor-kamera/RAPOR.md)

**Güncel `bcefdda` fiziksel O1 tek tur (288 çift) ve `240+24` kör sentetik kamera doğrulaması** · Güncel temiz `bcefdda` sürümü üzerinde fiziksel O1'de iki ek bağımsız kanıt toplandı ([BCEFDDA-OZET.md](docs/olcum-o1/BCEFDDA-OZET.md)):
- **Ana 288 çift (`bcefdda`, tek tur, [bcefdda-tek-tur.json](docs/olcum-o1/bcefdda-tek-tur.json))** · PC, O1 CPU, O1 TIDL, yerel internetsiz `olcum/calistir.py` (`unshare --net`, `basarili`, jüri kararı değildir) ve `faba859` arasında **`0 / 3.456` göz farkı**, **Hata makro F1 `%99,29` (`0,992908`)**, `282 / 288` tam eşleşme; hız: O1 CPU `85,42` ms (`p95 90,74`), O1 `TIDL EP` **`55,59` ms** (`p95 56,05`, **`1,54×`**), yerel resmî `56,34` ms (`p95 57,01`, kurulum `10,49` sn, çalıştırma `36,02` sn).
- **Kör `240+24` sentetik kamera (`bcefdda`, gerçek O1 `TIDL EP` & `OpenCV CPU`, [kor-kamera-o1.json](docs/olcum-o1/kor-kamera-o1.json))** · Dondurulmuş [kor_kamera_sinama.py](training/kor_kamera_sinama.py) (`b0f2cff9`) değiştirilmeden [o1_kor_kamera_kos.py](training/o1_kor_kamera_kos.py) (`6286268f`) ile yürütüldü (`protokol_sha256: 44a99c8a3e08...`). Ana 288 `%99,29` skoruyla birleştirilmeyen ayrı metrikler: **`240 / 240` hizalama kabulü**, **`239 / 240` 12/12 tam eşleşme** (`2879 / 2880` göz, tek kaçan `k188_uclu_degisim` C3), **Hata makro F1 `0,999234` (`%99,92`)**, `0 / 160` kaçan kit, `0 / 80` yanlış alarm, **`0 / 266` yanlış tekil öneri** (`eylem-v2`) ve **`24 / 24` olumsuz kontrol reddi** (`6/6` kayıp köşe işareti). Aynı O1 kartında CPU ve TIDL birebir aynı JPEG özetinde (`bdd7f861dbe8...`) **`0 / 2.880` göz** ve **`0 / 240` eylem farkı** verdi (maks mesafe farkı `0,00063`); ARM JPEG özeti x86 Linux `bb6cb3533b74...` özetinden küçük warp/libjpeg yuvarlamasıyla ayrılırken x86 kararlarıyla `0 / 2.880` göz eşitliği korundu. Süre ayrımı: yalnızca `encode(ref)+encode(now)+compare()` CPU `107,05` → TIDL **`80,91` ms** (`1,32×`), `core.align` örnek ort. `720p 88,92` / `1080p 117,78` ms, sentetik kare üretimi dahil toplam duvar saati `1968,0` sn'dir. Sentetik A4 kamera fiziksel kamera/video yerine geçmez.

**Nihai donanım doğrulamalı `00ba6f1` fiziksel O1 ölçümü (288 çift / 3.456 göz)** · Yetkisiz Linux `aarch64` `/dev/mem` ön kontrolü (`src/tidl.py`, `src/core.py`) sonrasında `00ba6f19b6cae57fb92860506ea0d5ec873bcbed` (`00ba6f1`) sürümü üzerinde fiziksel T3 Gemstone O1'de son çevrimdışı doğrulama tamamlandı (yalnızca `README.md` güncelleyen sonraki belge commit'i üzerinde yeni donanım koşusu yapılmamıştır):
- **Yetkili (`sudo`) yerel `olcum/calistir.py` (`TIDL EP`, internetsiz)** · `durum: basarili`, `commit: 00ba6f19b6cae57fb92860506ea0d5ec873bcbed`, `commit_disi_degisiklik: false`, **Hata makro F1 `%99,29` (`0,992908`)**, `282 / 288` tam eşleşme, `3 / 216` kaçan kit, `0 / 72` yanlış alarm, ortalama **`55,62` ms**, `p95` **`56,35` ms**, **`17,98` çift/sn** (kurulum `10,49` sn, çalıştırma `35,92` sn; yerel kart doğrulamasıdır, jüri kararı değildir).
- **Yetkili (`sudo`) `src/kart_olc.py` ve birebir eşitlik** · O1 `OpenCV CPU` `84,79` ms (`p95 90,34`, `11,79` çift/sn) vs O1 `TIDL EP` `56,24` ms (`p95 59,82`, `17,78` çift/sn, **`1,51×`** hızlanma). `tests/sonuc_kontrolu.py --birebir` ile O1 CPU, O1 TIDL, yerel resmî koşu ve PC referansı arasında **`0 / 3.456` göz farkı** doğrulandı.
- **Yetkisiz ve yetkili O1 kontrolleri** · Yetkisiz O1 kullanıcısında `/dev/mem` ön kontrolü (`guard=False`, `--backend auto` → `OpenCV CPU`, `o1_hazir.py` çıkış kodu `4`) ve `61 / 61` birim testi (`86,50` sn) geçti; yetkili `o1_hazir.py` `12 / 12` `TIDL EP` ile `0` döndürdü.

**Gerçek O1 sentetik tünel akış provası (fiziksel kamera değil)** · Fiziksel O1 üzerinde çalışan `TIDL EP` canlı sunucusu, yerel `127.0.0.1` SSH tüneli üzerinden yalnızca sentetik tarayıcı tuvaliyle (kamera ve mikrofon izni olmadan) 3'er bağımsız ardışık turda sınandı ([tunel-sentetik.json](docs/olcum-o1/tunel-sentetik.json)). İlk `faba859` sürümü 2. ve 3. turlarda yeni sekmede önceki oturum referansını devraldığı için `9/9, 8/9, 8/9` verdi; sekme bazlı oturum izolasyonuyla (`ref_only`) `3×9/9` ve kaba-ince ArUco hizalama + `HTTP/1.1` canlı akış iyileştirmesiyle (`ref_ve_hiz`) yine `3×9/9` elde edildi. `ref_ve_hiz` sürümünde O1 `align p50` ortancası `129,78 → 83,94` ms (`83,70–84,05`, `1,55×`), sunucu toplamı `173,91 → 128,40` ms, ağ dahil HTTP RTT ortancası `405,44` ms (`389,10–420,36`) ve ağ dahil takas kararı ortancası `2,36` sn (`2,13–2,76`) ölçüldü (`stale_ok = 0`, `non_200 = 0`; `failed = 1/1/1` yalnızca durdurma/kesinti sırasındaki kasıtlı `AbortController` iptalidir). Bu prova fiziksel kamera çekimi veya resmî kesintisiz demo videosu değildir; sekme `client_id` ayrımı yalnızca yanlışlıkla eski referans kullanımını önleyen oturum temizliğidir, erişim kontrolü sınırı değildir.

**Tek örnek eşleşmesi ve üretim varyantı sınırı** · Model bir sınıf sınıflandırıcısı değil, tek-örnekli görsel eşleştiricidir; her gözü referanstaki birebir aynı parçanın görünümüyle karşılaştırarak eşit parça sayılı dizilimlerde yer değiştiren parçaları yakalar (`66/66` ikili takas/taşıma). Buna karşılık aynı parça sınıfından farklı kasa, renk veya boyutta üretim varyantlarını tek referansla "sağlam" kabul etmek kapsam dışındadır: [72 çiftlik `farkli_kare` ek deneyinde](docs/DENEY.md#aynı-sınıftan-farklı-parçalar) (`F1 = %72,95`) sağlam sayılan 18 kitin tamamı (`18 / 18`) uyarı almıştır. Operatöre yanlış `KİT TAMAM` vermemek için eşik gevşetilmez; farklı üretim varyantı için ayrı referans alınmalıdır.

**Hata analizi** · Ana 288 çiftteki 6 göz hatasının tamamı yanlış parçanın kabul edilmesiydi. 3 kitte tek hata buydu, kalan 3 kit başka hataları sayesinde uyarı aldı. 240 çiftlik kör kamera sınamasında 24 olumsuz kontrol karesinin tamamı (`24 / 24`) reddedildi.

[Fiziksel O1 ölçüm özeti (`faba859`)](docs/olcum-o1/ozet.json) · [O1 `bcefdda` özeti](docs/olcum-o1/BCEFDDA-OZET.md) · [O1 `bcefdda` 288 tek tur](docs/olcum-o1/bcefdda-tek-tur.json) · [O1 `240+24` kör kamera](docs/olcum-o1/kor-kamera-o1.json) · [O1 sentetik tünel provası](docs/olcum-o1/tunel-sentetik.json) · [PC ölçüm dosyası](docs/olcum-pc/sonuc.json) · [Her örneğin tahmini](docs/olcum-pc/ayrinti.json) · [İki koşuyu doğrulama](docs/O1.md#iki-çalıştırma-arasındaki-farkı-bulma) · [Doğrudan eylem eşleştirme](docs/EYLEM.md) · [Veri ayrımı, deneyi tekrarlama ve sınırlar](docs/DENEY.md) · [Kör sentetik kamera raporu](docs/kor-kamera/RAPOR.md)

## Demo videosu

- **YouTube bağlantısı:** https://youtu.be/yNjL7rJrSYM (liste dışı/oturumsuz erişilebilir, `76,8` saniye, `2304×1440`, kesintisiz ve kurgusuz tek çekim, sessiz ölçüm kaydı)
- **Çekim sürümü ve ortamı:** `bcefdda` sürümünde fiziksel T3 Gemstone O1 kartı üzerinde `TIDL EP` çıkarım motoru (`40,9–52,7` ms) çalışırken yerel `127.0.0.1` SSH tüneli üzerinden PC tarayıcı kamerası, basılı A4 altlık ve gerçek parçalarla alınmıştır.
- **Gösterilen akış ve dürüst not:** Kayıtta referans alımı (`12/12 KİT TAMAM`), tek adımda parça taşıma (`C4 → B4`), el girişinde `İşaret Kaybı — Karar Temizlendi`, tek adımda takas (`A4 ↔ B4`) ve `12/12 KİT TAMAM` kapanışı görülür. `00:51` anında `B3` metal para gözünde kısa süreli geçici bir yanlış uyarısı oluşup `00:53` civarında kendiliğinden düzelmiştir. Uzaktan SSH tüneli videosunun ön eleme kabulü için organizatör teyidi beklenmektedir ([saha protokolü](docs/SAHA.md), [teslim notları](docs/TESLIM.md)).

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir. Prosedürel tek-örnekli gömme ağı eğitimi, 12 gözlü A4 ArUco hizalama altlığı, çevrimdışı yerel tarayıcı kontrol istasyonu (`127.0.0.1` stdlib HTTP), hareket, işaret kaybı ve akış kesintisinde karar temizleme mekanizması ile TI SDK 11.0 (AM67A / J722S) TIDL derlemesi bu yarışma kapsamında sıfırdan oluşturulmuştur.

## Kullanılan yapay zekâ araçları

Kod geliştirme, mimari inceleme, doğrulama testleri ve Türkçe belgelendirme süreçlerinde yapay zekâ kodlama asistanları (Codex ve Antigravity CLI) kullanılmıştır.

## Takım ve lisans

- **KYS takım adı** · `Şebnus` (tek kişilik bireysel katılım; başvuru formu zorunlu takım seçimi nedeniyle tek üyeli takım açılmıştır)
- **Proje adı ve klasörü** · `Yerli Yerinde` (`takimlar/yerli-yerinde`)
- **Katılımcı bilgileri** · Başvuru formunda bildirilmiştir (şartname md. 8 gereği repoda kişisel bilgi yer almaz).
- **Lisans** · Bu repodaki çalışmalar referans repodaki MIT lisans koşullarına tabidir. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler**
  - `numpy` (BSD-3-Clause)
  - [OpenCV](https://github.com/opencv/opencv/blob/4.x/LICENSE) (Apache-2.0) ve [opencv-python-headless paketleme betikleri](https://github.com/opencv/opencv-python#licensing) (MIT)
  - `PyTorch` — yalnızca eğitim ortamı (BSD-3-Clause)
  - [ReportLab](https://pypi.org/project/reportlab/4.4.9/) (BSD) ve [DejaVu Sans](https://dejavu-fonts.github.io/License.html) (Bitstream Vera lisansı ve kamu malı DejaVu katkıları) yalnızca [altlık üretiminde](training/mat.py) kullanılır. Hazır PDF için bunları kurmak gerekmez.
  - [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) (MIT) ve [TI Edge AI SDK](https://www.ti.com/tool/PROCESSOR-SDK-AM67A) bileşenleri O1 referans ortamından gelir. TI paketleri kendi lisans koşullarına tabidir ve bu dizinde dağıtılmaz.
  - [Electronics Parts Dataset, Gray3](https://github.com/praneelchand10/Electronics-Parts-Dataset) · CC0 1.0. Fotoğraf bileşimlerinin kaynak verisidir. Temel ağın eğitiminde kullanılmadı.
