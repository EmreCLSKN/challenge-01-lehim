# Canlı demo tasarımı (G-06)

Canlı demo, ışık kutusuna konan ambalajı kartta sınıflandırır ve kararı kartın sunduğu yerel
bir web sayfasında gösterir. Kod: `src/canli.py` (kamera ve web), `src/canli_mantik.py`
(karar mantığı). `degerlendir.sh` bu dosyaları kullanmaz.

## Neden web ekranı

- Kartta ekran ve X11 yok; `cv2.imshow` çalışmaz (kontrol listesi K-34).
- Sayfa kartın üzerindeki Python standart kütüphanesi (`http.server`) ile sunulur; ek paket
  ya da internet gerekmez. Sayfa dış kaynak (yazı tipi, betik, CDN) yüklemez.
- Aynı ağdaki ya da kartla doğrudan Ethernet kablosuyla bağlı bir bilgisayarın tarayıcısında
  `http://<kart-ip>:8080` açılır. Flutter Web gibi ayrı bir derleme adımı yoktur.

| Uç nokta | İçerik |
|---|---|
| `/` | Sayfa (teknik pano): kamera görüntüsü, karar, karar adımları, enerji ölçeği, güven çubuğu, çıkarım süresi çizgisi, son kararlar |
| `/akis.mjpg` | MJPEG görüntü akışı (`multipart/x-mixed-replace`) |
| `/durum` | Son durum, JSON: `durum`, `karar`, `alt_bilgi`, `kesin_sinif`, `anlik_sinif`, `anlik_karar`, `enerji`, `esik`, `guven`, `kutu`, `cikarim_yapildi`, `cikarim_ms`, `ort_cikarim_ms`, `p95_cikarim_ms`, `cikarim_sayisi`, `fps`, `saglayici`, `zaman`, `sira`, `sabit_sayac`, `sabit_gerekli`, `oy_sayisi`, `oy_gerekli`, `nesne_no`, `son_cikarim_ms` (son 30 süre), `oturum` (sunucu her açılışta yeni) |
| `POST /referans` | Boş kutunun referans karesini yeniden alır |

### Sayfanın kullanımı

| Öğe | Ne işe yarar |
|---|---|
| Sunum modu (`F` ya da düğme; çıkış `F`/`Esc`) | Tam ekran: görüntü, büyük karar, sınıf, adımlar, enerji ölçeği; altında güven, çıkarım süresi (ort/p95), FPS ve sağlayıcı (K-34: kayıtta ölçümler görünmeli). Video çekimi (G-40) ve jüri için |
| Enerji ölçeği | Enerji skorunun eşiğe göre yeri: eşiğin solu (mavi bölge) "emin", sağı "sınıf dışı olabilir". Nokta eşiği geçince turuncu olur ve o karenin anlık kararı "emin değilim" olur (ekrandaki karar oylamayla değişir). Ölçek eşiğin 2 birim solundan 1 birim sağına uzanır, uçlarda kırpılır |
| Güven çubuğu, çıkarım çizgisi | En yüksek sınıf olasılığı; son 30 çıkarımın süresi (sunucu gönderir, yoklama aralığındaki tepeler de görünür), altında son 100 çıkarımın ortalaması ve p95'i |
| Karar adımları | nesne algılandı → sabitleniyor `2/3` → karar veriliyor `2/3 oy`. "Neden karar gelmedi?" sorusunu yanıtlar |
| Sınıf satırı | Karar varsa sınıf ve güven ("pet · güven %88"); "emin değilim"de en yakın sınıf |
| Referans (`R` ya da düğme) | Kutu boşken basılır; nesne varken basılırsa onay ister (sunum modunda onay penceresi tam ekranı kapatacağı için istek reddedilir). "Kadrajda büyük değişim"de de onay ister ("sahne boş mu?"); sunum modunda ise sormadan alır, çünkü ışık değiştiyse tek çare referanstır. Sonuç 3 sn yazılır |
| Son kararlar (en çok 10) | Her nesneye tek kayıt (sunucunun `nesne_no`'su: kutu boşken nesne gelince artar); nesne kıpırdasa, oy titrese ya da kamera aksasa yeni kayıt açılmaz, aynı nesnenin kararı değişirse kaydı güncellenir. Karar rengiyle çipler: saat, sınıf, kısa karar (güven üzerine gelince). "Kopyala" sekmeyle ayrılmış (TSV) metin verir: saha tablosuna yapıştırılır. `http://<kart-ip>` güvenli bağlam olmadığı için eski kopyalama yöntemine düşer. Liste yalnızca tarayıcıdadır; sayfa yenilenince sıfırlanır |
| Bağlantı noktası (sağ üst) | yeşil canlı · turuncu akış durdu · kırmızı bağlantı yok |
| Tünel modu (adresin sonuna `/?tunel`) | Yavaş bağlantı için: kare gelmeden yenisi istenmez, FPS düşer ama görüntü güncel kalır. Ayrıntı: "SSH tüneliyle izleme" |

## Karar akışı

Proje taslağının istediği iki şey: kamera önünde nesne yokken çıkarım yapılmaz; son karelerin
oylamasıyla karar titremez.

1. **Nesne var mı:** Kare 160×120'ye küçültülür (renkli kalır; blok ortalamasıyla, `INTER_AREA`:
   karanlıkta kamera kazancının gürültüsü `INTER_LINEAR`'a göre ~2 kat bastırılır) ve boş ışık
   kutusunun referans karesiyle karşılaştırılır. Herhangi bir renk kanalındaki farkı `--piksel-esigi`'ni (25) aşan
   piksellerin oranı `--nesne-orani`'nı (%2) aşarsa nesne var sayılır. Ortalama fark yerine oran
   kullanılır: küçük bir teneke de algılanır, kamera gürültüsü nesne sayılmaz. Kare griye
   çevrilmez: zeminle aynı parlaklıktaki renkli bir nesne (ör. koyu zeminde kahverengi cam)
   gri düzeyde kaybolur.
2. **Sabit mi:** Önceki kareye göre değişen piksel oranı `--hareket-orani`'nın (%1) üstündeyse
   nesne oynuyordur (el kadrajda). Çıkarım ancak nesne `--sabit-kare` (3) kare boyunca
   kıpırdamazsa başlar. Bulanık, elli kareler modele girmez.
3. **Çıkarım ve oylama:** Nesne sabitken her karede model çalışır; `karar.karar_ver` (enerji
   eşiği dahil) anlık kararı verir. Son `--pencere` (5) anlık kararın çoğunluğu (en az 3 oy)
   ekranda gösterilir; çoğunluk yoksa "inceleniyor" yazar (nesne oynuyorsa "nesne oynuyor").
4. **Sıfırlama:** Kutu boşalınca ya da nesne oynayınca oylama ve karar sıfırlanır; böylece
   önceki nesnenin oyları yenisine karışmaz.
5. **Nesne kutusu (G-32):** Model tüm kareyi değil, nesnenin bölgesini görür. Kapı, boş kutuya
   göre değişen piksellerden nesnenin kutusunu çıkarır (her eksende en dıştaki %0,5'lik gürültü
   atılır, her yana kutu boyunun %10'u pay eklenir), tam çözünürlüklü kareden bu bölge kesilip
   modele verilir. Karanlıkta tek tük gürültü pikselleri kutuyu tüm kareye yaymasın diye maske
   3×3 artı biçimli aşındırılır. Aşındırmadan sağ çıkan çekirdeğin kırpılmış kutusu içindeki
   kısmı (ana nesne) tohum olur; ona bağlı (8 komşulu) değişen pikseller geri çatılır ve kutu
   bunlardan çıkarılır. Nesneye değmeyen gürültü, damla ya da kırıntı dışarıda kalır; nesnenin
   kalın parçasına bağlı ince kısımlar (saydam şişenin 1 piksellik kenarları) kutuda kalır.
   Aşındırma her şeyi silerse (yalnız gürültü ya da yalnız ince çubuklar) ham maske kullanılır.
   Kalın parçaya değmeyen ince parça ve kalın parçadan 64 pikselden (160×120 ızgarada) uzak ince
   kuyruk kutu dışında kalabilir: geri çatma en çok 64 yineleme yapar, böylece kareyi dolaşan
   ince bir kablo kareyi bekletmez. Süre PC'de (Apple M3) dolu nesnede ~0,15 ms, 1 piksel
   kenarlı şişede ~0,8 ms, kareyi dolaşan kabloda ~0,7 ms; O1'de ölçülmedi. Kutu yayında turuncu çerçeveyle çizilir; jüri modelin neye baktığını görür.
   `--tam-kare` eski davranışa (tüm kare) döner; yalnızca karşılaştırma içindir.
   **Kutu alanı sınırı:** Paysız kutu karenin `--kutu-alan-siniri`'ndan (%85) büyükse model
   çağrılmaz, durum `buyuk_degisim` olur ve sayfa "kadrajda büyük değişim" yazar. Kareyi
   kaplayan değişim nesne değildir: ışık değişimi, gürültü ya da kameraya çok yakın kişidir.
   Sentetik denemede model nesnesiz insan kırpımlarının büyük çoğunluğunda emin bir "mavi
   kutuya" dedi; enerji eşiği bunu yakalamıyor. Işık kutusunda nesne kadrajın ~%40-75'ini
   kaplar (`saha_ve_o1_kurulum.md`): sentetik ölçümde %40/60/75'lik nesne, çapraz yatan şişe
   (0,79) ve büyük oval (0,84) modele gider, tüm karenin ışık değişimi (1,0) gitmez. Sınır
   kişiyi ancak kareyi neredeyse kaplıyorsa yakalar; kişi sorununu çözen düzenektir (aşağıda
   "PC'de deneme"). Çok büyük bir nesne engellenirse sınır artırılır (`1` = kapalı).
6. **Alt bilgi (#37, MET önerisi):** Büyük 3'lü karar değişmez (`src/karar.py`). Altında kısa bir
   yönlendirme yazar: `DOA yoksa: sarı kutu (plastik)`, yeşil kutu (cam), açık gri kutu (metal),
   `Kâğıt / karton geri dönüşümü`. Sınıf, kararın çoğunluk sınıfından gelir; anlık tahminle
   titremez. "Emin değilim"de nesneyi pil sanmayan tarafsız bir uyarı çıkar: *DOA'ya atmayın,
   ikincil kontrole bırakın. Pil ya da elektronikse özel toplama noktasına.* "Emin değilim" sınıf
   içi nesnelerde de çıktığı için (test setinde %31) uyarı nesneyi "sınıf dışı" diye adlandırmaz.

`durum` alanının değerleri: `bos`, `hareketli`, `sabit`, `buyuk_degisim`; açılışta `hazirlaniyor` (ısınma),
kamera aksarken `yeniden_baglaniyor`, video dosyası bitince `bitti`.

Eski iskeletteki hata: çıkarım yalnızca hareket *varken* yapılıyordu; sabit duran nesneye karar
çıkmıyordu. Yeni akışta bunun tersi geçerlidir ve `tests/test_canli_mantik.py` bunu sınar.

## Gerçek modelle (G-32)

`model/model.onnx` (MobileNetV2, Model B) ve `model/esik.json` (`T=0.757`, `esik=-1.0159`) ile
PC'de (CPU) denendi. Bu bölümdeki denemeler Model B ile yapılmıştır. Üretim modeli artık
`Model B v3`'tür (`T=0.782`, `esik=-2.6968`, bkz. README).

**Neden kırpma:** Model sıkı kırpılmış nesne fotoğraflarıyla eğitildi (TrashNet, TACO bbox
kırpımları). Işık kutusunda nesne karenin küçük bir kısmını kaplar. Test setindeki 120 görüntü
açık gri zemine yerleştirilip ölçüldü:

| Modele verilen | Doğruluk | "Emin değilim" |
|---|---|---|
| Özgün test görüntüsü (`degerlendir.sh`) | %72,5 | %33 |
| Tüm kare, nesne karenin ~%35'i | %31,7 | %61 |
| Nesne kutusu (kırpma) | %70,8 | %31 |

Kırpmayla canlı hat, değerlendirme hattıyla aynı kararı verir: 40 görüntüde sınıf uyumu %88,
karar uyumu %90-93 (`tests/test_canli_gercek_model.py`; tüm karede %40-75).

**Başlangıç denetimi:** `canli.py` kamerayı açmadan önce modeli `model_kontrol.hizli_denetim`
ile sınar (giriş `(1,3,224,224)`, çıkış sayısı = `siniflar.txt`). Uyumsuz model döngü ortasında
çökmek yerine açık bir hatayla durur.

**Video denemesi:** Test setinden 4 nesne, ışık kutusu videosunda elle getirilir gibi hareketli,
sonra 3 sn sabit. Akış boş → nesne oynuyor → sabit → karar → boş döngüsünde çalıştı, çıkarım
~5 ms. 4 nesnenin 3'ünde canlı karar değerlendirme kararıyla aynı; metalde sınıf doğru ama
enerji eşiğin hemen üstünde kaldığı için "emin değilim". O denemedeki "~23 FPS" işleme hızı
değildi: video `--dongu` ile sabit 1/30 sn uyku eklenerek oynatılıyordu. Video artık kendi
FPS'inde oynar; 30 FPS'lik 3 sn'lik sentetik video 3,2 sn'de bitti (özet: `ort_fps=29.9`,
`ort_ms=5.3`, CPU).

### Gerçek kamerayla deneme (PC, 16-17 Aralık 2026)

İki ayrı deneme, dizüstü bilgisayarın dahili kamerası, CPU (`CPUExecutionProvider`), ışık
kutusu olmadan oda ışığında:

| Nesne | Karar | Güven | Not |
|---|---|---|---|
| Kâğıt bardak | mavi kutuya (`kagit-karton`) | %91 | enerji -1,29 / eşik -1,0159; çıkarım 13,3 ms; 30,7 FPS |
| Karton | mavi kutuya (`kagit-karton`) | - | doğru |
| Pet şişe | DOA'ya uygun (`pet`) | - | doğru |

MET de PC kamerasıyla `pet`, `cam`, `metal`, `kagit-karton` ve pil/poşet/pipet denedi: akış,
otomatik kırpma ve gecikme (~6,7 ms) akıcı çalıştı (#37). Sınıf bazında karar tablosu o
denemede tutulmadı.

Gözlem: Işık kutusu olmadan, kişi kadrajdayken nesne gösterilince boş referansta kişi olmadığı
için turuncu çerçeve nesneyle birlikte kolu ve gövdeyi de sardı. O denemede model doğru karar
verdi, ama bu sağlamlık kanıtı değildir: sentetik ölçümde kişi referans karesindeyken bile 1-2
piksel kıpırdaması çerçeveyi gövdeye yaydı (nesneyle örtüşme 0,13) ve model nesnesiz insan
kırpımlarına çoğunlukla emin bir "mavi kutuya" dedi. Kareyi neredeyse kaplayan değişim artık
modele verilmez (kutu alanı sınırı), ama çerçevenin kişiyi sarmasını çözen şey düzenektir: kamera
kişiyi görmemeli (aşağıdaki "PC'de deneme"). Işık kutusunda (sabit, boş zemin) çerçeve yalnızca
nesneyi sarar. Videoda ve denemede nesne kutuya bırakılıp el çekilmelidir.

Cam, metal ve sınıf dışı nesnenin ışık kutusunda kendi kameramızla denemesi demo nesneleri
ayrılınca (G-28) yapılacak; sonuçlar bu tabloya eklenecek.

**Bilinen model sınırı:** Değerlendirmede cam sınıfı zayıf (%33; 30 camın 16'sı "pet"). Canlı
demoda da cam şişe sıklıkla "pet → DOA'ya uygun" çıkar; bu modelin sınırıdır, canlı hattın değil.

### Kamerayla canlı deneme listesi (DEMO, ışık kutusunda ~20 dk)

1. Boş kutuyla başlat: `python3 src/canli.py --kamera 0`, tarayıcıda `http://localhost:8080`.
   İlk ~1 sn "hazırlanıyor" yazar (ısınma kareleri); referans ondan sonra alınır.
2. Kutu boşken "kutu boş" yazmalı; çerçeve çizilmemeli.
3. Her sınıftan 2 nesne koy (pet, cam, metal, kağıt-karton) ve bir sınıf dışı nesne (ör. pil,
   kumaş): çerçeve nesneyi sarmalı, karar 1 sn içinde gelmeli. Kararı ve güveni not et.
4. Elle nesneyi oynatırken karar "nesne oynuyor"da kalmalı; el çekilince karar gelmeli.
5. Işık değişirse "Boş kutuyu referans al"; nesne yokken çerçeve çıkıyorsa `--nesne-orani`
   artırılır, küçük nesne algılanmıyorsa azaltılır.

### PC'de deneme (macOS ve Windows)

Dizüstünün önden bakan kamerası O1 düzenini (yukarıdan bakan kamera, boş zemin) temsil etmez.
Kapı, boş sahneye göre değişen her şeyi nesne sayar; kadrajdaki kişi de buna dahildir.

1. Kamera **kişiyi görmemeli**: harici USB kamerayı masaya aşağı baktırın ya da dizüstünü eğin;
   zeminde düz bir karton olsun. Nesneyi kameraya çok yakın tutmayın.
2. Sabit bir lamba kullanın (pencere/tavan ışığı değişmesin). Uygulamayı sahne boşken başlatın;
   ışık değişirse ya da biri kadraja girip çıkarsa sahne boşken `R` ile referans alın.
3. Nesneyi bırakın, eli çekin. "kadrajda büyük değişim" yazıyorsa kişi ya da ışık değişmiştir.
4. Sahne çok karanlıksa (kamera kazancı yükselir, görüntü karıncalanır) ışığı artırın: çok
   gürültüde kapı "nesne oynuyor"da kalabilir.

- **macOS:** `canli.py` kamerayı açınca menü çubuğunda beliren yeşil kamera simgesinden (Video
  menüsü) Portre, Stüdyo Işığı ve Center Stage kapatılır (macOS 14 ve sonrası; macOS 13'te
  Denetim Merkezi → Video Efektleri). Menü yalnız kamera kullanımdayken görünür, ayar o
  uygulamaya (Terminal/Python) aittir. Portre nesneyi bulanıklaştırabilir, Center Stage kadrajı
  kişiye göre kaydırır (tüm kare değişir). Kamera izni: Sistem Ayarları → Gizlilik ve Güvenlik
  → Kamera → Terminal. OpenCV macOS'ta pozlamayı kilitleyemez.
- **Windows:** `.venv\Scripts\python src\canli.py --kamera 0` (kurulum aşağıda), tarayıcıda
  `http://localhost:8080`.
  Ayarlar → Gizlilik ve güvenlik → Kamera'da masaüstü uygulamalarının erişimi açık olmalı.
  Windows Studio Effects (arka plan bulanıklığı, otomatik çerçeveleme, göz teması) Ayarlar →
  Bluetooth ve cihazlar → Kameralar'da kapalı olsun. Kamera çoğunlukla aynı anda tek uygulamaya
  açılır: Teams, Zoom ve Kamera uygulaması kapalı olmalı. Güvenlik duvarı sorarsa yalnızca özel
  ağa izin verin ya da `--host 127.0.0.1` kullanın. Çıktı dosyaya yönlendirilirse Türkçe harfler
  `?` olabilir; demo çökmez. Önceki `canli.py` açık kalmışsa ikincisi "port dolu" der (Windows'ta
  port paylaşımı kapatıldı). Windows'ta henüz çalıştırılmadı, kod düzeyinde denetlendi.
- PC kurulumu, proje klasöründe sanal ortamla (O1'de değil; O1 kurulumu aşağıda). Python
  3.11-3.14 gerekir: onnxruntime'ın Python 3.15 paketi Aralık 2026'da henüz yoktu (biz 3.13 ile denedik).
  - macOS: `python3 -m venv .venv`, `source .venv/bin/activate`,
    `pip install numpy pillow onnxruntime opencv-python`, `python src/canli.py --kamera 0`.
  - Windows: `py -3.13 -m venv .venv`, sonra etkinleştirmeden (PowerShell'in yürütme ilkesi
    `activate` betiğini engelleyebilir) `.venv\Scripts\python -m pip install numpy pillow onnxruntime opencv-python`.
  - `.venv` klasörü commit'lenmez.

## Sahada ayarlanacaklar

- Uygulama **boş kutuyla** başlatılır. Kamera açılışta pozlamayı ayarlarken geçen ısınma
  karelerinden (`--isinma-kare`, kamerada 30, video dosyasında 0) sonraki ilk kare referans
  olur. Işık değişirse sayfadaki "Boş kutuyu referans al" düğmesine basılır.
- Kameranın otomatik pozlaması/beyaz dengesi kilitlenmelidir; açıksa büyük ya da parlak nesne
  konunca tüm kare değişir ve kutu boşalınca referansa dönmeyebilir (kod kamerayı ayarlamaz;
  tüm kare değişirse sayfa "kadrajda büyük değişim" der). O1'de, uygulamayı açmadan, ışık kutusu
  aydınlıkken (komutlar O1'de denenmedi; adlar UVC sürücü kaynağından):
  1. `v4l2-ctl -d /dev/video2 --list-ctrls-menus` ile denetim adları ve menü değerleri görülür.
     Adlar çekirdek sürümüne göre değişir: listede hangisi varsa o kullanılır.
  2. Yeni adlar, sırayla: `--set-ctrl=power_line_frequency=1` (50 Hz),
     `--set-ctrl=auto_exposure=1` (elle), `--set-ctrl=exposure_time_absolute=200` (100 µs
     birimi; 20 ms, 50 Hz'de 10 ms'nin katı; 30 FPS için en çok ~333),
     `--set-ctrl=white_balance_automatic=0`, `--set-ctrl=white_balance_temperature=4600`,
     görüntü karanlıksa `--set-ctrl=gain=N`.
  3. Eski çekirdeklerdeki adlar: `exposure_auto=1`, `exposure_absolute=200`,
     `white_balance_temperature_auto=0`.
  4. Doğrulama: `v4l2-ctl -d /dev/video2 --get-ctrl=auto_exposure,exposure_time_absolute,white_balance_automatic`.
     Kamera USB'den düşüp yeniden takılırsa ayar sıfırlanır; komutlar yeniden verilir.
  5. GStreamer ile aynı ayar `v4l2src device=/dev/video2 extra-controls="c,auto_exposure=1,exposure_time_absolute=200"`
     biçiminde verilebilir; hata sessizdir, `--get-ctrl` ile geri okunur (kartta doğrulanmadı).
- Eşikler ışık kutusunda denenip gerekirse komut satırından değiştirilir. Gösterilen değerler
  varsayılanlardır. Hatalı değer (ör. `--pencere 0`) açık bir mesajla reddedilir.
- MIPI CSI kamera için `--kamera` seçeneğine GStreamer boru hattı verilir
  (ör. `"v4l2src device=/dev/video2 ! videoconvert ! appsink"`); kesin boru hattı kamera
  belli olunca kartta doğrulanır (G-37). OpenCV GStreamer desteksizse `canli.py` bunu açılışta
  söyler; pip'in `opencv-python-headless` paketi GStreamer içermez, USB kamerada
  `/dev/videoN` kullanılır.
- `opencv` (cv2) kartta hazır değilse yalnızca canlı demo için kurulur; `degerlendir.sh`
  OpenCV kullanmaz, bu yüzden `requirements.txt`'ye eklenmez. Kurulum aşağıda.

## O1'de çalıştırma (G-37)

TIDL root yetkisi ve Edge AI ortamı ister. Bunlar olmadan `canli.py` sessizce CPU'da çalışır;
video çekiminde bunu önlemek için `--tidl-zorunlu` verilir (TIDL açılmazsa kamerayı açmadan
1 koduyla çıkar):

```bash
cd takimlar/game-of-stones
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kamera /dev/video2 --tidl-zorunlu'
```

Kabul ölçütü: başlangıç satırında `saglayici=TIDLExecutionProvider`, sayfanın alt satırında
"sağlayıcı: TIDLExecutionProvider". Önce modelin ve TIDL dosyalarının uyumu denetlenir:
`python3 src/model_kontrol.py` (`artifacts_uyumu` satırı; model değişip artifacts yeniden
derlenmediyse O1'de eski ağırlıklar çalışır). Bu satır, derleme raporundaki (`docs/tidl_derleme_raporu.json`)
`model_sha256` ile `model/model.onnx`'i karşılaştırır ve **TAMAM** olmalıdır. Özeti `training/tidl_derle.py`
yazar; rapor elle düzenlenmez (özet ancak gerçek derlemeden gelirse güvence verir).

**cv2 denetimi ve güvenli kurulum.** Önce kartta var mı bakılır (TI Edge AI imajında hazır
olabilir):

```bash
sudo bash -c 'source /opt/t3-edgeai-env && python3 -c "import cv2, numpy, onnxruntime as o; print(cv2.__version__, numpy.__version__, o.get_available_providers()); print([l.strip() for l in cv2.getBuildInformation().splitlines() if \"GStreamer\" in l or \"v4l\" in l.lower()])"'
```

Yoksa: sürüm sabitlemeden `pip install opencv-python-headless` **yapılmaz**. Güncel paket
numpy 2.x ister ve karttaki numpy'yi yükseltir; numpy 1.x'e göre derlenmiş TIDL onnxruntime'ı
bozabilir. Paylaşılan (uzaktan) kartta sistem paketine de dokunulmaz (`apt` yok). Paket
bağımlılıksız ve yalnızca `/tmp` altına kurulur, iş bitince silinir:

```bash
python3 -m pip install --no-deps --target /tmp/cv2paket "opencv-python-headless==4.11.0.86"
sudo bash -c 'source /opt/t3-edgeai-env && PYTHONPATH=/tmp/cv2paket python3 -c "import cv2, numpy, onnxruntime as o; print(cv2.__version__, numpy.__version__, o.get_available_providers())"'
sudo bash -c 'source /opt/t3-edgeai-env && PYTHONPATH=/tmp/cv2paket python3 src/canli.py --kamera /dev/video2 --tidl-zorunlu'
rm -rf /tmp/cv2paket   # iş bitince
```

İkinci komutta numpy sürümü kurulumdan önceki ile aynı ve listede `TIDLExecutionProvider`
olmalı. 4.11.0.86, PyPI'da numpy 1.x kabul eden son sürümdür (Python 3.10'da `numpy>=1.21.2`;
4.12'den itibaren `numpy>=2`); aarch64 tekerleği vardır. Kartta henüz denenmedi. Kendi kartımızda `sudo apt install python3-opencv` (GStreamer'lı) de
olur; o paketin sistem numpy'siyle uyumlu olduğu ayrıca denetlenir.

**Video dosyasıyla (uzaktan O1, `docs/video_senaryosu.md` Senaryo B1).** Video kendi FPS'inde
oynar (işleme yavaş kalırsa kare atlanır), bittiğinde sayfa son kareyle "video bitti" gösterir
ve yayın Ctrl+C'ye kadar açık kalır (`--bitince-cik` ile hemen çıkar, `--dongu` ile başa sarar).
Önce video küçültülür ve sesi atılır (ARM'de 1080p/4K JPEG kodlama ve bant genişliği gereksiz
yere büyür; ses K-46 gereği zaten istenmez):

```bash
ffmpeg -i ham.mp4 -vf scale=640:-2 -r 30 -an demo_ham.mp4
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kamera demo_ham.mp4 --tidl-zorunlu'
```

Videonun ilk karesi boş kutu referansı olur: video en az 1 sn boş kutuyla başlamalıdır.

### SSH tüneliyle izleme (uzaktan O1)

Web ekranı uzaktaki karttan kendi tarayıcınızda SSH tüneliyle izlenir. Paylaşılan kartta
`--host 127.0.0.1` verilir: sayfa kartın ağına açılmaz, yalnızca tünelden görünür. Yerel demo
8080'i kullandığı için tünel PC'de 8081'e bağlanır; ikisi aynı kayıtta açık durabilir.

1. Kartta: `sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kamera demo_ham.mp4 --dongu --tidl-zorunlu --host 127.0.0.1'`
2. PC'de ayrı bir terminalde (kayıtta görünmesin, K-43): `ssh -N -L 8081:127.0.0.1:8080 <kullanici>@<kart>`
3. Tarayıcıda `http://localhost:8081/` açılır; adres çubuğunda kart IP'si görünmez.
4. Elle görülen bir gecikme varsa `http://localhost:8081/?tunel` açılır.

`--dongu` videoyu başa sarar: kayıt sırasında 2. aşamaya geçildiğinde video bitmiş olmaz. Kartta
8080 doluysa `--port 8082` verilir ve tünel `8081:127.0.0.1:8082` olur.

**Neden ayrı mod:** Varsayılan MJPEG akışında sunucu her kareyi yollar. Hat yetmezse kareler yolda
(SSH kanal penceresi, TCP tamponları) birikir ve görüntü, yanındaki karardan saniyelerce geride
kalır. Tünel modunda yolda en çok bir kare vardır. Benzetimle ölçüldü (PC; 45 KB kare, 30 FPS, 80 ms
gidiş-dönüş, 2 MB pencere; gerçek SSH ve O1 ile **denenmedi**):

| Hat | Varsayılan: FPS / görüntü gecikmesi | `/?tunel`: FPS / görüntü gecikmesi |
|---|---|---|
| 50 Mbit/s | 29,8 / 0,05 sn | 5,8 / 0,07 sn |
| 10 Mbit/s | 26,9 / 2,2 sn | 4,9 / 0,10 sn |
| 5 Mbit/s | 13,4 / 6,0 sn | 4,2 / 0,14 sn |
| 2 Mbit/s | 5,4 / 12,0 sn | 2,8 / 0,25 sn |

Hızlı hatta varsayılan mod daha akıcıdır. Sayfadaki FPS ve çıkarım süresi kartın değerleridir, iki
modda da aynıdır.

### Doğrulama durumu (#37)

| Ne | Nerede | Durum |
|---|---|---|
| TIDL ile canlı hat (`--tidl-zorunlu`) | uzaktan O1, sentetik video | Doğrulandı (17 Aralık, kaptan): 1 subgraph, 100/100 düğüm C7x, 550 kare, 270 çıkarım, ort. 29,1 ms, p95 29,4 ms |
| Gerçek kamera + tarayıcı | PC (macOS), dahili kamera | Doğrulandı (16-17 Aralık, "Gerçek kamerayla deneme") |
| Tarayıcıda `/?tunel` | PC, 1 Mbit/s'ye yavaşlatılmış yerel bağlantı | Doğrulandı (19 Aralık): görüntü titremedi, bağlantı kopmadı |
| O1 web ekranı SSH tünelinden | uzaktan O1 | Denenmedi; yukarıdaki adımlarla denenecek |
| Gerçek kamera / V4L2 O1 üzerinde | fiziksel O1 | Denenmedi: uzaktan kartta kamera yok. Final aşamasında fiziksel kartla denenecek |

## Kayıt sırasında kararlılık (G-40)

- **Kamera aksarsa:** Tek bir başarısız okuma demoyu kapatmaz. 30 başarısız okuma ya da son
  kareden beri 3 sn dolana kadar beklenir (takılan V4L2 aygıtında her okuma ~10 sn bekleyebilir),
  sonra kamera bir kez bırakılıp yeniden açılır ve ısınma kareleri yeniden atlanır; sayfa "kamera
  bağlanıyor" yazar (bu sırada "akış durdu"ya düşmez). Yeniden açılan kamera da yanıt vermezse
  `canli.py` 2 koduyla çıkar (dosya sonu 0; hiç kare okunamayan video dosyası 1).
- **Sayfa bağlantısı koparsa:** Sunucu yeniden başlarsa ya da kablo kısa süre çıkarsa sayfa
  "bağlantı yok" yazar, bağlantı dönünce görüntü akışını kendisi yeniden açar (sayfayı
  yenilemek gerekmez). `/durum` isteğinin 1 sn zaman aşımı vardır.
- **İşleme donarsa:** `/durum`'daki `sira` her karede artar. 2 sn artmazsa sayfa eski kararı
  canlı gibi göstermez, "akış durdu" yazar. Kart saatine bakılmaz (internetsiz kartın saati
  yanlış olabilir).
- **Port doluysa:** Kamera açılmadan açık bir hata verilir: `--port 8081` ile başka port seçilir.
- **Uzun çalışma ölçümü (19 Aralık, PC, CPU):** 640×480 video `--dongu` ile 150 sn oynatıldı, tarayıcı
  bu sırada sayfaya birkaç kez bağlanıp ayrıldı: 4527 kare, FPS 29,9-30,3, bellek ilk 30 sn'de 168 MB,
  60. saniyeden sonra 149-150 MB'ta sabit. Video kaydı en çok 90 sn'dir. O1'de ölçülmedi.

### Doğrudan Ethernet yedeği (G-40, yalnızca kendi kartımızda)

Ağ yoksa ya da güvenilmezse kart dizüstüne tek kabloyla bağlanır. Uzaktan paylaşılan kartta
uygulanmaz (K-46). O1'e özgü arayüz adı ve NetworkManager davranışı kart gelince doğrulanacak.

1. Kartta arayüz adını bulun: `ip -br link` (ör. `eth0`, `end0`).
2. Karta kalıcı olmayan bir IP verin (yeniden başlatınca silinir):
   `sudo ip addr add 192.168.77.2/24 dev <arayuz>`. NetworkManager bunu silerse `nmcli` ile geçici
   bir bağlantı kurun.
3. Dizüstünde kablolu arayüze el ile `192.168.77.1/24` verin.
4. Dizüstünden deneyin: `curl -s http://192.168.77.2:8080/durum`.
5. İnternetsiz çalıştığını göstermek için dizüstünün Wi-Fi'ını kapatın.
6. Tarayıcıyı tam ekran açın; bildirimleri kapatın (adres çubuğu, sekmeler, bildirimler kadraja
   girmesin). Port doluysa `--port 8081`.

## Ölçülen değerler

- `cikarim_ms`: önişleme + `oturum.run` süresi (görüntü okuma ve JPEG kodlama hariç).
- `guven`: son çıkarımda `softmax(logit / T)` içindeki en büyük olasılık (ekranda %). Karar
  enerji skoruyla verilir; güven yalnızca jüriye ve videoya yardımcı bir göstergedir.
- `ort_cikarim_ms`, `p95_cikarim_ms`, `cikarim_sayisi`: son 100 çıkarımın ortalama ve p95 süresi,
  toplam çıkarım sayısı. Anlık süre yalnızca nesne sabitken ölçülür; ortalama kutu boşken, video
  bitince ve kamera yeniden bağlanırken de görünür.
- `fps`: ekrana verilen kare hızı (kamera okuma, kapı, varsa çıkarım ve JPEG kodlama dahil), son
  30 karenin zaman damgasından; ilk 4 karede yoktur ("-"; en az 5 kare gerekir). Geride kalan video oynatmanın art arda
  işlediği yetişme kareleri değeri şişirmez.
- Özetteki `ort_fps` işlenen kare sayısı / işleme süresidir; video bittikten sonra yayında beklenen
  süre ve Ctrl+C sonrası sunucu kapanış beklemesi sayılmaz.
- Çıkışta tek satır özet yazılır (IP yazılmaz):
  `Özet: kare=90 cikarim=37 ort_ms=5.3 p95_ms=11.0 ort_fps=29.9 saglayici=CPUExecutionProvider`.

## Denemeler

```bash
# Birim testleri (numpy yeterli; kamera, OpenCV, onnxruntime gerekmez)
python3 -m unittest discover -s tests
# tests/test_canli_onnx.py: onnx + onnxruntime kuruluysa sahte ONNX modeliyle gerçek oturum
# üzerinden uçtan uca karar testi; kurulu değilse atlanır.
# tests/test_canli_gercek_model.py: model/model.onnx + onnxruntime varsa canlı hat ile
# değerlendirme hattının aynı kararı verdiğini sınar.
# tests/test_canli_dongu.py: cv2 + onnxruntime varsa ana döngüyü sahte kamerayla çalıştırır
# (video hızı, video sonu, kamera aksaması, ısınma, --tidl-zorunlu, dolu port, özet satırı).

# Kamerasız uçtan uca deneme: bir video dosyasını kamera gibi, kendi FPS'inde oynatır
python3 src/canli.py --kamera deneme.mp4 --dongu
```

Bir bilgisayarda sahte bir ONNX modeli (4 ham logit) ve sentetik ışık kutusu videosuyla
denendi: boş → nesne oynuyor → nesne sabit → karar → boş döngüsü beklendiği gibi çalıştı,
(o sürümde video sabit uykuyla oynatılıyordu, bkz. yukarıdaki not). Sunucu kapanınca sayfa
"bağlantı yok" gösterir; satırlar "-" olur, ölçek, güven çubuğu ve çıkarım çizgisi temizlenir; eski değerler ekranda kalmaz. Gerçek
modelle sonuçlar yukarıda (G-32). TIDL hattı (`TIDLExecutionProvider` + `model/artifacts/`)
kaptanın TIDL Docker host emülasyonunda 4 sınıfta hatasız doğrulandı (#37); O1'de gerçek
kamera ve tarayıcı akışı denemesi kart gelince yapılacak (G-37).
