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
| `/` | Sayfa: kamera görüntüsü, büyük karar kutusu, ayrıntı tablosu |
| `/akis.mjpg` | MJPEG görüntü akışı (`multipart/x-mixed-replace`) |
| `/durum` | Son durum, JSON: `durum`, `karar`, `anlik_sinif`, `anlik_karar`, `enerji`, `esik`, `cikarim_ms`, `fps`, `saglayici` |
| `POST /referans` | Boş kutunun referans karesini yeniden alır |

## Karar akışı

Proje taslağının istediği iki şey: kamera önünde nesne yokken çıkarım yapılmaz; son karelerin
oylamasıyla karar titremez.

1. **Nesne var mı:** Kare 160×120'ye küçültülür (renkli kalır) ve boş ışık kutusunun referans
   karesiyle karşılaştırılır. Herhangi bir renk kanalındaki farkı `--piksel-esigi`'ni (25) aşan
   piksellerin oranı `--nesne-orani`'nı (%2) aşarsa nesne var sayılır. Ortalama fark yerine oran
   kullanılır: küçük bir teneke de algılanır, kamera gürültüsü nesne sayılmaz. Kare griye
   çevrilmez: zeminle aynı parlaklıktaki renkli bir nesne (ör. koyu zeminde kahverengi cam)
   gri düzeyde kaybolur.
2. **Sabit mi:** Önceki kareye göre değişen piksel oranı `--hareket-orani`'nın (%1) üstündeyse
   nesne oynuyordur (el kadrajda). Çıkarım ancak nesne `--sabit-kare` (3) kare boyunca
   kıpırdamazsa başlar. Bulanık, elli kareler modele girmez.
3. **Çıkarım ve oylama:** Nesne sabitken her karede model çalışır; `karar.karar_ver` (enerji
   eşiği dahil) anlık kararı verir. Son `--pencere` (5) anlık kararın çoğunluğu (en az 3 oy)
   ekranda gösterilir; çoğunluk yoksa "bekleniyor" yazar.
4. **Sıfırlama:** Kutu boşalınca ya da nesne oynayınca oylama ve karar sıfırlanır; böylece
   önceki nesnenin oyları yenisine karışmaz.
5. **Nesne kutusu (G-32):** Model tüm kareyi değil, nesnenin bölgesini görür. Kapı, boş kutuya
   göre değişen piksellerden nesnenin kutusunu çıkarır (her eksende en dıştaki %0,5'lik gürültü
   atılır, her yana kutu boyunun %10'u pay eklenir), tam çözünürlüklü kareden bu bölge kesilip
   modele verilir. Kutu yayında turuncu çerçeveyle çizilir; jüri modelin neye baktığını görür.
   `--tam-kare` eski davranışa (tüm kare) döner; yalnızca karşılaştırma içindir.

Eski iskeletteki hata: çıkarım yalnızca hareket *varken* yapılıyordu; sabit duran nesneye karar
çıkmıyordu. Yeni akışta bunun tersi geçerlidir ve `tests/test_canli_mantik.py` bunu sınar.

## Gerçek modelle (G-32)

`model/model.onnx` (MobileNetV2, Model B) ve `model/esik.json` (`T=0.757`, `esik=-1.0159`) ile
PC'de (CPU) denendi.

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
sonra 3 sn sabit. Akış boş → nesne oynuyor → sabit → karar → boş döngüsünde çalıştı, CPU'da
~23 FPS, çıkarım ~5 ms. 4 nesnenin 3'ünde canlı karar değerlendirme kararıyla aynı; metalde
sınıf doğru ama enerji eşiğin hemen üstünde kaldığı için "emin değilim".

**Bilinen model sınırı:** Değerlendirmede cam sınıfı zayıf (%33; 30 camın 16'sı "pet"). Canlı
demoda da cam şişe sıklıkla "pet → DOA'ya uygun" çıkar; bu modelin sınırıdır, canlı hattın değil.

### Kamerayla canlı deneme listesi (DEMO, ışık kutusunda ~20 dk)

1. Boş kutuyla başlat: `python3 src/canli.py --kamera 0`, tarayıcıda `http://localhost:8080`.
2. Kutu boşken "kutu boş" yazmalı; çerçeve çizilmemeli.
3. Her sınıftan 2 nesne koy (pet, cam, metal, kağıt-karton) ve bir sınıf dışı nesne (ör. pil,
   kumaş): çerçeve nesneyi sarmalı, karar 1 sn içinde gelmeli. Kararı ve güveni not et.
4. Elle nesneyi oynatırken karar "bekleniyor"da kalmalı; el çekilince karar gelmeli.
5. Işık değişirse "Boş kutuyu referans al"; nesne yokken çerçeve çıkıyorsa `--nesne-orani`
   artırılır, küçük nesne algılanmıyorsa azaltılır.

## Sahada ayarlanacaklar

- Uygulama **boş kutuyla** başlatılır: ilk kare referans olur. Işık değişirse sayfadaki
  "Boş kutuyu referans al" düğmesine basılır.
- Kameranın otomatik pozlaması/beyaz dengesi kapatılmalı; açıksa nesne konunca tüm kare
  değişir ve kutu boşalınca referansa dönmeyebilir.
- Eşikler ışık kutusunda denenip gerekirse komut satırından değiştirilir. Gösterilen değerler
  varsayılanlardır.
- MIPI CSI kamera için `--kamera` seçeneğine GStreamer boru hattı verilir
  (ör. `"v4l2src device=/dev/video2 ! videoconvert ! appsink"`); kesin boru hattı kamera
  belli olunca kartta doğrulanır (G-37).
- `opencv` (cv2) kartta hazır değilse yalnızca canlı demo için kurulur; `degerlendir.sh`
  OpenCV kullanmaz, bu yüzden `requirements.txt`'ye eklenmez.

## Ölçülen değerler

- `cikarim_ms`: önişleme + `oturum.run` süresi (görüntü okuma ve JPEG kodlama hariç).
- `guven`: son çıkarımda `softmax(logit / T)` içindeki en büyük olasılık (ekranda %). Karar
  enerji skoruyla verilir; güven yalnızca jüriye ve videoya yardımcı bir göstergedir.
- `fps`: işleme döngüsünün kare hızı (kamera okuma, kapı, varsa çıkarım ve JPEG kodlama dahil),
  üstel ortalama.

## Denemeler

```bash
# Birim testleri (numpy yeterli; kamera, OpenCV, onnxruntime gerekmez)
python3 -m unittest discover -s tests
# tests/test_canli_onnx.py: onnx + onnxruntime kuruluysa sahte ONNX modeliyle gerçek oturum
# üzerinden uçtan uca karar testi; kurulu değilse atlanır.
# tests/test_canli_gercek_model.py: model/model.onnx + onnxruntime varsa canlı hat ile
# değerlendirme hattının aynı kararı verdiğini sınar.

# Kamerasız uçtan uca deneme: bir video dosyasını kamera gibi oynatır
python3 src/canli.py --kamera deneme.mp4 --dongu
```

Bir bilgisayarda sahte bir ONNX modeli (4 ham logit) ve sentetik ışık kutusu videosuyla
denendi: boş → nesne oynuyor → nesne sabit → karar → boş döngüsü beklendiği gibi çalıştı,
CPU'da yaklaşık 24 FPS. Sunucu kapanınca sayfa "bağlantı yok" gösterir ve tüm satırları
"-" yapar; eski değerler ekranda kalmaz. Gerçek modelle sonuçlar yukarıda (G-32); TIDL ve
kart üzerinde deneme G-37'de yapılacak.
