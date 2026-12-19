# Demo Video Senaryosu (`G-24` / `G-39`)

Bu belge, Game of Stones (`takimlar/game-of-stones/`) projesinin **30–90 saniye** (hedef **`~60–75 sn`**), kesintisiz ve kurgusuz tek plan demo videosu için çekim senaryosunu tanımlar.

- **Referans belgeler:** Canlı web ekranı, klavye kısayolları (`F` sunum modu, `R` referans) ve kamera ayarları için [canli_tasarim.md](canli_tasarim.md); ışık kutusu, demo nesneleri (`8–10` yeni nesne) ve kurulum komutları için [saha_ve_o1_kurulum.md](saha_ve_o1_kurulum.md); teslim ve gizlilik/EXIF maddeleri için [KONTROL-LISTESI.md](KONTROL-LISTESI.md).
- **Resmî forum onayları (`community.t3gemstone.org`):**
  - `Edge AI` `#1049` ve `#1058` onaylı yanıtlarına göre fiziksel T3 Gemstone O1 kartı satın alma zorunluluğu yoktur; uzaktan erişim kartı projenin ihtiyaçlarını karşıladığı sürece demo videosu bu sistem üzerinden çekilebilir.
  - `Edge AI` `#1073` onaylı yanıtına göre eş zamanlı iki görüntüyü yan yana göstermek, aynı anda çalıştığı doğrulandığı sürece sorun oluşturmaz.
  - Takımımızın [`#1092`](https://community.t3gemstone.org/t/uzaktan-erisim-ile-gelistirme-yapan-takimlar-icin-demo-videosu-sarti-hakkinda/1092) başlığındaki resmî yanıt (`17 Ara 2026 12:58`, `nazmi` — *Resmi Geliştirici*, `Çözüm`): *"Karta fiziksel olarak zorunluluğunuz bulunmamaktadır. Uzaktan erişim kapsam içindedir."*
  - Takımımızın [`#1110`](https://community.t3gemstone.org/t/fiziksel-t3-gem-o1-karti-olmadan-uzaktan-erisim-kullanan-takimlar-icin-demo-videosu-nasil-cekilmeli/1110) başlığındaki resmî yanıt (`17 Ara 2026 15:06`, `nazmi` — *Resmi Geliştirici*, `Çözüm`):
    1. *"Evet. Uzaktan T3-GEM-O1 oturumunda canlı çıktıları gösteren kesintisiz ekran kaydı yeterlidir."*
    2. *"Evet, TIDL çıkarımı gerçekten O1 üzerinde çalışıyorsa uygundur. Kamera arayüzünüzü yerel ortamda gösterip aynı videoda kesintisiz biçimde O1 üzerindeki çıkarım çıktısını gösterebilirsiniz."*
  - **Kapsam notu:** `#1110` yanıtında `docs/duzenek.jpg` görselinin biçimi veya tek başına önceden kaydedilmiş `.mp4` oynatımı ayrıca belirtilmemiştir; bu nedenle ön elemede aşağıdaki **Senaryo B** doğrudan `#1110` madde 2'deki onaylı iki aşamalı kesintisiz akışı esas alır.

---

## Senaryo B — Uzaktan T3 Gemstone O1 *(Ön Eleme Kesin Planı — `#1110` Onaylı)*

Fiziksel O1 kartı ön elemede kapsam dışı bırakıldığı için (`#3`, `#35`, `#1092`) ön eleme tesliminde bu iki aşamalı, **kesintisiz tek plan ekran kaydı** (`~60–75 sn`, `30–90 sn` sınırı içinde) uygulanır.

### Ekran Düzeni
- **Aşama 1 — Yerel canlı kamera arayüzü:** Aynı `model/model.onnx` ve `model/esik.json` ile yerel bilgisayarda `python3 src/canli.py --kamera 0` açık (`http://localhost:8080`, tercihen `F` ile sunum modu); ışık kutusunda gerçek nesnelerle canlı nesne kutusu, karar adımları, 3'lü DOA kararı, güven ve gecikme/FPS görünür.
- **Aşama 2 — Uzaktan T3-GEM-O1 gerçek TIDL çıktısı:** Aynı ekran kaydı **kesilmeden** (pencere geçişi veya yan yana `#1073` düzeniyle) uzaktan O1 terminaline / tünellenmiş web ekranına geçilir ve `TIDLExecutionProvider` (`1 subgraph`, `100/100` düğüm C7x) üzerinde gerçek zamanlı çalışan çıktı gösterilir. *IP, kullanıcı adı, parola, port veya SSH anahtarı ekranda görünmez (`K-43`).*
  - *O1 üzerinde canlı çıkarım komutu (örneklerden biri):* `sudo bash -c 'source /opt/t3-edgeai-env && python3 olcum/calistir.py --takim game-of-stones'` (veya `degerlendir.sh` / `o1_dogrula.py` canlı çıktısı) ya da `sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kamera demo_ham.mp4 --tidl-zorunlu'` (`demo_ham.mp4` kullanılırsa video kendi FPS'inde oynar ve bitince son kareyle "video bitti" gösterir; önce `ffmpeg -i ham.mp4 -vf scale=640:-2 -r 30 -an demo_ham.mp4` ile küçültülüp sesi atılır ve en az 1 sn boş kutuyla başlar; ayrıntı: [canli_tasarim.md](canli_tasarim.md) "O1'de çalıştırma").
  - *Web ekranı tünelden gösterilecekse:* tünel PC'de `8081`'e bağlanır (`8080` yerel demonundur) ve kartta `--host 127.0.0.1 --dongu` eklenir; görüntü geride kalıyorsa `http://localhost:8081/?tunel` açılır. Adımlar: [canli_tasarim.md](canli_tasarim.md) "SSH tüneliyle izleme".
- **Tek aşamalı yedek (`#1110` madde 1):** Kayıt sırasında yerel kamera kullanılamazsa yalnız uzaktan O1 oturumunda canlı `TIDLExecutionProvider` çıktısını gösteren `30–90 sn` kesintisiz ekran kaydı da `#1110` madde 1 kapsamında yeterlidir.

### Saniye Bazlı Akış (~70 sn)

| Zaman | Aşama / Gösterilecek adım | Ekranda beklenen durum |
|---|---|---|
| `00–06 sn` | **Aşama 1 (yerel PC kamera):** Boş ışık kutusu, `src/canli.py` web ekranı. | `kutu boş` *(çerçeve yok, FPS/süre görünür)* |
| `06–13 sn` | `pet` (yeni şişe) konur, el çekilir, karar 2–3 sn okunur, çıkarılır. | `DOA'ya uygun` (`pet`) *(veya gerçek çıktı)* |
| `13–20 sn` | `cam` (yeni şişe/kavanoz) konur, el çekilir, karar okunur, çıkarılır. | `DOA'ya uygun` (`cam`) *(veya gerçek çıktı)* |
| `20–27 sn` | `metal` (yeni içecek kutusu) konur, el çekilir, karar okunur, çıkarılır. | `DOA'ya uygun` (`metal`) *(veya gerçek çıktı)* |
| `27–34 sn` | `kagit-karton` (yeni karton/kutu) konur, el çekilir, karar okunur, çıkarılır. | `mavi kutuya` (`kagit-karton`) *(veya gerçek çıktı)* |
| `34–42 sn` | `ood` (sınıf dışı nesne, ör. pil/poşet/pipet) konur, el çekilir, bekle, çıkarılır. | `emin değilim` *(veya gerçek çıktı)* |
| `42–62 sn` | **Aşama 2 (kesintisiz geçiş — uzaktan O1):** Gerçek O1 terminalinde `TIDLExecutionProvider` (`1 subgraph`, `100/100` C7x) ile canlı çıkarım akışı. | `TIDLExecutionProvider` aktif, gecikme/FPS görünür |
| `62–70 sn` | Hatasız çalışma özeti (`tidl_kullanildi` / ortalama `ms` ve `FPS`) görünürken kayıt biter. | Hata yok, net okunur özet |

*(Not: Bilinen `cam` sınıfı sınırı nedeniyle `cam` örneği zaman zaman `emin değilim` veya `pet → DOA'ya uygun` verebilir; her satırda gerçek model çıktısı kesintisiz ve müdahalesiz gösterilir.)*

### Uzaktan O1 İçin `docs/duzenek.jpg` Notu
- Fiziksel kart ön elemede elde olmadığı için `docs/duzenek.jpg` olarak ışık kutusu + yerel kamera düzeneği fotoğrafı (EXIF temiz, yüz/kişisel veri yok) eklenir.

---

## Senaryo A — Fiziksel T3 Gemstone O1 + Işık Kutusu *(Final / Fiziksel Kart)*

Fiziksel O1 kartı final aşamasında temin edildiğinde uygulanacak tek plan çekim akışı (`K-34`–`K-38`):

### Kadraj ve Yerleşim
- **Tek plan, sabit tripod:** Aynı kadrajda **T3 Gemstone O1 kartı**, **ışık kutusu**, **kamera bağlantısı** ve yerel web ekranını (`http://<kart-ip>:8080`) gösteren harici ekran birlikte görünür.
- **Ağ ve çevrimdışı koşul:** O1 kartında internet kapalıdır. Harici tarayıcı bağlantısı için gerekirse doğrudan Ethernet yedeği (`G-40`) kullanılır.
- **Nesneler (`K-18` / `K-36`):** Eğitim ve kilitli test setinde hiç kullanılmamış `5` ayrı nesne (`pet`, `cam`, `metal`, `kagit-karton`, `ood`) kamera dışında sırayla dizilir.

### Saniye Bazlı Akış (~60 sn)

| Zaman | Aksiyon | Ekranda beklenen durum |
|---|---|---|
| `00–08 sn` | Kart, ışık kutusu ve web ekranını birlikte gösteren sabit kadraj; kutu boş. | `kutu boş` *(çerçeve yok, FPS/süre görünür)* |
| `08–16 sn` | `pet` (yeni şişe) kutuya konur, el çekilir, karar 2–3 sn okunur, çıkarılır. | `DOA'ya uygun` (`pet`) *(veya gerçek çıktı)* |
| `16–24 sn` | `cam` (yeni şişe/kavanoz) konur, el çekilir, karar okunur, çıkarılır. | `DOA'ya uygun` (`cam`) *(veya gerçek çıktı)* |
| `24–32 sn` | `metal` (yeni içecek kutusu) konur, el çekilir, karar okunur, çıkarılır. | `DOA'ya uygun` (`metal`) *(veya gerçek çıktı)* |
| `32–40 sn` | `kagit-karton` (yeni karton/kutu) konur, el çekilir, karar okunur, çıkarılır. | `mavi kutuya` (`kagit-karton`) *(veya gerçek çıktı)* |
| `40–50 sn` | `ood` (sınıf dışı nesne, ör. pil/poşet/pipet) konur, el çekilir, bekle, çıkarılır. | `emin değilim` *(veya gerçek çıktı)* |
| `50–60 sn` | Kutu tekrar boş; `kutu boş` dönüşü ve O1 kartı kadrajda görünür biçimde kayıt biter. | `kutu boş` |

---

## Çekim Öncesi ve Sonrası Kontrol Listesi

- [ ] Süre **`30 <= süre <= 90` sn** aralığında; hiçbir kesme, hızlandırma, müzik veya kurgu eklenmedi.
- [ ] Konuşma zorunlu değildir; ses kaydı kapalı veya tamamen sessiz/temiz ortamda çekildi (`K-46`).
- [ ] Kadrajda yüz, 18 yaş altı kişi, plaka, okunabilir kargo etiketi, kişisel tarayıcı sekmesi, masaüstü bildirimi, SSH IP/port/parola veya e-posta yok (`K-43`, `K-46`).
- [ ] Gösterilen tüm nesneler eğitim ve kilitli `test-seti/` dışındaki yeni nesneler (`K-18`).
- [ ] Video **YouTube liste dışı (unlisted)** olarak `SAHA` (`G-43`) tarafından yüklendi ve oturum açılmamış **gizli sekmede** oynatıldığı doğrulandı (`K-37`).
- [ ] Son `docs/duzenek.jpg` `python3 training/saha_foto_hazirla.py tekil ... --cikti docs/duzenek.jpg` ile EXIF'siz üretildi (`K-38`, `K-45`).
