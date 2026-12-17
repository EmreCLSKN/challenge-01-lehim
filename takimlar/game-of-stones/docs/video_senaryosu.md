# Demo Video Senaryosu Taslağı (`G-24` / `G-39`)

Bu belge, Game of Stones (`takimlar/game-of-stones/`) projesinin **30–90 saniye** (hedef **`~60 sn`**), kesintisiz ve kurgusuz tek plan demo videosu için çekim senaryosunu tanımlar.

- **Referans belgeler:** Canlı web ekranı ve kamera ayarları için [canli_tasarim.md](canli_tasarim.md); ışık kutusu, demo nesneleri (`8–10` yeni nesne) ve O1 kurulum komutları için [saha_ve_o1_kurulum.md](saha_ve_o1_kurulum.md); gizlilik/EXIF ve teslim maddeleri için [KONTROL-LISTESI.md](KONTROL-LISTESI.md).
- **Resmî forum notu (`community.t3gemstone.org`):**
  - `Edge AI` `#1049` ve `#1058` onaylı yanıtlarına göre fiziksel T3 Gemstone O1 kartı satın alma zorunluluğu yoktur; uzaktan erişim kartı projenin ihtiyaçlarını karşıladığı sürece demo videosu bu sistem üzerinden çekilebilir.
  - `Edge AI` `#1073` onaylı yanıtına göre eş zamanlı iki görüntüyü yan yana göstermek, aynı anda çalıştığı doğrulandığı sürece sorun oluşturmaz.
  - Takımımızın `#1092` başlığındaki uzaktan O1 ekran/kamera kaydı detay sorusu yanıtlandığında aşağıdaki **Senaryo B** son hâline getirilecektir.

---

## Senaryo A — Fiziksel T3 Gemstone O1 + Işık Kutusu

Fiziksel O1 kartı elde olduğunda uygulanacak tek plan çekim akışı (`K-34`–`K-38`):

### Kadraj ve Yerleşim
- **Tek plan, sabit tripod:** Aynı kadrajda **T3 Gemstone O1 kartı**, **ışık kutusu**, **kamera bağlantısı** ve yerel web ekranını (`http://<kart-ip>:8080`) gösteren harici ekran birlikte görünür.
- **Ağ ve çevrimdışı koşul:** O1 kartında internet kapalıdır. Harici tarayıcı bağlantısı için gerekirse doğrudan Ethernet yedeği (`G-40`) kullanılır.
- **Nesneler (`K-18` / `K-36`):** Eğitim ve kilitli test setinde hiç kullanılmamış `5` ayrı nesne (`pet`, `cam`, `metal`, `kagit-karton`, `ood`) kamera dışında sırayla dizilir.

### Saniye Bazlı Akış (~60 sn)

| Zaman | Aksiyon | Ekranda beklenen durum |
|---|---|---|
| `00–08 sn` | Kart, ışık kutusu ve web ekranını birlikte gösteren sabit kadraj; kutu boş. | `kutu boş` *(çerçeve yok, FPS/süre görünür)* |
| `08–16 sn` | `pet` (yeni şişe) kutuya konur, el çekilir, karar 2–3 sn okunur, çıkarılır. | `DOA'ya uygun` (`pet`) |
| `16–24 sn` | `cam` (yeni şişe/kavanoz) konur, el çekilir, karar okunur, çıkarılır. | `DOA'ya uygun` (`cam`) |
| `24–32 sn` | `metal` (yeni içecek kutusu) konur, el çekilir, karar okunur, çıkarılır. | `DOA'ya uygun` (`metal`) |
| `32–40 sn` | `kagit-karton` (yeni karton/kutu) konur, el çekilir, karar okunur, çıkarılır. | `mavi kutuya` (`kagit-karton`) |
| `40–50 sn` | `ood` (sınıf dışı nesne, ör. pil/poşet/pipet) konur, el çekilir, bekle, çıkarılır. | `emin değilim` *(veya gerçek çıktı)* |
| `50–60 sn` | Kutu tekrar boş; `kutu boş` dönüşü ve O1 kartı kadrajda görünür biçimde kayıt biter. | `kutu boş` |

---

## Senaryo B — Uzaktan T3 Gemstone O1 Erişimi *(Taslak)*

> **Durum:** Forum `#1092` (ve ilgili uzaktan kamera/ekran kaydı soruları) yanıtlanana kadar taslaktır. Kesin kayıt yöntemi resmî yanıta göre seçilecektir.

### Ekran Düzeni (~60 sn Tek Plan Ekran Kaydı)
- **Sol pencere (terminal — uzaktan O1):** `source /opt/t3-edgeai-env` sonrası `TIDLExecutionProvider` etkinliğini gösteren `src/canli.py` (veya `degerlendir.sh` / `o1_dogrula.py`) çıktısı. *IP, kullanıcı adı, parola veya SSH anahtarı kadrajda/ekranda görünmez (`K-43`).*
- **Sağ pencere (canlı web ekranı):** `http://<yerel-tunel>:8080` üzerinde turuncu nesne kutusu, sınıf, 3'lü DOA kararı, güven ve gecikme/FPS göstergesi.
- **Girdi kaynağı *(forum yanıtına göre 1 tanesi)*:**
  - *B1 (video dosyası):* Işık kutusunda önceden tek plan ve kurgusuz çekilmiş `~45–50 sn` video dosyasının (`4` yeni sınıf + `1` `ood`) uzaktan O1 üzerinde `sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kamera demo_ham.mp4 --tidl-zorunlu'` ile gerçek zamanlı TIDL işlenmesi. Video kendi FPS'inde oynar ve bitince sayfa son kareyle "video bitti" gösterir; önce `ffmpeg -i ham.mp4 -vf scale=640:-2 -r 30 -an demo_ham.mp4` ile küçültülüp sesi atılır ve video en az 1 sn boş kutuyla başlar (ilk kare boş kutu referansı; ayrıntı: [canli_tasarim.md](canli_tasarim.md) "O1'de çalıştırma").
  - *B2 (eş zamanlı canlı akış / yan yana):* Yerel kameradan ışık kutusu görüntüsünün eş zamanlı olarak sağ/yan pencerede gösterilmesi (`#1073` yan yana doğrulama ilkesi).

### Saniye Bazlı Akış (~60 sn)

| Zaman | Gösterilecek adım | Ekranda beklenen durum |
|---|---|---|
| `00–10 sn` | Terminalde `TIDLExecutionProvider` aktif başlangıç satırı + boş kutu referansı. | `tidl` aktif, `kutu boş` |
| `10–42 sn` | `4` yeni nesne (`pet`, `cam`, `metal`, `kagit-karton`) art arda işlenir; nesne kutusu ve kararlar okunur. | `DOA'ya uygun` / `mavi kutuya` |
| `42–52 sn` | `1` sınıf dışı (`ood`) nesne işlenir. | `emin değilim` *(veya gerçek çıktı)* |
| `52–60 sn` | `kutu boş` dönüşü, ortalama ms/FPS ve terminalde hatasız çalışma özetiyle kayıt biter. | `kutu boş` |

### Uzaktan O1 İçin `docs/duzenek.jpg` Notu
- Fiziksel kart elde değilse `docs/duzenek.jpg` için ışık kutusu + kamera kurulum fotoğrafı ve/veya bağlantı blok şeması hazırlanır *(EXIF temiz, yüz/kişisel veri yok; kesin beklenti forum yanıtıyla teyit edilir)*.

---

## Çekim Öncesi ve Sonrası Kontrol Listesi

- [ ] Süre **`30 <= süre <= 90` sn** aralığında; hiçbir kesme, hızlandırma, müzik veya kurgu eklenmedi.
- [ ] Konuşma zorunlu değildir; ses kaydı kapalı veya tamamen sessiz/temiz ortamda çekildi (`K-46`).
- [ ] Kadrajda yüz, 18 yaş altı kişi, plaka, okunabilir kargo etiketi, kişisel tarayıcı sekmesi, masaüstü bildirimi, SSH IP/parola veya e-posta yok (`K-43`, `K-46`).
- [ ] Gösterilen tüm nesneler eğitim ve kilitli `test-seti/` dışındaki yeni nesneler (`K-18`).
- [ ] Video **YouTube liste dışı (unlisted)** olarak yüklenmek üzere `DOK` (`G-43`) ile paylaşıldı ve oturum açılmamış **gizli sekmede** oynatıldığı doğrulandı (`K-37`).
- [ ] Son `docs/duzenek.jpg` `python3 training/saha_foto_hazirla.py tekil ... --cikti docs/duzenek.jpg` ile EXIF'siz üretildi (`K-38`, `K-45`).
