# Çekim Protokolü ve İlk Eğitim Reçetesi (G-05)

Bu belge, Game of Stones projesinde (`takimlar/game-of-stones/`) saha ambalaj fotoğraf çekimi (`G-12`, `G-18`, `G-19`, `G-28`), EXIF/gizlilik temizliği (`K-44`–`K-46`), nesne-grubu bölme (`G-20`, `K-15`–`K-20`) ve MobileNetV2 eğitim/ONNX ihracı (`G-13`, `G-22`, `G-26`, `K-08`, `K-26`) için ortak teknik sözleşmeyi tanımlar.

> **Faz 1 veri notu (14 Aralık ekip kararı):** Çekirdek aşaması açık lisanslı veri paketiyle (**TrashNet `MIT`** + ODbL hariç **TACO `CC BY 4.0 / CC`**; bkz. [veri_paketi_raporu.json](veri_paketi_raporu.json) ve [bolme_raporu.json](bolme_raporu.json)) başlatılmıştır. Fiziksel ışık kutusunda çekilecek gerçek TR ambalaj fotoğrafları (`G-12` / `G-18` / `G-19` sonraki turu ve canlı demo `G-28`) aşağıdaki kurallara birebir uyularak eklenecektir.

---

## 1. Dört Sınıf Tanımı ve 3'lü DOA Karar Eşlemesi (`K-16`)

Model çıkışı ve `test-seti/siniflar.txt` satır sırası **kesinlikle sabit** ve aşağıdaki `class_to_idx` eşlemesiyle birebir aynıdır:

| İndeks | Sınıf adı (`siniflar.txt`) | Kapsam (Dahil Edilen Ambalajlar) | Kullanıcı Kararı (`src/karar.py`) |
|---:|---|---|---|
| `0` | `pet` | Şeffaf veya renkli PET içecek şişeleri (su, gazlı içecek, meyve suyu; kapaklı/kapaksız) | `DOA'ya uygun` |
| `1` | `cam` | Cam içecek şişeleri (su, soda, meşrubat) ve cam kavanozlar (renksiz, yeşil, kahverengi) | `DOA'ya uygun` |
| `2` | `metal` | Alüminyum içecek kutuları ve temiz teneke/metal konserve kutuları | `DOA'ya uygun` |
| `3` | `kagit-karton` | Kâğıt/karton kutular, süt-meyve suyu kartonları, mukavva ambalajlar, kâğıt poşet ve kâğıt bardaklar | `mavi kutuya` |
| — | *(yüksek enerji / sınıf dışı)* | Enerji skoru `E > esik` olan belirsiz veya 4 sınıf dışı nesneler (`ood`) | `emin değilim` |

### Sınır Durumu Etiketleme Kuralları
- **Kompozit / çok katmanlı ambalajlar** (cips poşeti, alüminyum folyo, sıkılabilir tüp, plastik-karton karışık kapaklar) 4 ana sınıfa konmaz; **`ood`** olarak ayrılır.
- **Plastik poşet, pipet, tek kullanımlık ince plastik bardak ve strafor** depozitolu PET şişe değildir; **`ood`** grubuna girer.
- **Sınıf adı yazımı:** `kagit_karton` ya da `kağıt-karton` değil, her zaman tireli ve ASCII **`kagit-karton`** kullanılır.

---

## 2. Dosya Adlandırma ve Klasör Kuralı (`K-17`, `K-18`)

Tüm görüntü adları hem `olcum/kontrol.py` (`^[a-z0-9_-]+$`) hem de `training/bolme.py` / `training/saha_foto_hazirla.py` kurallarına uymalıdır:

```text
<sinif>-<nesneid>_<n>.jpg
```

- **Regex sözleşmesi (`training/saha_foto_hazirla.py`):**
  `^(pet|cam|metal|kagit-karton|ood|zor)-([a-z0-9]+(?:-[a-z0-9]+)*)_([a-z0-9]+)$`
- **Nesne kimliği kuralı (`training/bolme.py`):** İlk `_` karakterinden önceki kısım (`<sinif>-<nesneid>`) fiziksel nesne kimliğidir. Bu nedenle sınıf adında ve nesne kodunda **alt çizgi (`_`) kullanılmaz**; alt çizgi yalnızca açı numarasını (`_1`, `_2`, `_3`, `_4`) ayırır.
- **Doğru örnekler:** `pet-001_1.jpg`, `pet-001_2.jpg`, `cam-016_3.jpg`, `metal-004_4.jpg`, `kagit-karton-012_1.jpg`, `ood-005_1.jpg`, `zor-003_2.jpg`.
- **Hatalı örnekler:** `kagit_karton-001_1.jpg` *(ilk `_` yüzünden nesne kimliği `kagit` olarak bozulur)*, `PET 01.JPG` *(büyük harf/boşluk)*, `şişe-1.jpg` *(Türkçe karakter)*.
- **Kimlik aralığı ayırma (çakışma önleme):**
  - Açık lisanslı TrashNet görselleri: `tn0001+` (`pet-tn0001_1.jpg`)
  - Açık lisanslı TACO görselleri: `tc<image_id>` (`cam-tc0010_1.jpg`)
  - 1. tur ışık kutusu çekimi (`G-12`): `001`–`015` (veya nesne sayısına göre devamı)
  - 2. tur ışık kutusu çekimi (`G-18`): `--baslangic-id` ile önceki turun son kimliğinin 1 fazlasından devam edilir (ör. `--baslangic-id 16`).
- **Klasör kuralı:**
  - Ham çekim aşamasında her fiziksel nesne kendi alt klasörüne konur: `ham/<sinif>/<nesne_klasoru>/*.jpg`
  - Temizlenmiş eğitim/doğrulama ve test setleri sınıf alt klasörlerinde tutulur: `<set>/<sinif>/<sinif>-<nesneid>_<n>.jpg`
  - **`ood/` ve `zor/` asla `test-seti/goruntuler/` içine konmaz (`K-19`)**; ayrı klasörlerde tutulur.

---

## 3. Işık Kutusu ve 4 Açı Çekim Protokolü (`G-09`, `G-12`, `G-18`)

### Düzenek ve Kamera Ayarları
1. **Sabit aydınlatma:** Işık kutusu içinde tek tip sabit LED ışık kullanılır; doğrudan parlama yaratan nokta ışık yerine difüzör (mat beyaz kâğıt/pleksi) tercih edilir.
2. **Arka plan:** Mat, desensiz tek renk zemin kullanılır (canlı demo arka plan farkı kapısı için bkz. [canli_tasarim.md](canli_tasarim.md)).
3. **Sabit kamera:** Kamera tripoda veya kutu üst/ön yuvasına sabitlenir; mümkünse otomatik pozlama (AE) ve otomatik beyaz dengesi (AWB) kilitlenir.
4. **Kadraj:** Nesne karenin merkezinde ve kadrajın yaklaşık `%40–%75`'ini kaplayacak şekilde yerleştirilir; kare içinde el, kol, yüz veya başka bir atık nesne bulunmaz.
5. **Çözünürlük ve kalite:** Kısa kenar **`≥ 224 px`** (önerilen `640–1024 px`), net odak, aşırı karanlık/patlak olmayan pozlama (`saha_foto_hazirla.py` ortalama parlaklık `15–248` denetimi).

### Fiziksel Nesne Başına 4 Açı Standardı
Aynı fiziksel nesne için en az **3**, hedef **4** farklı açı çekilir ve aynı `<sinif>-<nesneid>` önekiyle numaralandırılır:

| Açı kodu | Konum / Görünüm | Amaç |
|---|---|---|
| `_1` | Dik / ön yüz (etiket kameraya dönük) | Standart ön görünüm |
| `_2` | 90° döndürülmüş yan profil (etiket kısmen görünür) | Geometri ve siluet çeşitliliği |
| `_3` | 180° arka yüz veya yatay pozisyon | Etiketsiz/arka yüz genellemesi |
| `_4` | 30–45° eğik veya üstten çapraz açı | Kapak, taban, yansıma ve perspektif çeşitliliği |

### Çekim Hedefleri ve Öncelik
- **1. tur (`G-12`):** 4 ana sınıfta toplam `≥ 200` eğitim fotoğrafı (sınıf başı `≥ 15` farklı fiziksel nesne × `3–4` açı).
- **2. tur (`G-18`):** Toplam `≥ 400` eğitim/doğrulama + `~120` ayrı fiziksel nesneden kilitli test fotoğrafı.
- **Canlı demo (`G-28` / `K-36`):** Eğitim ve test setlerinde hiç yer almamış `8–10` yeni fiziksel nesne (4 ana sınıf + en az 1–2 OOD nesnesi) ayrı kutuda saklanır.
- **Sınıf önceliği (Model B analizi):** Açık lisanslı TACO eğitim setinde `cam` sınıfı yalnızca `13` eğitim örneğine sahip olduğundan ([egitim_raporu.json](egitim_raporu.json)), saha ışık kutusu çekimlerinde özellikle **şeffaf/renkli cam şişe ve kavanoz** çeşitliliğine öncelik verilmelidir.

---

## 4. EXIF Temizliği ve Gizlilik Kuralları (`K-44`, `K-45`, `K-46`)

- **Üstveri temizliği (`K-45`):** Ham telefon/kamera fotoğrafları doğrudan paylaşılmaz veya commit edilmez. `training/saha_foto_hazirla.py` yön bilgisini (`EXIF Orientation`) piksele işledikten sonra saf piksel kopyasıyla (`max_kenar=1024`, JPEG `quality=90`) yeniden kaydeder ve Pillow + ham JPEG segment taramasıyla (`APP1/Exif`, `APP1/XMP`, `APP13/IPTC`, `COM`) `0` üstveri kaldığını doğrular.
- **Biçim dönüşümü:** `.heic`/`.heif`/RAW dosyaları işlenmeden önce JPEG'e çevrilir.
- **Gizlilik (`K-44`, `K-46`):** Hiçbir fotoğrafta yüz, 18 yaş altı kişi, okunabilir kargo/adres etiketi, telefon, plaka veya kişisel bilgi bulunamaz. Düzenek fotoğrafı (`docs/duzenek.jpg`) da tekil modla temizlenir.
- **Tek komut hazırlama ve denetim:**

```bash
# 1) Düzenek fotoğrafı EXIF temizliği (G-09 / G-39)
python3 training/saha_foto_hazirla.py tekil ham_duzenek.jpg --cikti docs/duzenek.jpg

# 2) Toplu adlandırma ve EXIF temizliği (her nesne kendi alt klasöründe)
python3 training/saha_foto_hazirla.py hazirla ham-tur1/ --cikti temiz-tur1/
python3 training/saha_foto_hazirla.py hazirla ham-tur2/ --cikti temiz-tur2/ --baslangic-id 16

# 3) EXIF, ad kuralı, sınıf dengesi ve bolme.py yakın-kopya denetimi
python3 training/saha_foto_hazirla.py denetle temiz-tur1/ --tur g12
```

---

## 5. Zor Örnek ve OOD (Sınıf Dışı) Listesi (`G-19`, `K-19`)

Enerji eşiği kalibrasyonu (`G-27`, `G-34`) ve dayanıklılık raporlaması için iki ayrı değerlendirme grubu tanımlanır (ikisi de `test-seti/goruntuler/` dışında tutulur):

### Zor Örnekler (`zor/`, hedef `≥ 20` foto)
4 ana sınıftan birine ait olup sınıflandırması zor gerçek durumlar:
- Ezik, bükülmüş veya buruşturulmuş PET şişe ve alüminyum içecek kutuları
- Islak, buğulu veya su damlalı şeffaf PET ve cam yüzeyler
- Etiketi sökülmüş şeffaf PET şişe ile şeffaf cam şişe çiftleri
- Yoğun ışık yansımalı metal teneke ve koyu renkli cam şişeler
- Yırtık, ıslanmış veya ezilmiş karton/kâğıt ambalajlar

### 4 Sınıf Dışı / OOD Örnekleri (`ood/`, hedef `≥ 20–60` foto)
Modelin `"emin değilim"` kararı vermesi beklenen, ne depozitoya ne de saf mavi kutu kategorisine giren nesneler. Çekirdek fazındaki 60 saf TACO OOD görselinin ([veri_paketi_raporu.json](veri_paketi_raporu.json)) 10 kategorisi ve saha karşılıkları:

| OOD Kategorisi | Saha / Günlük Örnekler |
|---|---|
| `Crisp packet` | Cips, bisküvi, çikolata çok katmanlı metalize paketleri |
| `Single-use carrier bag` | Market naylon poşeti, şeffaf manav poşeti |
| `Disposable plastic cup` | Tek kullanımlık ince şeffaf/beyaz plastik bardak |
| `Plastic straw` | Plastik pipet, karıştırıcı |
| `Styrofoam piece` | Strafor köpük ambalaj parçası, köpük tabak |
| `Foam cup` | Köpük kahve/çay bardağı |
| `Aluminium foil` | Buruşuk alüminyum folyo, folyo yemek kabı |
| `Squeezable tube` | Diş macunu / krem / sos sıkılabilir kompozit tüp |
| `Rope & strings` | Ambalaj ipi, kargo şeridi, plastik bağ |
| `Food waste` | Meyve kabuğu, organik gıda artığı *(saha çekiminde kuru/temiz alternatifler: blister ilaç paketi, pil, ıslak mendil paketi, karton-plastik karışık kahve kapağı)* |

- **Saf OOD kuralı:** OOD fotoğrafının kadrajında `pet`, `cam`, `metal` veya `kagit-karton` sınıfından başka bir nesne bulunmaz.

---

## 6. Nesne-Grubu Bölme ve Veri Sızıntısı Stratejisi (`G-20`, `K-18`, `K-20`)

1. **Fiziksel nesne izolasyonu:** Aynı nesnenin (`<sinif>-<nesneid>`) tüm açıları aynı bölmeye (`train`, `val` veya `test`) gider; aynı fiziksel nesne iki bölmeye birden giremez.
2. **Kilitli test seti (`test-seti/goruntuler/`):** Jüri değerlendirmesi için 4×30 = `120` görsel kilitlidir (`K-15`, `≤ 500` sınırı içinde). Eğitim, hiperparametre seçimi ve eşik kalibrasyonu aşamalarında kilitli test setine **dokunulmaz** (`K-12`).
3. **Yakın-kopya denetimi (`dHash`, `Hamming <= 5`):** `training/bolme.py --kilitli-test` modu:
   - Havuz içi görsel yakın-kopya kümelerini (ör. TrashNet beyaz stüdyo arka plan gradyanından doğan 51 küme) Union-Find ile atomik bloklar halinde tutar,
   - `(kaynak, sınıf)` tabakalı `train`/`val` (`%85` / `%15`, `tohum=42`) ataması yapar,
   - `train`, `val`, `test` ve OOD setleri arasında `yakin_kopya_cift_sayisi == 0` ve `nesne_kimligi_cakismasi == 0` olduğunu doğrulayıp `val_nesne_kimlikleri` listesini [bolme_raporu.json](bolme_raporu.json) içine kilitler.
4. **Repo temizliği (`K-20`):** Üçüncü taraf eğitim/OOD görselleri repoya kopyalanmaz; `training/acik_veri_hazirla.py` veya ortak ekip arşiviyle yerel çalışma dizinine indirilir.

---

## 7. İlk Eğitim Reçetesi ve Model/TIDL Sözleşmesi (`G-13`, `G-26`, `K-08`, `K-26`)

Eğitim betiği `training/egit.py` bu reçeteyi birebir uygular ve sonuç özetini [egitim_raporu.json](egitim_raporu.json) içine kaydeder:

### Mimari ve Önişleme Sözleşmesi
- **Omurga:** `MobileNetV2` (`torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2`, lisans: **BSD-3-Clause**).
- **Sınıflandırıcı başlık:** `Dropout(p=0.3) -> Linear(1280, 4)` — çıkışta **`Softmax` / `LogSoftmax` / `Sigmoid` yoktur** (`K-08`; `src/karar.py` ham logit ister).
- **Önişleme (`K-26`):** Doğrulama ve çıkarımda `src/onisleme.py` ile bit-düzeyinde aynı (`Resize((224, 224), BILINEAR)` — `CenterCrop` yok, `/ 255.0`, ImageNet ortalama `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]`, `NCHW float32`, `atol <= 1e-6`).

### Veri Artırma ve Örnekleme
- **Eğitim artırmaları (stüdyo → saha alan uyumu):**
  - `RandomResizedCrop(224, scale=(0.60, 1.0), ratio=(0.75, 1.33), BILINEAR)`
  - `RandomHorizontalFlip(p=0.5)`, `RandomVerticalFlip(p=0.25)`
  - `RandomRotation(25°, p=0.6)`, `RandomPerspective(0.2, p=0.3)`
  - `ColorJitter(brightness=0.4, contrast=0.4, saturation=0.35, hue=0.08)`
  - `GaussianBlur(kernel_size=3, p=0.2)`, `RandomGrayscale(p=0.05)`, `RandomErasing(p=0.15)`
- **Sınıf ve kaynak dengesi:** `WeightedRandomSampler` ile her kaynak (`trashnet_egitim`, `taco_ek_egitim`) kendi içinde 4 sınıfa eşit ağırlık (`%25`) verir; toplam örneklemede saha verisine `%45`, stüdyo verisine `%55` pay ayrılır (`--saha-orani 0.45`).

### 2 Aşamalı İnce Ayar Hiperparametreleri (`tohum=42`)

| Aşama | Epoch | Dondurulan Katman | Optimize Edici & LR | Zamanlayıcı | Kayıp Fonksiyonu |
|---|---:|---|---|---|---|
| 1. Başlık ısıtma | `5` | `features[0..18]` (tüm gövde) | `AdamW(lr=1.5e-3, wd=5e-4)` | Sabit | `CrossEntropyLoss(label_smoothing=0.05)` |
| 2. Üst blok ince ayarı | `16` | `features[0..9]` (alt 10 blok) | `AdamW(govde=6e-5, baslik=2.4e-4, wd=5e-4)` | `CosineAnnealingLR(eta_min=1e-6)` | `CrossEntropyLoss(label_smoothing=0.05)` |

- **Yığın boyutu (`batch_size`):** `32`.
- **Alt 10 bloğu dondurma gerekçesi:** Tüm bloklar açıldığında eğitim havuzunun `%91`'ini oluşturan beyaz stüdyo arka planlı TrashNet görselleri, ImageNet ön eğitiminden gelen dış ortam yansıma/doku özelliklerini unutturup saha `val` başarımını düşürmektedir. Alt 10 bloğu sabit tutmak saha genellemesini korur.
- **Ağırlık seçimi:** Yalnızca kilitli `val` bölmesinde `0.55 * val_makro_f1 + 0.45 * val_saha_f1` skoru en yüksek epoch seçilir (`test-seti/` seçime dahil edilmez).

### ONNX, TIDL ve Kalibrasyon Kapıları
1. **ONNX ihracı (`K-08`):** `opset_version=13`, `do_constant_folding=True`, sabit giriş `(1, 3, 224, 224)` float32, çıkış `(1, 4)` ham logit (`Add`, `Clip`, `Constant`, `Conv`, `Flatten`, `Gemm`, `GlobalAveragePool`; `Softmax` yok), tek dosya `< 50 MB`.
2. **Sözleşme testi:** PR öncesi `python3 src/model_kontrol.py` **0 HATA** ve PyTorch↔ONNX farkı `< 1e-3` doğrulanır.
3. **TIDL INT8 PTQ (`G-29`, `G-31`, `K-09`, `K-11`):** SDK 11.0 (`rel_11_00`, `SOC=am67a`) ile 1 subgraph derlenir; FP32→INT8 doğruluk kaybı `≤ %1,5` olmalıdır.
4. **Belirsizlik kalibrasyonu (`G-27`, `G-34`, `K-12`):** Sıcaklık `T > 0` ve enerji eşiği `E = -T·logsumexp(logit / T)` yalnızca `val` logitleri (+ OOD seti) üzerinde kalibre edilip `model/esik.json` dosyasına yazılır.
5. **Ablasyon planı (`G-22` / `G-26`):** Model A (yalnız `trashnet_egitim`) ile Model B (`trashnet_egitim` + saha verisi) aynı `training/egit.py` reçetesi ve aynı kilitli `test-seti/` üzerinde karşılaştırılarak saha verisinin katkısı raporlanır.
