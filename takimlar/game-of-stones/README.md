# İnternetsiz DOA (Depozito) Ön Kabul Modülü

Atık kabı (pet, cam, metal, kâğıt-karton) fotoğrafını T3 Gemstone O1 üzerinde internetsiz sınıflandırıp "DOA'ya uygun", "mavi kutuya" ya da "emin değilim" kararı veren uç yapay zekâ modülü.

## Problem ve kullanım senaryosu

Depozito Yönetim Sistemi (DOA) kapsamında geri dönüşüm noktalarında kabın depozitolu ambalaj olup olmadığının hızlı ve internetsiz anlaşılması gerekir. Model 4 sınıf görür: `pet`, `cam`, `metal`, `kagit-karton`. Karar katmanı bunu kullanıcıya dönük üç karara çevirir:

| Model çıktısı | Kural (`src/karar.py`) | Karar | Gerekçe |
|---|---|---|---|
| `pet`, `cam`, `metal` | `E <= esik` | **DOA'ya uygun** | Depozito iade kapsamındaki ambalaj |
| `kagit-karton` | `E <= esik` | **mavi kutuya** | Depozitosuz geri dönüştürülebilir kâğıt/karton |
| Belirsiz / alışılmadık nesne | `E > esik` | **emin değilim** | Hatalı depozito kabulünü önlemek için insan/ikincil kontrol |

Çıkarım uçta yapılır: ağ bağlantısı olmayan toplama noktalarında çalışır, gecikme düşüktür, görüntü cihazdan çıkmaz.

## Donanım düzeneği

Ön eleme aşamasında fiziksel O1 kartı, ışık kutusu ya da sabit kamera düzeneği kullanılmamıştır. Modelin ölçülen bütün çıkarımları T3 Gemstone'un uzaktan erişim O1 kartında `TIDLExecutionProvider` ile koşar. Canlı demo arayüzü `src/canli.py` yerel bilgisayarda dizüstünün dahili USB kamerasıyla, oda ışığında ve düz, açık renkli bir zemin önünde çalıştırılır. Nesneler kameraya elle gösterilir. Ayrı aydınlatma ya da kamera sabitleme olmadığı için düzenek fotoğrafı eklenmemiştir. Fiziksel kart, ışık kutusu ve enerji ölçümü final aşamasına bırakılmıştır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. `numpy` ve `onnxruntime` (TIDL destekli) referans ortamda hazır gelir. O1 imajında `Pillow` olmadığı için `requirements.txt` yalnızca `pillow==12.3.0` kurar.

```bash
# Kurulum
pip install -r requirements.txt   # pillow==12.3.0
# model/model.onnx ve model/artifacts/ (TIDL) doğrudan repoda hazırdır

# Yerel deneme (kök dizinden değil, takım klasöründen)
bash degerlendir.sh

# Canlı demo, PC: kamera boş zemine bakarken başlatın, tarayıcıda http://localhost:8080 açın (docs/canli_tasarim.md)
python3 src/canli.py --kamera 0
# Canlı demo, O1 (TIDL; açılmazsa hata verir): tarayıcıda http://<kart-ip>:8080. cv2 kurulumu: docs/canli_tasarim.md
sudo bash -c 'source /opt/t3-edgeai-env && python3 src/canli.py --kamera /dev/video2 --tidl-zorunlu'

# test-seti/ ile değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim game-of-stones
```

## Model

- **Mimari:** `MobileNetV2` (`Dropout(0.3) -> Linear(1280, 4)`), giriş `224×224` (`NCHW float32`), 4 sınıf (`pet`, `cam`, `metal`, `kagit-karton`), Softmax'sız ham logit (`opset=13`).
- **Model biçimi:** ONNX (`model/model.onnx`, `8,48 MB`, PyTorch–ONNX maksimum fark `6.5e-06`); TI AM67A TIDL ile derlenmiş hızlandırıcı eserleri `model/artifacts/` altında (`5,86 MB` / `6.140.983 B`, `1 subgraph`, `tempDir` temiz).
- **Model dosyaları:** Hem `model/model.onnx` (`8,48 MB`) hem `model/artifacts/` (`5,86 MB`) 50 MB sınırının çok altında olduğu için doğrudan repoda tutulur (`model/indir.txt` gerekmez).
- **Görev türü:** Görüntü sınıflandırma (4 sınıf) + sıcaklık ölçekleme ve enerji skoruyla belirsizlik reddi.
- **Başarım metriği ve gerekçesi:** Birincil metrik 4-sınıf top-1 doğruluktur (`dogruluk`); kilitli `test-seti/` 4 sınıf × 30 = **120** örnekle tam dengeli olduğu için top-1 doğruluk doğrudan bilgilendiricidir. Tek bir ortalama skorun sınıf içi darboğazları (ör. şeffaf `cam`) gizlememesi için `src/degerlendir.py` (`sonuc.json` / `ayrinti.json`) ek olarak `makro_f1`, sınıf bazlı doğruluk, karışıklık matrisi, `"emin değilim"` oranı ve `kabul_edilenlerde_dogruluk` (seçici doğruluk) üretir. Gerçek depozito riskini ölçen 2'li DOA / mavi kutu karar doğruluğu (eşiksiz) ve yanlış DOA kabul oranı ise ayrı analiz raporlarında ([docs/ablasyon_raporu.md](docs/ablasyon_raporu.md), [docs/zor_ood_raporu.md](docs/zor_ood_raporu.md)) raporlanır. Örneği olmayan sınıflar makro-F1 ortalamasına katılmaz; okunamayan görüntüler atlanır ve `okunamayan_goruntu` ile sayılır.
- **Gecikme tanımı:** `gecikme_ort_ms` ve `gecikme_p95_ms` yalnızca `onnxruntime` `run()` çağrısının süresidir (önişleme ve görüntü okuma dahil değil; 5 ısınma çalıştırması ölçüme girmez); `fps = 1000 / gecikme_ort_ms`. Görüntü okuma + önişleme + çıkarımı kapsayan uçtan uca değerler `ek_metrikler` içinde `gecikme_uctan_uca_ort_ms`, `gecikme_uctan_uca_p95_ms` ve `fps_uctan_uca` olarak verilir. Karar katmanı süresi ölçülmez (ihmal edilebilir).
- **Eğitim verisi:** TrashNet (`MIT`, 2.390 temiz stüdyo görüntüsü), TACO (`CC BY 4.0 / CC`, 227 gerçek saha bbox kırpımı, `ODbL` hariç) ve `#34` kapsamında derlenen saha ek paketi (`saha_ek_v4`, `+54` `cam`, `+13` `pet`, yalnızca eğitime; `4` kendi çekimimiz, gerisi Wikimedia Commons, TrashNet++ ve TACO'dan açık lisanslı görseller; [docs/ek_veri_v4_raporu.json](docs/ek_veri_v4_raporu.json)) — toplam **2.291 eğitim / 393 doğrulama (`val`)** örneği. Ayrıca Outlier Exposure için değerlendirme OOD setleriyle `0` çakışmalı `146` sınıf dışı görsel kullanılmıştır. Üçüncü taraf eğitim verileri repoya kopyalanmaz, `training/acik_veri_hazirla.py` betiğiyle indirilir (`docs/veri_paketi_raporu.json`).
- **Test verisi:** `test-seti/goruntuler/<sinif>/` (`siniflar.txt` ile 4 sınıf × 30 = **120** kilitli TACO gerçek saha kırpımı: `92` TACO `CC BY 4.0` + `28` `CC (TACO)`, `0` `ODbL` / OpenLitterMap; tüm tekil lisans ve kaynak atıfları [test-seti/README.md](test-seti/README.md) içindedir). Eğitimde kullanılan `TrashNet` ve `taco_ek_egitim` ile `0 image_id` ve `0 dHash` yakın-kopya çakışması doğrulanmıştır.
- **Zor örnek ve OOD verisi (`K-19`):** `40` dengeli zor örnek (`4 × 10`, `2` `Broken glass` dahil; `20` `CC BY 4.0` + `20` `CC (TACO)`) ve `197` sınıf dışı OOD örneği (`60` saf TACO OOD, `10` kategori, kategori başı en fazla `8` + `137` TrashNet `trash` `MIT`). `test-seti/goruntuler/` içine konmaz; `training/zor_ornek_hazirla.py` ile yerel olarak üretilir ([docs/g19_zor_ve_ood_raporu.json](docs/g19_zor_ve_ood_raporu.json), [docs/zor_ood_raporu.md](docs/zor_ood_raporu.md)).

### Veri seti niteliği ve bölme özeti

| Bölme | Kaynak / Lisans | `pet` | `cam` | `metal` | `kagit-karton` | `ood` | Toplam | Repoda |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `trashnet_egitim` *(train / val)* | TrashNet (`MIT`) | 482 *(410/72)* | 501 *(426/75)* | 410 *(348/62)* | 997 *(847/150)* | — | **2.390** | Hayır |
| `taco_ek_egitim` *(train / val)* | TACO (`CC BY 4.0 / CC`, `ODbL` hariç) | 80 *(68/12)* | 15 *(13/2)* | 52 *(44/8)* | 80 *(68/12)* | — | **227** | Hayır |
| `saha_ek_v4` *(train / val)* | Kendi çekim (`4`) + Wikimedia Commons + TrashNet++ (`CC BY 4.0`) + TACO | 13 *(13/0)* | 54 *(54/0)* | — | — | — | **67** | Hayır |
| `saha_ek_v4_ood` *(Outlier Exposure, eğitim)* | Wikimedia Commons + TrashNet++ + TACO | — | — | — | — | 146 | **146** | Hayır |
| `kilitli_test_seti` | TACO (`92` `CC BY 4.0`, `28` `CC`) | 30 | 30 | 30 | 30 | — | **120** | Evet |
| `zor_ornekler` | TACO (`20` `CC BY 4.0`, `20` `CC`) | 10 | 10 | 10 | 10 | — | **40** | Hayır |
| `ood_seti` + `trashnet_ood` | TACO saf (`60`) + TrashNet (`137`) | — | — | — | — | 197 | **197** | Hayır |
| **Toplam** | **`0` `ODbL` / `NC` / `SA`** | **615** | **610** | **502** | **1.117** | **343** | **3.187** | — |

- **Doğrulama (`docs/veri_paketi_raporu.json`, `docs/bolme_raporu.json`, `docs/g19_zor_ve_ood_raporu.json`):** `0` `ODbL` / OpenLitterMap görseli, `0` EXIF/GPS üstverisi (`K-45`), `0` dosya adı kuralı hatası (`K-17`), bölmeler arası `0` `image_id` çakışması ve `0` çapraz `dHash <= 5` yakın-kopya çifti (`K-18`). Kilitli test ve zor örnekler görsel gizlilik açısından (`K-46`) incelenmiş; okunabilir kargo etiketi içeren TACO görselleri (`820`, `1151`) betikte kalıcı olarak dışlanmıştır. Çekim ve temizleme sözleşmesi [docs/cekim_protokolu.md](docs/cekim_protokolu.md), saha/O1 kurulum adımları [docs/saha_ve_o1_kurulum.md](docs/saha_ve_o1_kurulum.md), demo akışı [docs/video_senaryosu.md](docs/video_senaryosu.md) içindedir.
- **Bilinen veri sınırı:** `taco_ek_egitim` içinde `cam` yalnızca `13 train / 2 val` örneğe sahiptir (`0` `Glass jar`). Bu açığı kapatmak için `#34` kapsamında derlenen ek veri paketi ([docs/ek_veri_v4_raporu.json](docs/ek_veri_v4_raporu.json)) üretim modeli `Model B v3`'ün eğitimine eklenmiştir. Kilitli testte `cam` doğruluğu `%33,3`'ten `%53,3`'e çıkmış, yine de en zayıf sınıf olmaya devam etmektedir (bkz. *Bilinen sınırlar*).
- **Eğitim süreci:** Nesne-grubu bölme (`training/bolme.py`, `tohum=42`, 0 yakın-kopya) ve `src/onisleme.py` ile bit-birebir önişleme (`K-26 max_fark=0.0`). CUDA GPU ortamında toplam `1.335 sn` (`training/egit.py`): `5` epoch başlık ısıtma (`lr=1.5e-3`, `yigin=32`) + `16` epoch üst blok ince ayarı (`donuk_blok=10`, `lr_govde=6e-5`, `agirlik_azaltma=5e-4`, `label_smoothing=0.05`, `saha_orani=0.45`, dikey çevirme olasılığı `0.25`) ve Outlier Exposure (`ood_agirlik=0.05`, enerji marjı `(-4,0, -1,5)`). En iyi model (`ince ayar epoch 7`, `val dogruluk = %92,37`, `val makro_f1 = %91,05`) seçildi; ayrıntılar [docs/egitim_raporu_v3.json](docs/egitim_raporu_v3.json) içindedir. Önceki Model A / Model B eğitimleri [docs/egitim_raporu.json](docs/egitim_raporu.json) ve [docs/ablasyon_raporu.md](docs/ablasyon_raporu.md) içindedir.
- **Belirsizlik:** Sıcaklık ölçekleme (`T = 0.782`, FP32 `ECE: 0.0377 -> 0.0180`, O1 TIDL `ECE: 0.0345 -> 0.0170`) ve enerji skoru `E = -T·logsumexp(logit/T)` (`esik = -2.6968`, `%95` kapsam hedefi). Eşik yalnızca `val` setinde (`n=393`, `test-seti/` hariç) kalibre edildi, O1 16-bit TIDL `val` logitleriyle (`%94,91` kapsam, `%92,76` seçici doğruluk, `393/393` karar uyumu) doğrulandı ve `model/esik.json`'da kilitlendi ([docs/kalibrasyon_raporu.json](docs/kalibrasyon_raporu.json), [docs/guvenilirlik_egrisi.png](docs/guvenilirlik_egrisi.png)).
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` (`rel_11_00`, `SOC=am67a`, `onnxruntime_tidl 1.15.0`; O1'deki C7x firmware `11_00_00` ile uyum için **`11_00_06_00` araçları**, `11_00_08_00` ile derlenen ağ kartta reddedilir) ve `training/tidl_derle.py` ile `40` eğitim kalibrasyon karesi (`15` iterasyon) kullanılarak derlendi (`480 sn`, [docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json)). Kuantizasyon kıyaslaması Model B üzerinde yapıldı (`val n=393`, FP32 `%93,38`). v3 aynı seçilen modla derlendi ve host emülasyonunda FP32 ile `%100` top-1 uyumu verdi:
  - Saf INT8 (`tensor_bits=8`, `50` iter): `%87,79` (`-5,60` puan kayıp, `3,80 MB`) — iç kapı (`≤%1,50`) dışı.
  - Karma INT8 + 11 hassas katman 16-bit (`15` iter): `%91,86` (`-1,53` puan kayıp, `4,94 MB`) — iç kapı sınırında red.
  - **Tam 16-bit TI yedek modu (`tensor_bits=16`, `15` iter, seçilen):** **`%93,38`** (**`0,00` puan kayıp**, `%100,0` FP32 top-1 uyumu, O1 `11_00_06_00` derlemesi `5,86 MB`; ilk `11_00_08_00` ablasyon kaydı `5,89 MB`). v3 derlemesi: `5,86 MB` (`6.140.983 B`), test-seti host emülasyonu `%75,83` (FP32 ile aynı).
- **Hızlandırıcıda / CPU'da çalışan kısım:** `MobileNetV2` omurgasının tamamı (**`100 / 100` düğüm, `1` subgraph**) TI AM67A C7x DSP + MMA hızlandırıcısına derlenmiştir (**`CPU: 0` düğüm**). Yalnızca görüntü okuma, önişleme (`src/onisleme.py`) ve karar katmanı (`src/karar.py`) CPU'dadır. Değerlendirme, hızlandırıcı kullanımını `ek_metrikler.tidl_kullanildi` (`1.0`) ile raporlar.
- **Hazır model kullanıldıysa:** `torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2` (`torchvision`, **BSD-3-Clause** lisansı) başlangıç ağırlıkları olarak kullanılıp kendi veri setimizle ince ayar yapılmıştır.

## Sonuçlar

> **Ölçüm tutarlılığı notu (`K-25`):** Aşağıdaki ilk tablo yalnızca T3 Gemstone O1 kartında `sudo python3 olcum/calistir.py --takim game-of-stones` ile alınacak resmî `sonuc.json` değerlerine ayrılmıştır. PC CPU veya host-emülasyon ön ölçümleri ayrı alt tablolarda ortam etiketiyle verilmiştir.

### Resmî O1 ölçümü (`test-seti/`, `n = 120`, `G-36` / `G-41`)

Uzaktan T3 Gemstone O1 (`o1-01`) üzerinde temiz `git clone` ile `sudo python3 olcum/calistir.py --takim game-of-stones` koşusu (`20261219-223409`, commit `7230ae1`, `Model B v3`) **`basarili`** (`commit_disi_degisiklik: false`) tamamlanmıştır ([docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json)):

| Metrik (`sonuc.json` / `ayrinti.json`) | Değer (`O1 TIDL`, `o1-01`) |
|---|---|
| Sağlayıcı / `tidl_kullanildi` | `TIDLExecutionProvider` / **`1.0`** *(1 subgraph, `100/100` C7x)* |
| Sıcaklık (`T`) / Enerji eşiği (`esik`) | **`0,782`** / **`-2,6968`** *(O1 TIDL `val` doğrulamalı `model/esik.json`)* |
| Doğruluk (top-1, `metrik_degeri`) | **`%75,83`** *(91/120)* |
| Makro-F1 (`ek_metrikler.makro_f1`) | **`%75,57`** |
| "Emin değilim" oranı / kabul edilenlerde doğruluk | **`%35,00`** *(42/120)* / **`%82,05`** *(64/78)* |
| FPS (`fps`) / Uçtan uca FPS (`fps_uctan_uca`) | **`130,14`** / **`32,93`** |
| Gecikme ortalama / p95 (ms, `oturum.run`) | **`7,68 ms`** / **`8,00 ms`** |
| Uçtan uca gecikme ortalama / p95 (ms) | **`30,37 ms`** / **`43,02 ms`** |

*(Not: Resmî `dogruluk` red kararından bağımsız top-1 tahmini sayar; `"emin değilim"` kararı ayrıca raporlanır. Sınıf bazlı doğruluk: `pet` `%76,7`, `cam` `%53,3`, `metal` `%80,0`, `kagit-karton` `%93,3`. Önceki Model B resmî koşusu: `20261217-175039`, `o1-02`, `%72,50`, `131,31` FPS.)*

### Model A / Model B / Model B v3 ablasyonu (`test-seti/`, `n = 120`, `FP32 CPU`, `esik=null`)

Yalnızca temiz stüdyo verisi (**Model A: TrashNet**), gerçek saha kırpımları eklenmiş model (**Model B: TrashNet + 193 TACO**) ve saha ek paketi + Outlier Exposure eklenmiş üretim modeli (**Model B v3**) aynı `training/egit.py` kodu, K2 bölmesi ([docs/bolme_raporu.json](docs/bolme_raporu.json)) ve `tohum=42` ile karşılaştırılmıştır (ayrıntılar: [docs/ablasyon_raporu.md](docs/ablasyon_raporu.md), [docs/egitim_raporu_v3.json](docs/egitim_raporu_v3.json)):

| Metrik | Model A *(yalnız TrashNet)* | Model B *(TrashNet + 193 TACO)* | **Model B v3** *(+ saha ek + OE)* | Fark (`v3 − B`) |
|---|---:|---:|---:|---:|
| **Top-1 Doğruluk (`dogruluk`)** | %60,83 *(73/120)* | %72,50 *(87/120)* | **%75,83** *(91/120)* | **+3,33 puan** |
| **Makro-F1 (`makro_f1`)** | %56,34 | %70,85 | **%75,57** | **+4,72 puan** |
| **DOA / Mavi Kutu Karar Doğruluğu *(2'li, eşiksiz)*** | %78,33 *(94/120)* | %91,67 *(110/120)* | **%94,17** *(113/120)* | **+2,50 puan** |
| `pet` / `cam` / `metal` / `kagit-karton` | %70,0 / %13,3 / %70,0 / %90,0 | %83,3 / %33,3 / %80,0 / %93,3 | **%76,7 / %53,3 / %80,0 / %93,3** | -6,7 / **+20,0** / 0,0 / 0,0 |

*(Not: v3'te `val` doğruluğu `%93,38`'den `%92,37`'ye düşmüş, kilitli testte ise `+3,33` puan artmıştır. Model seçimi `val` üzerinden yapılmış, test seti seçimde kullanılmamıştır (`K-12`). `pet` sınıfındaki `-6,7` puanlık düşüş (`25/30` → `23/30`), `cam` ağırlıklı ek verinin karar sınırını kaydırmasıyla `pet` örneklerinin `4`'ünün `cam` olarak tahmin edilmesinden kaynaklanır (Model B'de `0`). Ters yönde `cam` → `pet` karışması `16`'dan `11`'e inmiştir ve `cam`'ın en zayıf sınıf kalmasının ana nedenidir.)*

### TIDL vs. yalnız CPU karşılaştırması ve katman ayrımı (`K-14` — gerçek O1)

Uzaktan T3 Gemstone O1 (`o1-01`, C7x firmware `11_00_00`, `tidl_tools 11_00_06_00`) üzerinde `training/o1_dogrula.py` (`G-31` / `G-36`) ile alınan `Model B v3` gerçek kart ölçümleri ([docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json)):

| Küme | Sağlayıcı / Mod | Ortam | Doğruluk | Makro-F1 | Ort. Gecikme (ms) | P95 (ms) | FPS | Katman (`C7x / CPU`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `test-seti/` *(n=120)* | CPU (`FP32`) | Host referans *(esik=null)* | %75,83 | %75,57 | — | — | — | `0 / 100` |
| `test-seti/` *(n=120)* | TIDL (`16-bit`) | Host emülasyonu *(esik=null)* | %75,83 | %75,57 | — | — | — | `100 / 0` (`1` subgraph) |
| `test-seti/` *(n=120)* | CPU (`CPUExecutionProvider`) | **O1 kartı (gerçek)** | %75,83 | %75,57 | `193,27` | `275,08` | `5,17` | `0 / 100` |
| `test-seti/` *(n=120)* | TIDL (`TIDLExecutionProvider`) | **O1 kartı (gerçek)** | **%75,83** | **%75,57** | **`7,68`** | **`7,92`** | **`130,14`** | **`100 / 0` (`1` subgraph)** |
| `K2 val` *(n=393)* | CPU (`CPUExecutionProvider`) | **O1 kartı (gerçek)** | %92,37 | %91,05 | `194,72` | `276,49` | `5,14` | `0 / 100` |
| `K2 val` *(n=393)* | TIDL (`TIDLExecutionProvider`) | **O1 kartı (gerçek)** | **%92,37** | **%91,05** | **`7,69`** | **`7,94`** | **`130,10`** | **`100 / 0` (`1` subgraph)** |

- **O1 hız kazanımı (TIDL / CPU):** `test-seti/` (`n=120`) üzerinde **`25,15×`** (`193,27 / 7,68 ms`), `K2 val` (`n=393`) üzerinde **`25,33×`** (`194,72 / 7,69 ms`). Her iki kümede de CPU–TIDL **top-1 uyumu `%100,0`** ve doğruluk farkı **`0,00`** puandır (test maksimum logit farkı `0,077`). *(Canlı demo `src/canli.py --tidl-zorunlu` Model B ile O1'de kırpma ve önişleme dahil ortalama `29,1 ms` / `p95: 29,4 ms` ile doğrulandı. v3 aynı mimari ve aynı derleme ayarlarını kullanır.)*
- *(Not: v3'te host FP32, host TIDL emülasyonu, O1 CPU ve O1 TIDL dört ortamın hepsi kilitli testte aynı `%75,83` sonucunu verir.)*

### Kalibrasyon ve risk–kapsam eğrisi (`K2 val`, `n = 393`, `K-12`)

Kilitli `test-seti/`'ne dokunulmadan yalnızca `val` logitleriyle (`training/kalibre.py`) sıcaklık `T = 1,00 → 0,782`, FP32 `ECE = %3,77 → %1,80` (`NLL: 0,2346 → 0,2234`) değerlerine indirilmiş ve `%95` `val` kapsam hedefiyle `esik = -2,6968` seçilmiştir ([docs/kalibrasyon_raporu.json](docs/kalibrasyon_raporu.json)). Aynı eşik gerçek O1 `TIDLExecutionProvider` (`16-bit`) `val` logitleri (`n=393`) üzerinde doğrulandığında `ECE = %3,45 → %1,70` (`NLL: 0,2337 → 0,2229`), **`%94,91` kapsam (`373/393`)** ve **`%92,76` kabul doğruluğu** vermiştir. Serbest yeniden kalibrasyonla (`T=0,7851`, `esik=-2,6992`) `393/393` karar uyumu sağlandığı için `model/esik.json` değiştirilmeden kilitlenmiştir. Kilitli `test-seti/` (`120` TACO saha kırpımı) üzerinde alan kayması ve `cam` sınıfındaki düşük güven nedeniyle `"emin değilim"` oranı `%35,00` (`42/120`), kabul edilenlerdeki doğruluk ise `%82,05` (`64/78`, `+6,22` puan) olmuştur. `K-12` gereği eşik test setine göre ayarlanmaz.

![Model B v3 sıcaklık kalibrasyonu ve risk–kapsam eğrisi](docs/guvenilirlik_egrisi.png)

### Zor örnek ve 4 sınıf dışı (OOD) analizi (`K-19`, `FP32 CPU`, `Model B v3`, `T=0,782`)

Tüm örnekler `test-seti/goruntuler/` dışındadır. OOD satırları kilitli `esik=-2,6968` (`val95`) ile hesaplanmıştır ([docs/zor_ood_raporu.md](docs/zor_ood_raporu.md)). Zor örnek satırı daha sıkı `val90` eşiğiyle (`esik=-3,0593`) alınmıştır ([docs/zor_ood_v3_val90.md](docs/zor_ood_v3_val90.md)). Kilitli eşikte zor örnek red oranı bundan daha düşük olur.

| Küme | Adet | Ham 4-Sınıf Doğruluk | Red (`emin değilim`) | Kabul Doğruluğu | Yanlış DOA Kabulü | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| G-19 Zor Örnekler *(TACO, `val90` eşiği)* | 40 | %62,50 *(DOA %80,00)* | %62,50 *(25/40)* | **%93,33** | — | `0,8613` *(hata)* |
| `ood_seti` *(saf TACO OOD, `val95` eşiği)* | 60 | — | **%90,00** *(54/60)* | — | **%5,00** *(3/60)* | `0,9715` *(ID/OOD)* |
| `trashnet_ood` *(TrashNet `trash`, `val95` eşiği)* | 137 | — | %24,09 *(33/137)* | — | %27,01 *(37/137)* | `0,8182` *(ID/OOD)* |
| **Birleşik OOD** *(`val95` eşiği)* | **197** | — | **%44,16** *(87/197)* | — | **%20,30** *(40/197)* | **`0,8649`** *(ID/OOD)* |

- Gerçek saha OOD'si (`ood_seti`) için Outlier Exposure etkili olmuştur: yanlış DOA kabulü Model B'deki `%16,67`'den `%5,00`'e inmiş, AUROC `0,67`'den `0,97`'ye çıkmıştır. Stüdyo tipi TrashNet `trash` görüntülerinde ise red oranı düşük kalmaktadır (bkz. *Bilinen sınırlar*). Kırık cam (`Broken glass`) zor örnekleri `val90` eşiğinde `2/2` reddedilmiştir.

### Bilinen sınırlar

- **Alan kayması:** `val` doğruluğu `%92,37`, kilitli test doğruluğu `%75,83`'tür. Test seti tamamen TACO gerçek saha kırpımlarından oluşur ve eğitim verisinin çoğu temiz stüdyo görüntüsüdür. Bu fark bilinçli olarak eşik veya model seçimiyle kapatılmamıştır (`K-12`).
- **`cam` sınıfı:** Kilitli testte `%53,3` ile en zayıf sınıftır, `cam` örneklerinin `11/30`'u `pet` olarak tahmin edilir. Şeffaf PET ile şeffaf cam şişe görsel olarak çok yakındır. İkisi de DOA'ya uygun olduğundan bu hata 2'li DOA kararını bozmaz.
- **TrashNet tipi OOD:** Kilitli eşikte `trashnet_ood` örneklerinin `%27,01`'i yanlışlıkla DOA'ya kabul edilir. Saha tipi OOD'de (`ood_seti`) bu oran `%5,00`'dir.

### Çıkarım başına enerji ölçümü (`G-35` / `K-30`)

Ön eleme aşamasında fiziksel T3 Gemstone O1 kartı ve haricî USB-C güç ölçer zorunlu olmadığı (`community.t3gemstone.org` resmî geliştirici teyidi, 17 Aralık; bkz. `#3`, `#35`) için fiziksel watt/mJ ölçümü final aşamasına bırakılmıştır. Fiziksel kart elde edildiğinde `training/enerji_olcum_raporla.py` betiğiyle doldurulacaktır.

## Demo videosu

- [YouTube canlı demo videosu (liste dışı, 49 sn)](https://youtu.be/QsnddE-J-sc) — `src/canli.py` yerel USB kamera arayüzüyle 4 sınıf (`pet`, `cam`, `metal`, `kagit-karton`) ve belirsizlik reddi (`emin değilim`) canlı gösterimi. Resmî T3 Gemstone O1 (`TIDLExecutionProvider`, `%75,83`, `130,14 FPS`, `7,68 ms`) doğrulama ölçümleri yukarıdaki *Sonuçlar* bölümünde ve [docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json) içindedir.

## Bu yarışmadaki katkı

Proje, Depozito Yönetim Sistemi (DOA) ön kabul noktalarında düşük maliyetli ve internetsiz çalışacak şekilde bu yarışma için geliştirilmiştir. Katkımız dört temel noktada toplanır: (1) yalnızca açık ve uyumlu lisanslı (`MIT`, `CC BY 2.0–4.0 / CC`, `CC0` / kamu malı; `0` `ODbL` / `NC` / `SA`) görüntülerle ve az sayıda kendi saha çekimimizle eğitilmiş, nesne-grubu bölme ve yakın-kopya denetiminden geçmiş tekrarlanabilir 4 sınıflı (`pet`, `cam`, `metal`, `kagit-karton`) sınıflandırma boru hattı; (2) hatalı depozito kabulünü sınırlamak için `val` setinde sıcaklık ölçekleme (`T = 0,782`), Outlier Exposure ve enerji skoru eşiği (`esik = -2,6968`) kullanan 3 kararlı (`DOA'ya uygun`, `mavi kutuya`, `emin değilim`) red katmanı; (3) T3 Gemstone O1 (`TI AM67A`) üzerinde `MobileNetV2` omurgasının tamamını (`100/100` düğüm, `1` subgraph) C7x/MMA hızlandırıcısına `16-bit` yedek modla (`11_00_06_00` araçları, C7x firmware `11_00_00` uyumlu) aktaran ve doğruluk kaybı olmadan (`%100` top-1 uyumu) kilitli test setinde `7,68 ms` (`~130 FPS`, O1 CPU `193,27 ms`'ye göre `~25,2×` hızlanma; [docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json)) ile çalışan hızlandırma paketi; (4) ekran/X11 gerektirmeyen, boş-kutu fark kapısı, otomatik nesne kutusu kırpması ve çoğunluk oylamasıyla çalışan çevrimdışı yerel web arayüzü ([src/canli.py](src/canli.py)).

## Kullanılan yapay zekâ araçları

Claude Code (Anthropic) ve Google Antigravity: repo iskeleti, değerlendirme/bölme/TIDL derleme ve birim test betiklerinin geliştirilmesine yardımcı olarak kullanılmıştır. Tüm kodlar ekip tarafından incelenir, CI/SonarCloud denetimlerinden geçirilir ve T3 Gemstone O1 üzerinde test edilir.

## Takım ve lisans

- **Takım:** `game-of-stones`
- **Takım Kaptanı:** `@ebubekirrcihangirr6060` (`KAP` / `REPO`)
- **Üyeler (görev dağılımı):** `@ebubekirrcihangirr6060` (kaptan, repo/CI ve TIDL derleme), `@GaziFe` (model eğitimi, ablasyon ve metrik/kalibrasyon), `@muhammedeminalan` (canlı yerel web demosu), `@Apoxtr` (donanım, saha veri paketi ve enerji ölçümü), `@Kadircelik-stack` (dokümantasyon ve başvuru). *(Kişisel veri kuralı gereği gerçek ad-soyad yazılmaz.)*
- **Danışman:** Akademik danışman (bilimsel metodoloji, ablasyon/kuantizasyon onayı ve son okuma; kişisel veri kuralı gereği ad-soyad yazılmaz).
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - TrashNet (Gary Thung & Mindy Yang, [github.com/garythung/trashnet](https://github.com/garythung/trashnet), `MIT`): yalnızca indirme betiğiyle alınır (`training/acik_veri_hazirla.py` / `training/veri_hazirla.py`), repoya kopyalanmaz.
  - TACO (Pedro F. Proença & Pedro Simões, [arXiv:2003.06975](https://arxiv.org/abs/2003.06975), [pedropro/TACO](https://github.com/pedropro/TACO), kod MIT / veri seti ve etiketler [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)): `ODbL` (OpenLitterMap) ve `NC`/`SA` görselleri dışlanarak yalnızca `img.tacodataset.org` üzerindeki `CC BY 4.0` / `CC` görselleri kullanılır; eğitim/OOD kırpımları yalnızca `training/acik_veri_hazirla.py` ile indirilir, kilitli 120 test görselinin tekil lisans ve kaynak atıfları [test-seti/README.md](test-seti/README.md) içindedir.
  - Saha ek paketi `saha_ek_v4` ([docs/ek_veri_v4_raporu.json](docs/ek_veri_v4_raporu.json)): Wikimedia Commons (`CC BY 2.0 / 2.5 / 3.0 / 4.0`, `CC0`, kamu malı), TrashNet++ ([doi:10.17632/mr67c82zw7.2](https://doi.org/10.17632/mr67c82zw7.2), `CC BY 4.0`), TACO (`CC BY 4.0 / CC`) ve `4` kendi çekimimiz (`MIT`); lisans dağılımı raporda, görseller repoya kopyalanmaz.
  - `MobileNetV2` ImageNet ağırlıkları (`torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2`): **BSD-3-Clause** (`pytorch/vision`).
  - ONNX Runtime (`MIT`), NumPy (`BSD-3-Clause`), Pillow (`HPND`), OpenCV (`Apache-2.0`, yalnızca canlı demo), TI Edge AI / TIDL (TI lisansı, kartla gelir).
