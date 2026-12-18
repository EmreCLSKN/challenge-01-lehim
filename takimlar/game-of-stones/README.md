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

TODO: kamera modeli ve bağlantısı (USB / MIPI CSI), ışık kutusu ölçüleri ve aydınlatma, arka plan. Fotoğraf: `docs/duzenek.jpg` (çekilince eklenecek).

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama internet bağlantısı olmadan çalışır. `numpy` ve `onnxruntime` (TIDL destekli) referans ortamda hazır gelir. O1 imajında `Pillow` olmadığı için `requirements.txt` yalnızca `pillow==12.3.0` kurar.

```bash
# Kurulum
pip install -r requirements.txt   # pillow==12.3.0
# model/model.onnx ve model/artifacts/ (TIDL) doğrudan repoda hazırdır

# Yerel deneme (kök dizinden değil, takım klasöründen)
bash degerlendir.sh

# Canlı demo, PC: boş ışık kutusuyla başlatın, tarayıcıda http://localhost:8080 açın (docs/canli_tasarim.md)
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
- **Eğitim verisi:** TrashNet (`MIT`, 2.390 temiz stüdyo görüntüsü) ve TACO (`CC BY 4.0 / CC`, 227 gerçek saha bbox kırpımı, `ODbL` hariç) — toplam **2.224 eğitim / 393 doğrulama (`val`)** örneği (`docs/bolme_raporu.json`). Üçüncü taraf eğitim verileri repoya kopyalanmaz, `training/acik_veri_hazirla.py` betiğiyle indirilir (`docs/veri_paketi_raporu.json`).
- **Test verisi:** `test-seti/goruntuler/<sinif>/` (`siniflar.txt` ile 4 sınıf × 30 = **120** kilitli TACO gerçek saha kırpımı: `92` TACO `CC BY 4.0` + `28` `CC (TACO)`, `0` `ODbL` / OpenLitterMap; tüm tekil lisans ve kaynak atıfları [test-seti/README.md](test-seti/README.md) içindedir). Eğitimde kullanılan `TrashNet` ve `taco_ek_egitim` ile `0 image_id` ve `0 dHash` yakın-kopya çakışması doğrulanmıştır.
- **Zor örnek ve OOD verisi (`K-19`):** `40` dengeli zor örnek (`4 × 10`, `2` `Broken glass` dahil; `20` `CC BY 4.0` + `20` `CC (TACO)`) ve `197` sınıf dışı OOD örneği (`60` saf TACO OOD, `10` kategori, kategori başı en fazla `8` + `137` TrashNet `trash` `MIT`). `test-seti/goruntuler/` içine konmaz; `training/zor_ornek_hazirla.py` ile yerel olarak üretilir ([docs/g19_zor_ve_ood_raporu.json](docs/g19_zor_ve_ood_raporu.json), [docs/zor_ood_raporu.md](docs/zor_ood_raporu.md)).

### Veri seti niteliği ve bölme özeti

| Bölme | Kaynak / Lisans | `pet` | `cam` | `metal` | `kagit-karton` | `ood` | Toplam | Repoda |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `trashnet_egitim` *(train / val)* | TrashNet (`MIT`) | 482 *(410/72)* | 501 *(426/75)* | 410 *(348/62)* | 997 *(847/150)* | — | **2.390** | Hayır |
| `taco_ek_egitim` *(train / val)* | TACO (`CC BY 4.0 / CC`, `ODbL` hariç) | 80 *(68/12)* | 15 *(13/2)* | 52 *(44/8)* | 80 *(68/12)* | — | **227** | Hayır |
| `kilitli_test_seti` | TACO (`92` `CC BY 4.0`, `28` `CC`) | 30 | 30 | 30 | 30 | — | **120** | Evet |
| `zor_ornekler` | TACO (`20` `CC BY 4.0`, `20` `CC`) | 10 | 10 | 10 | 10 | — | **40** | Hayır |
| `ood_seti` + `trashnet_ood` | TACO saf (`60`) + TrashNet (`137`) | — | — | — | — | 197 | **197** | Hayır |
| **Toplam** | **`0` `ODbL` / `NC` / `SA`** | **602** | **556** | **502** | **1.117** | **197** | **2.974** | — |

- **Doğrulama (`docs/veri_paketi_raporu.json`, `docs/bolme_raporu.json`, `docs/g19_zor_ve_ood_raporu.json`):** `0` `ODbL` / OpenLitterMap görseli, `0` EXIF/GPS üstverisi (`K-45`), `0` dosya adı kuralı hatası (`K-17`), bölmeler arası `0` `image_id` çakışması ve `0` çapraz `dHash <= 5` yakın-kopya çifti (`K-18`). Kilitli test ve zor örnekler görsel gizlilik açısından (`K-46`) incelenmiş; okunabilir kargo etiketi içeren TACO görselleri (`820`, `1151`) betikte kalıcı olarak dışlanmıştır. Çekim ve temizleme sözleşmesi [docs/cekim_protokolu.md](docs/cekim_protokolu.md), saha/O1 kurulum adımları [docs/saha_ve_o1_kurulum.md](docs/saha_ve_o1_kurulum.md), demo akışı [docs/video_senaryosu.md](docs/video_senaryosu.md) içindedir.
- **Bilinen veri sınırı:** `taco_ek_egitim` içinde `cam` yalnızca `13 train / 2 val` örneğe sahiptir (`0` `Glass jar`). `#34` kapsamında kendi saha çekimimiz + açık lisanslı kaynaklarla hazırlanan ve doğrulanan ek veri paketi ([docs/ek_veri_v4_raporu.json](docs/ek_veri_v4_raporu.json)) yalnızca doğrulama (`val`), `cam` kalibrasyonu ve kilitli testte net iyileşme sağlarsa (`K-12`) yeni bir model sürümü olarak devreye alınacaktır.
- **Eğitim süreci:** Nesne-grubu bölme (`training/bolme.py`, `tohum=42`, 0 yakın-kopya) ve `src/onisleme.py` ile bit-birebir önişleme (`K-26 max_fark=0.0`). CUDA GPU ortamında toplam `270 sn` (`training/egit.py`): `5` epoch başlık ısıtma (`lr=1.5e-3`, `yigin=32`) + `16` epoch üst blok ince ayarı (`donuk_blok=10`, `lr_govde=6e-5`, `agirlik_azaltma=5e-4`, `label_smoothing=0.05`, `saha_orani=0.45`). En iyi model (`epoch 11`, `val dogruluk = %93,38`, `val makro_f1 = %92,27`) seçildi; ayrıntılar [docs/egitim_raporu.json](docs/egitim_raporu.json) ve [docs/ablasyon_raporu.md](docs/ablasyon_raporu.md) içindedir.
- **Belirsizlik:** Sıcaklık ölçekleme (`T = 0.757`, FP32 `ECE: 0.0491 -> 0.0284`, O1 TIDL `ECE: 0.0484 -> 0.0255`) ve enerji skoru `E = -T·logsumexp(logit/T)` (`esik = -1.0159`, `%90` kapsam hedefi); yalnızca `val` setinde (`n=393`, `test-seti/` hariç) kalibre edilip O1 16-bit TIDL `val` logitleriyle (`%90,08` kapsam, `%95,48` seçici doğruluk, `392/393` karar uyumu) doğrulanarak `model/esik.json`'da kilitlenmiştir ([docs/kalibrasyon_raporu.json](docs/kalibrasyon_raporu.json), [docs/guvenilirlik_egrisi.png](docs/guvenilirlik_egrisi.png)).
- **Hızlandırıcıya derleme:** TI `edgeai-tidl-tools` (`rel_11_00`, `SOC=am67a`, `onnxruntime_tidl 1.15.0`; O1'deki C7x firmware `11_00_00` ile uyum için **`11_00_06_00` araçları**, `11_00_08_00` ile derlenen ağ kartta reddedilir) ve `training/tidl_derle.py` ile `40` eğitim kalibrasyon karesi (`15` iterasyon) kullanılarak derlendi (`434 sn`, [docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json)). Kuantizasyon kıyaslaması (`val n=393`, FP32 `%93,38`):
  - Saf INT8 (`tensor_bits=8`, `50` iter): `%87,79` (`-5,60` puan kayıp, `3,80 MB`) — iç kapı (`≤%1,50`) dışı.
  - Karma INT8 + 11 hassas katman 16-bit (`15` iter): `%91,86` (`-1,53` puan kayıp, `4,94 MB`) — iç kapı sınırında red.
  - **Tam 16-bit TI yedek modu (`tensor_bits=16`, `15` iter, seçilen):** **`%93,38`** (**`0,00` puan kayıp**, `%100,0` FP32 top-1 uyumu, O1 `11_00_06_00` derlemesi `5,86 MB`; ilk `11_00_08_00` ablasyon kaydı `5,89 MB`).
- **Hızlandırıcıda / CPU'da çalışan kısım:** `MobileNetV2` omurgasının tamamı (**`100 / 100` düğüm, `1` subgraph**) TI AM67A C7x DSP + MMA hızlandırıcısına derlenmiştir (**`CPU: 0` düğüm**). Yalnızca görüntü okuma, önişleme (`src/onisleme.py`) ve karar katmanı (`src/karar.py`) CPU'dadır. Değerlendirme, hızlandırıcı kullanımını `ek_metrikler.tidl_kullanildi` (`1.0`) ile raporlar.
- **Hazır model kullanıldıysa:** `torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2` (`torchvision`, **BSD-3-Clause** lisansı) başlangıç ağırlıkları olarak kullanılıp kendi veri setimizle ince ayar yapılmıştır.

## Sonuçlar

> **Ölçüm tutarlılığı notu (`K-25`):** Aşağıdaki ilk tablo yalnızca T3 Gemstone O1 kartında `sudo python3 olcum/calistir.py --takim game-of-stones` ile alınacak resmî `sonuc.json` değerlerine ayrılmıştır. PC CPU veya host-emülasyon ön ölçümleri ayrı alt tablolarda ortam etiketiyle verilmiştir.

### Resmî O1 ölçümü (`test-seti/`, `n = 120`, `G-36` / `G-41`)

Uzaktan T3 Gemstone O1 (`o1-02`) üzerinde temiz `git clone` ile `sudo python3 olcum/calistir.py --takim game-of-stones` koşusu (`20261217-175039`) **`basarili`** (`commit_disi_degisiklik: false`) tamamlanmıştır (PR `#78`, [docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json)):

| Metrik (`sonuc.json` / `ayrinti.json`) | Değer (`O1 TIDL`, `o1-02`) |
|---|---|
| Sağlayıcı / `tidl_kullanildi` | `TIDLExecutionProvider` / **`1.0`** *(1 subgraph, `100/100` C7x)* |
| Sıcaklık (`T`) / Enerji eşiği (`esik`) | **`0,757`** / **`-1,0159`** *(`ayrinti.json`; O1 TIDL `val` doğrulamalı `model/esik.json`)* |
| Doğruluk (top-1, `metrik_degeri`) | **`%72,50`** *(87/120)* |
| Makro-F1 (`ek_metrikler.makro_f1`) | **`%70,72`** |
| "Emin değilim" oranı / kabul edilenlerde doğruluk | **`%33,33`** *(40/120)* / **`%81,25`** *(65/80)* |
| FPS (`fps`) / Uçtan uca FPS (`fps_uctan_uca`) | **`131,31`** / **`33,22`** |
| Gecikme ortalama / p95 (ms, `oturum.run`) | **`7,62 ms`** / **`7,70 ms`** |
| Uçtan uca gecikme ortalama / p95 (ms) | **`30,11 ms`** / **`42,84 ms`** |

*(Not: `sonuc.json` içindeki `fps = 131,31` ham ortalama çıkarım süresinden [`7,6155 ms`] doğrudan hesaplanır; [docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json) içindeki 2 ondalıklı `7,62 ms` özetinden türetilen değer `131,23` FPS'tir.)*

### Model A vs. Model B ablasyonu (`test-seti/`, `n = 120`, `FP32 CPU`, `esik=null`)

Yalnızca temiz stüdyo verisi (**Model A: TrashNet**) ile gerçek saha kırpımları eklenmiş üretim modeli (**Model B: TrashNet + 193 TACO**) birebir aynı `training/egit.py` kodu, K2 bölmesi ([docs/bolme_raporu.json](docs/bolme_raporu.json)) ve `tohum=42` ile karşılaştırılmıştır (ayrıntılar: [docs/ablasyon_raporu.md](docs/ablasyon_raporu.md)):

| Metrik | Model A *(yalnız TrashNet)* | Model B *(TrashNet + 193 TACO)* | Fark (`B − A`) |
|---|---:|---:|---:|
| **Top-1 Doğruluk (`dogruluk`)** | %60,83 *(73/120)* | **%72,50** *(87/120)* | **+11,67 puan** |
| **Makro-F1 (`makro_f1`)** | %56,34 | **%70,85** | **+14,51 puan** |
| **DOA / Mavi Kutu Karar Doğruluğu *(2'li, eşiksiz)*** | %78,33 *(94/120)* | **%91,67** *(110/120)* | **+13,33 puan** |
| `pet` / `cam` / `metal` / `kagit-karton` | %70,0 / %13,3 / %70,0 / %90,0 | **%83,3 / %33,3 / %80,0 / %93,3** | +13,3 / +20,0 / +10,0 / +3,3 |

*(Not: `#34` kapsamında hazırlanan kendi çekim TR `cam` ek paketiyle `Model B v3` eğitilirse bu tabloya üçüncü bir sütun olarak eklenecektir.)*

### TIDL vs. yalnız CPU karşılaştırması ve katman ayrımı (`K-14` — gerçek O1)

Uzaktan T3 Gemstone O1 (`o1-02`, C7x firmware `11_00_00`, `tidl_tools 11_00_06_00`) üzerinde `training/o1_dogrula.py` (`G-31` / `G-36`) ile alınan gerçek kart ölçümleri ([docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json)):

| Küme | Sağlayıcı / Mod | Ortam | Doğruluk | Makro-F1 | Ort. Gecikme (ms) | P95 (ms) | FPS | Katman (`C7x / CPU`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `test-seti/` *(n=120)* | CPU (`FP32`) | Host referans *(esik=null)* | %72,50 | %70,85 | — | — | — | `0 / 100` |
| `test-seti/` *(n=120)* | TIDL (`16-bit`) | Host emülasyonu *(esik=null)* | %72,50 | %70,72 | — | — | — | `100 / 0` (`1` subgraph) |
| `test-seti/` *(n=120)* | CPU (`CPUExecutionProvider`) | **O1 kartı (gerçek)** | %72,50 | %70,72 | `170,34` | `172,45` | `5,87` | `0 / 100` |
| `test-seti/` *(n=120)* | TIDL (`TIDLExecutionProvider`) | **O1 kartı (gerçek)** | **%72,50** | **%70,72** | **`7,62`** | **`7,70`** | **`131,33`** | **`100 / 0` (`1` subgraph)** |
| `K2 val` *(n=393)* | CPU (`CPUExecutionProvider`) | **O1 kartı (gerçek)** | %93,38 | %92,27 | `172,10` | `177,55` | `5,81` | `0 / 100` |
| `K2 val` *(n=393)* | TIDL (`TIDLExecutionProvider`) | **O1 kartı (gerçek)** | **%93,38** | **%92,27** | **`7,60`** | **`7,69`** | **`131,61`** | **`100 / 0` (`1` subgraph)** |

- **O1 hız kazanımı (TIDL / CPU):** `test-seti/` (`n=120`) üzerinde **`22,37×`** (`~22,4×`; `170,336 / 7,615 ms`), `K2 val` (`n=393`) üzerinde **`22,65×`** (`~22,6×`; `172,102 / 7,598 ms`); her iki kümede de CPU–TIDL **top-1 uyumu `%100,0`** ve doğruluk farkı **`0,00`** puandır. *(Canlı demo `src/canli.py --tidl-zorunlu` O1'de kırpma ve önişleme dahil ortalama `29,1 ms` / `p95: 29,4 ms` ile doğrulandı.)*
- *(Not: `test-seti/` host FP32 `%70,85` ile O1 CPU/TIDL `%70,72` arasındaki `0,13` puanlık fark 1 sınır `cam` örneğindeki libjpeg/Pillow/ORT sürüm farkından kaynaklanır; O1 kartında CPU ve TIDL birbirine `%100` uyumludur.)*

### Kalibrasyon ve risk–kapsam eğrisi (`K2 val`, `n = 393`, `K-12`)

Kilitli `test-seti/`'ne dokunulmadan yalnızca `val` logitleriyle (`training/kalibre.py`) sıcaklık `T = 1,00 → 0,757`, FP32 `ECE = %4,91 → %2,84` (`-%42`, `NLL: 0,2384 → 0,2240`) değerlerine indirilmiş ve `esik = -1,0159` (`%89,82` kapsam / `%10,18` red, kabul doğruluğu `%93,38 → %95,47`, `AURC = 0,0129`, `Hata AUROC = 0,8577`) seçilmiştir ([docs/kalibrasyon_raporu.json](docs/kalibrasyon_raporu.json)). Aynı eşik gerçek O1 `TIDLExecutionProvider` (`16-bit`) `val` logitleri (`n=393`) üzerinde doğrulandığında `ECE = %4,84 → %2,55` (`-%47`, `NLL: 0,2378 → 0,2238`), **`%90,08` kapsam (`354/393`)** ve **`%95,48` kabul doğruluğu** vermiş; serbest yeniden kalibrasyonla (`T=0,7602`, `esik=-1,0302`) `392/393` (`%99,75`) karar uyumu sağlandığı için `model/esik.json` değiştirilmeden kilitlenmiştir. Kilitli `test-seti/` (`120` TACO saha kırpımı) üzerinde hem `PC CPU FP32` hem gerçek `O1 TIDL` koşusunda alan kayması (ve `cam` sınıfında düşük güven) nedeniyle `"emin değilim"` oranı `%33,33` (`40/120`), kabul edilenlerdeki doğruluk ise `%81,25` (`65/80`, `+8,75` puan) olarak birebir aynıdır (`120/120` karar uyumu); `K-12` gereği eşik test setine göre ayarlanmaz.

![Model B sıcaklık kalibrasyonu ve risk–kapsam eğrisi](docs/guvenilirlik_egrisi.png)

### Zor örnek ve 4 sınıf dışı (OOD) analizi (`K-19`, `FP32 CPU`, `T=0,757`, `esik=-1,0159`)

Tüm örnekler `test-seti/goruntuler/` dışındadır ([docs/zor_ood_raporu.md](docs/zor_ood_raporu.md), [docs/zor_ood_raporu.json](docs/zor_ood_raporu.json)):

| Küme | Adet | Ham 4-Sınıf Doğruluk | Red (`emin değilim`) | Kabul Doğruluğu | Yanlış DOA Kabulü | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| G-19 Zor Örnekler *(TACO)* | 40 | %60,00 *(DOA %72,50)* | %42,50 *(17/40)* | **%78,26** *(DOA %82,61)* | — | `0,8125` *(hata)* |
| `ood_seti` *(saf TACO OOD)* | 60 | — | %25,00 *(15/60)* | — | %16,67 *(10/60)* | `0,6688` *(ID/OOD)* |
| `trashnet_ood` *(TrashNet `trash`)* | 137 | — | %37,96 *(52/137)* | — | %16,79 *(23/137)* | `0,7532` *(ID/OOD)* |
| **Birleşik OOD** | **197** | — | **%34,01** *(67/197)* | — | **%16,75** *(33/197)* | **`0,7275`** *(ID/OOD)* |

- Kırık cam (`Broken glass`, `n=2`) örneklerinin **`%100`'ü (`2/2`)** güvenli biçimde `"emin değilim"` olarak reddedilmiştir; en riskli OOD kategorisi `Aluminium foil` (`%66,7` yanlış DOA kabulü), `Plastic straw` / `Rope & strings` / `Foam cup` / `Squeezable tube` için yanlış DOA kabulü **`%0,0`**'dır.

### Çıkarım başına enerji ölçümü (`G-35` / `K-30`)

Ön eleme aşamasında fiziksel T3 Gemstone O1 kartı ve haricî USB-C güç ölçer zorunlu olmadığı (`community.t3gemstone.org` resmî geliştirici teyidi, 17 Aralık; bkz. `#3`, `#35`) için fiziksel watt/mJ ölçümü final aşamasına bırakılmıştır. Fiziksel kart elde edildiğinde `training/enerji_olcum_raporla.py` betiğiyle doldurulacaktır.

## Demo videosu

TODO: YouTube bağlantısı (30–90 sn, kesintisiz canlı çalışma çekimi).

## Bu yarışmadaki katkı

Proje, Depozito Yönetim Sistemi (DOA) ön kabul noktalarında düşük maliyetli ve internetsiz çalışacak şekilde bu yarışma için geliştirilmiştir. Katkımız dört temel noktada toplanır: (1) yalnızca açık ve uyumlu lisanslı (`MIT`, `CC BY 4.0 / CC`, `BSD-3-Clause`; `0` `ODbL`) görüntülerle eğitilmiş, nesne-grubu bölme ve yakın-kopya denetiminden geçmiş tekrarlanabilir 4 sınıflı (`pet`, `cam`, `metal`, `kagit-karton`) sınıflandırma boru hattı; (2) hatalı depozito kabulünü sınırlamak için `val` setinde sıcaklık ölçekleme (`T = 0,757`) ve enerji skoru eşiği (`esik = -1,0159`) kullanan 3 kararlı (`DOA'ya uygun`, `mavi kutuya`, `emin değilim`) red katmanı; (3) T3 Gemstone O1 (`TI AM67A`) üzerinde `MobileNetV2` omurgasının tamamını (`100/100` düğüm, `1` subgraph) C7x/MMA hızlandırıcısına `16-bit` yedek modla (`11_00_06_00` araçları, C7x firmware `11_00_00` uyumlu) aktaran ve doğruluk kaybı olmadan (`%100` top-1 uyumu) kilitli test setinde `7,62 ms` (`~131 FPS`, O1 CPU `170,34 ms`'ye göre `~22,4×` hızlanma; [docs/tidl_derleme_raporu.json](docs/tidl_derleme_raporu.json)) ile çalışan hızlandırma paketi; (4) ekran/X11 gerektirmeyen, boş-kutu fark kapısı, otomatik nesne kutusu kırpması ve çoğunluk oylamasıyla çalışan çevrimdışı yerel web arayüzü ([src/canli.py](src/canli.py)).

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
  - `MobileNetV2` ImageNet ağırlıkları (`torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2`): **BSD-3-Clause** (`pytorch/vision`).
  - ONNX Runtime (`MIT`), NumPy (`BSD-3-Clause`), Pillow (`HPND`), OpenCV (`Apache-2.0`, yalnızca canlı demo), TI Edge AI / TIDL (TI lisansı, kartla gelir).
