# Kör Sentetik Kamera Sınaması Raporu (`f478663`)

Bu rapor `f478663` sürümündeki sabit `yerli-yerinde.onnx` modeli ve sabit `0,20` karar eşiği için yapılan bağımsız kör sınamayı özetler. Deney bir sentetik A4 kamera zinciri ve TI SDK 11.0 AM67A INT16 host emülasyonu testidir. Fiziksel kamera veya fiziksel T3 Gemstone O1 kartı ölçümü değildir.

## 1. Dondurma ve Kurulum

Deney planı, tohumlar (`20260719` ve `20260799`) ve betik özeti çalıştırmadan önce [PLAN.md](PLAN.md) içinde donduruldu. Çalıştırma boyunca hiçbir parametre, örnek veya eleme değiştirilmedi.

- Eğitimdeki `shapes.py`, `bench.py`, `model/prova/`, `test-seti/` (288 çift) ve `Gray3` verileri kullanılmadı.
- Sekiz özgün prosedürel atölye nesnesi (`kablo_bagi`, `conta`, `klips`, `plaket`, `pim`, `konnektor`, `sigorta`, `klemens`) üretildi.
- Nesneler gerçek `docs/altlik.pdf` altlığının `1188×840` (`4 px/mm`) rasterı ([altlik_a4_1188x840.png](altlik_a4_1188x840.png)) üzerine yönlü gölge, 3B perspektif, bağımsız ışık, küçük kayma ve dönüş, optik bulanıklık, sensör gürültüsü ve JPEG zinciriyle işlendi.
- Ana sette `120` çift `1280×720` (720p) ve `120` çift `1920×1080` (1080p) çözünürlüktedir.
- Her iki motor birebir aynı 480 JPEG karesini işledi (`dataset_jpeg` SHA256 özeti `bb6cb3533b745fa4d5d9ee9cb65ae127f583874ade8d35ad28194610c794f8e1`).

## 2. Ana Sonuçlar ve Paydalar

Ham kayıtlar [cpu_raw.json](cpu_raw.json), [tidl_raw.json](tidl_raw.json) ve [ozet.json](ozet.json) dosyalarındadır.

| Ölçüt | OpenCV CPU | TI SDK 11.0 INT16 Emülasyon | Payda |
|---|---:|---:|---|
| Geçersiz sahne (`core.align` reddi) | `0 / 240` (`%0,00`) | `0 / 240` (`%0,00`) | Tüm çiftler (`240`) |
| Kabul edilen çift | `240 / 240` | `240 / 240` | `80` normal, `160` hatalı |
| Hata makro F1 (kabul edilenlerde) | `%99,92` (`0,999234`) | `%99,92` (`0,999234`) | `240` çift (`2880` göz) |
| Göz doğruluğu | `%99,97` (`2879 / 2880`) | `%99,97` (`2879 / 2880`) | `2880` göz |
| Tam eşleşme (kabul edilen / tüm) | `239 / 240` (`%99,58`) | `239 / 240` (`%99,58`) | `240` kabul / `240` tüm |
| Kaçan hatalı kit | `0 / 160` | `0 / 160` | Hatalı kitler (`160`) |
| Yanlış alarm (normal kitte) | `0 / 80` | `0 / 80` | Normal kitler (`80`) |
| Yanlış veya eksik düzeltme (çift) | `2 / 240` (`%0,83`) | `2 / 240` (`%0,83`) | Kabul edilen çiftler (`240`) |
| Yanlış tekil öneri | `1 / 266` (`%0,38`) | `1 / 266` (`%0,38`) | Toplam öneri (`266`) |

### Senaryo Kırılımı (CPU ve TIDL Birebir Aynı)

| Senaryo | Çift | Kabul | Tam Eşleşme (Kabul / Tüm) | Yanlış Düzeltme (Çift) | Kaçak / Yanlış Alarm |
|---|---:|---:|---:|---:|---:|
| `dogru` (normal) | 80 | 80 | `80/80` / `80/80` | `0/80` | `0` / `0` |
| `eksik` | 26 | 26 | `26/26` / `26/26` | `0/26` | `0` / `0` |
| `fazla` | 26 | 26 | `26/26` / `26/26` | `0/26` | `0` / `0` |
| `yanlis` | 28 | 28 | `28/28` / `28/28` | `0/28` | `0` / `0` |
| `ikili_degisim` | 28 | 28 | `28/28` / `28/28` | `0/28` | `0` / `0` |
| `uclu_degisim` | 26 | 26 | `25/26` / `25/26` | `1/26` | `0` / `0` |
| `karisik` | 26 | 26 | `26/26` / `26/26` | `1/26` | `0` / `0` |

## 3. Düzeltme Önerileri, Kısmi Öneri ve İki Hatalı Vaka

Toplam `266` tekil öneri üretildi. Bunların `88` tanesi takas, `5` tanesi taşıma, `60` tanesi eksik ekleme, `49` tanesi fazla çıkarma ve **`64` tanesi operatöre karşılaştırma (`referansla karşılaştırın`)** önerisidir. Simülasyonda yanlış parça için verilen bu `64` karşılaştırma uyarısı, operatörün ilgili gözü düzeltmesini sağladığı için geçerli düzeltme sayılmıştır.

İki çiftin tam çözülememe nedeni birbirinden farklıdır.

- **`k188_uclu_degisim` (kısmi öneri)** · Üçlü döngüdeki `C3` gözü `0,20` eşiğinin altında kaldı (`2879/2880`). Bu nedenle yalnızca bir takas (`A1 ile A3`) önerildi. Tekil yanlış öneri `0` olsa da plan eksik kaldığı için kit tam çözülmedi.
- **`k236_karisik` (yanlış tekil öneri)** · On iki gözün sınıfı tamamen doğru bulundu (`truth == pred`). Buna karşın `A3` parçasının `A2` gözüne taşınması önerildi (`1` tekil yanlış öneri) ve `C3` için karşılaştırma istendi.

## 4. Olumsuz Kontroller ve CPU–TIDL Eşitliği

Ana `240` paydasından ayrı tutulan `24` olumsuz kontrol karesinin tamamı (`24/24`) `core.align()` tarafından reddedildi.

- `gizli_kose` (kapalı köşe işareti) · `6 / 6`
- `sinir_tasma` (göz çerçevesi kapalı) · `6 / 6`
- `uzak_kucuk` (altlık alanı `< 60.000 px²`) · `6 / 6`
- `karanlik` (yetersiz ışık) · `6 / 6`

OpenCV CPU ile TI SDK 11.0 INT16 host emülasyonu arasında ortak `240` çift ve `2880` gözde **`0 / 2880` göz farkı**, **`0 / 240` çift farkı** ve **`0 / 240` eylem farkı** ölçüldü. En büyük mutlak kosinüs mesafe farkı `0,00073`, ortalama fark `0,000036` oldu.

## 5. Farklı Ortam Kontrolü

Referans kayıt [cpu_raw.json](cpu_raw.json) Linux x86_64 ortamında (Python `3.10.12`, OpenCV `4.10.0`, NumPy `1.26.4`) üretilmiştir. Aynı betik bağımsız olarak Windows AMD64 ortamında (Python `3.13.7`, OpenCV `5.0.0`, NumPy `2.5.1`) yeniden çalıştırıldığında iki ortam arasında **`0 / 2880` göz farkı**, **`0 / 240` çift farkı**, **`0 / 240` eylem farkı** ve **`24 / 24` olumsuz kontrol reddi** eşitliği korundu.

Buna karşılık OpenCV `4.10.0` ile `5.0.0` JPEG ve perspektif işleme derlemeleri arasındaki küçük sayısal ayrım nedeniyle en büyük mutlak kosinüs mesafe farkı `0,00933`, ortalama fark `0,00041` oldu ve `dataset_jpeg` SHA256 özeti farklı çıktı (`8e421c505c3f17ba0c0962d0dc5c24a7f2592ebfb5e98cc23c9908f537e856b4`). Bayt düzeyinde birebir aynı JPEG girdileriyle karşılaştırma yapmak için CPU ve TIDL geçişleri aynı ortamda çalıştırılmalıdır.

## 6. Tekrarlama Komutları

Aşağıdaki komutları `takimlar/yerli-yerinde` klasöründen çalıştırabilirsiniz. TIDL geçişi için TI SDK 11.0 `TIDLExecutionProvider` ortamı gerekir.

```bash
python3 training/kor_kamera_sinama.py --repo . --mat-png docs/kor-kamera/altlik_a4_1188x840.png --backend opencv --out cikti/cpu_raw.json
python3 training/kor_kamera_sinama.py --repo . --mat-png docs/kor-kamera/altlik_a4_1188x840.png --backend tidl --out cikti/tidl_raw.json
python3 training/kor_kamera_sinama.py --compare cikti/cpu_raw.json cikti/tidl_raw.json --out cikti/ozet.json
python3 -m unittest discover -s tests -p test_kor_kamera_denetim.py -v
```

## 7. Sınırlar ve Dosya Notu

Bu sınama sentetik kamera ve host emülasyonu koşullarını ölçer. Gerçek mercek bozulması, parlama, ortam gölgesi, üç boyutlu metal yansımaları ve fiziksel O1 kartı başarımı için [saha protokolü](../SAHA.md) ayrıca uygulanmalıdır. Dondurulmuş dosya bütünlüğünü korumak için `training/kor_kamera_sinama.py` (`b0f2cff9`), `PLAN.md`, `cpu_raw.json`, `tidl_raw.json` ve `ozet.json` bayt düzeyinde saklandı. Bu dosyalarda kişisel veri yoktur. Betiğin 121. satırındaki isteğe bağlı Poppler yedek yolu `--mat-png` verildiğinde kullanılmaz. Güncel ikinci nesil eylem eşleştirme kuralıyla (`src/core.py`) aynı 240 çift yeniden işlendiğinde `k236_karisik` çiftindeki hatalı taşıma önerisi (`1/266 → 0/266`) giderilmiştir. Dondurulmuş `f478663` ham JSON kayıtları önceki eylem kuralına aittir ve değiştirilmemiştir. Güncel kayıt [EYLEM.md](../EYLEM.md) belgesindedir.

**Fiziksel O1 (`bcefdda`) yeniden çalıştırması** · Aynı dondurulmuş `kor_kamera_sinama.py` (`b0f2cff9`) betiği, değiştirilmeden [training/o1_kor_kamera_kos.py](../../training/o1_kor_kamera_kos.py) (`6286268f`) yardımcısıyla fiziksel T3 Gemstone O1 (`Linux/aarch64`, `J722S`, `TIDL EP` ve `OpenCV CPU`) üzerinde yürütüldü ([kor-kamera-o1.json](../olcum-o1/kor-kamera-o1.json), [BCEFDDA-OZET.md](../olcum-o1/BCEFDDA-OZET.md)). Gerçek O1'de `240/240` hizalama kabulü, `239/240` 12/12 tam eşleşme (`k188_uclu_degisim` C3 tek kaçan göz), `0,999234` hata makro F1, `0/266` yanlış tekil öneri ve `24/24` olumsuz red (`6/6` kayıp köşe işareti) doğrulandı; aynı karttaki O1 CPU ve O1 TIDL birebir aynı `bdd7f861dbe8...` JPEG dizisinde `0/2.880` göz ve `0/240` eylem farkı verdi (`encode+compare` CPU `107,05` → TIDL `80,91` ms [`1,32×`], `core.align` `88,92 / 117,78` ms, toplam sentetik duvar saati `1968,0` sn). ARM `bdd7f861...` özeti x86 `bb6cb353...` özetinden küçük warp/libjpeg yuvarlamasıyla ayrılırken x86 tahminleriyle `0/2.880` göz eşitliği korundu; ham `compare_raw.json` içindeki eski `"tidl_int16_host_emulasyon"` etiketi değiştirilmemiş `b0f2cff9` betiğinden kalmadır. Bu ek doğrulama da sentetik A4 kameradır, fiziksel kamera/video yerine geçmez.
