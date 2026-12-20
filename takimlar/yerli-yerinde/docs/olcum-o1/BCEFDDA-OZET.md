# Fiziksel T3 Gemstone O1 Doğrulama Özeti (`faba859` ve `bcefdda`)

Bu not, fiziksel **T3 Gemstone O1** (`Linux/aarch64`, `SoC=j722s`, `Ubuntu 22.04.5 LTS`, çekirdek `6.12.24-ti`, Python `3.10.12`, OpenCV `4.10.0`, NumPy `1.26.4`, `t3-gem-o1-edgeai 11.0-3`, `arm-tidl-j722s 11.0.0-2`, `t3-onnxruntime 1.15.0-3`) üzerindeki üç ayrı kanıt setini birbirine karıştırmadan özetler. Ham günlük, makine adı, IP veya kişisel veri içermez.

## 1. Eski `faba859` 3 Seri Tur — Ana 288 Çift (Değiştirilmedi)
- Kayıt: [ozet.json](ozet.json) (`cpu/`, `tidl/`, `resmi/`, `turlar/`).
- Aynı 288 çift (3.456 göz) üzerinde 3 seri turda O1 CPU medyan `83,75 ms`, O1 `TIDL EP` medyan `55,63 ms` (`1,51×`), yerel internetsiz `olcum/calistir.py` medyan `55,69 ms` (`3/3 basarili`), PC/CPU/TIDL/Resmî arasında `0 / 3.456` göz farkı ve `%99,29` hata makro F1.

## 2. Güncel `bcefdda` Temiz Tek Tur — Ana 288 Çift (`test-seti/`)
- Kayıt: [bcefdda-tek-tur.json](bcefdda-tek-tur.json) (temiz `bcefdda71c02c1550a0167f19273a3c96bb300b6`, `commit_disi_degisiklik: false`, `model_sha256: 2055544e5d20...`, `test_sha256: 902d2ced160a...`).
- **Donanım & çevrimdışı TIDL:** `internetsiz: true` (`unshare --net`), `TIDL EP`, INT16 `1` alt grafik / `16/16` C7x düğümü, `0` DDR sızıntısı.
- **Karar eşitliği ve doğruluk:** PC, O1 CPU, O1 TIDL, yerel `olcum/calistir.py` ve `faba859` 3-tur kayıtları arasında **`0 / 3.456` göz farkı**; **Hata makro F1 `%99,29` (`0,992908`)**, `282 / 288` tam eşleşme, `3 / 216` kaçan kit, `0 / 72` yanlış alarm.
- **Hız (tek tur, `evaluate.py` / `calistir.py`):**
  - O1 `OpenCV CPU`: `85,42 ms` ort (`p95 90,74 ms`, `11,71` çift/sn)
  - O1 `TIDL EP`: **`55,59 ms`** ort (`p95 56,05 ms`, `17,99` çift/sn, CPU'ya göre **`1,54×`**)
  - Yerel `olcum/calistir.py` (`internetsiz`, `basarili`, jüri kararı değildir): `56,34 ms` ort (`p95 57,01 ms`, `17,75` çift/sn, kurulum `10,49 sn`, çalıştırma `36,02 sn`).

## 3. Güncel `bcefdda` Gerçek O1 `240+24` Kör Sentetik Kamera Sınaması
- Kayıt: [kor-kamera-o1.json](kor-kamera-o1.json) · Yardımcı: [o1_kor_kamera_kos.py](../../training/o1_kor_kamera_kos.py) (`6286268f...`) · Dondurulmuş ana betik: [kor_kamera_sinama.py](../../training/kor_kamera_sinama.py) (`b0f2cff9...`) · Kanonik `protokol_sha256`: `44a99c8a3e08...` (tohumlar `20260719` / `20260799`, eşik `0,20`).
- **Ayrı metrikler (ana 288 `%99,29` ile birleştirilmez):**
  - Hizalama kabulü (`core.align`): **`240 / 240`** (`0` geçersiz sahne)
  - 12/12 göz tam eşleşme: **`239 / 240`** (`%99,58`, `2879 / 2880` göz; tek kaçan göz `k188_uclu_degisim` `C3`: CPU `d = 0,14516`, TIDL `d = 0,14526`)
  - Hata makro F1 (kabul edilen 240 çiftte): **`0,999234` (`%99,92`)**, `0 / 160` kaçan kit, `0 / 80` yanlış alarm
  - Öneri güvenliği (`eylem-v2`): **`0 / 266` yanlış tekil öneri** (`1 / 240` çözülemeyen = `k188`)
  - Olumsuz kontroller: **`24 / 24` red** (`gizli_kose 6/6` kayıp köşe işareti doğrulandı, `sinir_tasma 6/6`, `uzak_kucuk 6/6`, `karanlik 6/6`)
- **Aynı-kart CPU–TIDL ve ARM–x86 JPEG ayrımı:**
  - Aynı O1 kartında `OpenCV CPU` ve `TIDL EP` **birebir aynı** `dataset_jpeg_sha256` (`bdd7f861dbe8...`) üzerinde çalıştı: **`0 / 2.880` göz**, **`0 / 240` çift**, **`0 / 240` eylem** ve **`0 / 24` olumsuz** farkı (maks mutlak mesafe farkı `0,00063`, ort `0,000035`).
  - ARM (`aarch64`) `bdd7f861dbe8...` özeti, x86 Linux `bb6cb3533b74...` özetinden farklıdır: örnek probda `composite_mat` **`8/8`** ve 24 olumsuz JPEG (`12a64c412f5a...`) birebir aynı çıkmış, yalnız 1080p `k001_dogru` (`now`) karesinde `project_mat_to_camera` düzeyinde küçük yuvarlama farkı oluşmuştur; buna rağmen x86 `cpu_raw`/`tidl_raw` ile **`0 / 2.880` göz farkı** korunmuştur.
- **Süre ayrımı (`encode+compare` ≠ toplam süre):**
  - Yalnız `encode(ref)+encode(now)+compare()` ort / p95: O1 CPU `107,05 / 107,51 ms`, O1 `TIDL EP` **`80,91 / 82,32 ms`** (`1,32×`).
  - `core.align()` örnek ort: `720p 88,92 ms`, `1080p 117,78 ms`, olumsuz ort/p95 `155,97 / 230,31 ms`.
  - Kart içi sentetik 720p/1080p kare üretimi + hizalama + çıkarım toplam duvar saati: CPU `955,6 sn`, TIDL `961,3 sn`, prob `49,4 sn`, toplam `1968,0 sn`.
- **Sınır ve eski etiket notu:** Bu sınama sentetik A4 kameradır; fiziksel kamera, gerçek parlama/gölge veya kesintisiz demo videosu yerine geçmez. Dondurulmuş `kor_kamera_sinama.py` (`b0f2cff9`) değiştirilmeden çalıştırıldığı için ham `compare_raw.json` içindeki eski `"tidl_int16_host_emulasyon"` anahtarı o betikten kalmadır; gerçek O1 donanım ve `TIDLExecutionProvider` kanıtı [kor-kamera-o1.json](kor-kamera-o1.json) içindedir.
