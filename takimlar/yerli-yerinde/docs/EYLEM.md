# Doğrudan Eylem Eşleştirme (İkinci Nesil `src/core.py`)

Bu belge, `src/core.py` içindeki `compare()` işlevinin ikinci nesil doğrudan eylem eşleştirme kuralını ve sınama kayıtlarını özetler. Model ağırlıkları (`model/yerli-yerinde.onnx`), tek ileri geçiş (`Engine.encode`), `THRESHOLD = 0,20`, `classify()` ve `permutation_cycles()` değiştirilmemiştir.

Bu sayfadaki **240 çiftlik eylem kıyaslamaları** (`VAL`, yeni tohum `882026` kör son test ve geriye dönük eylem testi) ile [kör sentetik kamera sınamasındaki](kor-kamera/RAPOR.md) **240 çiftlik sentetik kamera testi** birbirinden ayrı deneylerdir.

## 1. Dondurulmuş Kural ve Parametreler

İlk aşamada `permutation_cycles()` katı marjla (`d ≤ 0,08`, `3 × d + 0,03 < ikinci`) kesin çoklu çevrimleri çözer. Kalan `wrong` ve `missing + extra` gözlerinde ikinci nesil kural üç sade katman kullanır.

- **Ayrıştırılmış rakip marjı ve küresel en yakın komşu** · Kapalı `wrong` çevrimlerinde (`k ≥ 2`, `d ≤ 0,14`) tüm dolu gözler arasında karşılıklı en yakın komşu (`d < sec_all`), tek kenarlı `missing ← extra` taşımalarında (`d ≤ 0,08`) oransal koruma (`1,5 × d < sec_all`) aranır. Çözülmemiş gözler arasında `2 × d + 0,03 < sec_unres` marjı korunur.
- **Kapalı çevrim kurtarma ve en küçük mesafeden kısmi atama** · `permutation_cycles()` dışında kalan `wrong` gözlerinde açık zincirler kapatılmadan yalnızca `k ≥ 2` kapalı çevrimler çıkarılır. Kalan `missing ← extra` adayları en küçük mesafeden başlanarak ayrık biçimde atanır.
- **Yalnızca aday hücrelerde 64×64 radyal şekil kontrolü** · `Engine.encode(grid)` tarafından zaten hesaplanan beyaz dengeli `1 − prepare(grid)` tensörü (`Code.ink`) ek bellek kopyası olmadan saklanır ve CPU ile TIDL yollarında bit düzeyinde aynıdır. Yalnızca gömme kapısını geçen aday çiftlerde önbellekli ölçekten bağımsız 1B radyal CDF farkı (`uw1`) ve 8 halkalı yumuşak radyal profil (`srad`) kontrol edilir. Çevrimlerde `uw1 ≤ 0,040` ve `srad ≤ 0,030`, tek kenarlı taşımalarda `uw1 ≤ 0,026` ve `srad ≤ 0,016` eşikleri uygulanır. `Code.ink` yoksa (`None`) kural sessizce saf gömme çizgesine düşer.

## 2. Beyaz Dengeli 64×64 Hücrede Bozulma Dayanıklılığı

`36` doğrulama parçası (`18` Gray3, `18` prosedürel) üzerinde aynı parçanın kayma, dönüş, ışık, gama, gölge, bulanıklık, JPEG ve ölçek değişimlerine karşı gömme mesafesi ile `uw1` ve `srad` tepkisi ölçüldü ([olcum-pc/eylem-v2.json](olcum-pc/eylem-v2.json)).

| Bozulma (`36` parça) | Gömme `d` (p95 / maks) | `uw1` (p95 / maks) | `srad` (p95 / maks) |
|---|---:|---:|---:|
| Kayma (`±8 px`) | `0,0200` / `0,0413` | `0,0125` / `0,0184` | `0,0000` / `0,0000` |
| Dönüş (`45°`) | `0,0295` / `0,0609` | `0,0120` / `0,0159` | `0,0000` / `0,0000` |
| Dönüş (`135°`) | `0,0527` / `0,0883` | `0,0118` / `0,0158` | `0,0000` / `0,0001` |
| Dönüş (`180°`) | `0,0272` / `0,0330` | `0,0034` / `0,0085` | `0,0000` / `0,0000` |
| Karanlık ışık (`0,60×` + gradyan) | `0,0004` / `0,0005` | `0,0046` / `0,0089` | `0,0000` / `0,0001` |
| Gama (`0,75`) | `0,0776` / `0,1086` | `0,0171` / `0,0254` | `0,0022` / `0,0039` |
| Gama (`1,35`) | `0,0919` / `0,1113` | `0,0245` / `0,0444` | `0,0027` / `0,0055` |
| Gölge + bulanıklık + JPEG `Q60` | `0,0732` / `0,0894` | `0,0122` / `0,0183` | `0,0008` / `0,0010` |
| Ölçek (`1,06×`) | `0,0463` / `0,0878` | `0,0141` / `0,0314` | `0,0170` / `0,0176` |
| Birleşik sert bozulma (`110°`, `7 px`, `0,68×`, gama `1,20`, gölge, `Q65`) | `0,1330` / `0,2480` | `0,0133` / `0,0185` | `0,0094` / `0,0104` |

## 3. Ayrı 240 Çiftlik Eylem Kıyaslamaları

Parametreler yalnızca 240 kitlik `VAL` setinde sabitlendi. Ardından yeni tohum (`882026`) ve yeni prosedürel atölye geometrileriyle üretilen 240 kitlik kör son testte ve geriye dönük 240 kitlik eylem testinde ölçüldü.

| Test ve Yöntem | Doğru Doğrudan | Hatalı (Taşıma + Takas) | Kaçan Taşıma / Takas | Açık Zincir Sahte Çevrim | Doğrudan Kesinlik | Doğrudan Kapsam |
|---|---:|---:|---:|---:|---:|---:|
| **VAL (240)** · Önceki (`ORIG`) | `150 / 159` | `22` (`20 + 2`) | `3` / `6` | `0` | `%87,21` | `%94,34` |
| **VAL (240)** · İlk taslak (`V1`) | `145 / 159` | `10` (`10 + 0`) | `2` / `12` | `0` | `%93,55` | `%91,19` |
| **VAL (240)** · **İkinci nesil (`V2`)** | **`156 / 159`** | **`4` (`4 + 0`)** | **`0` / `3`** | **`0`** | **`%97,50`** | **`%98,11`** |
| **Yeni Kör Son Test (240, `882026`)** · `ORIG` | `152 / 159` | `18` (`17 + 1`) | `2` / `5` | `2` | `%89,41` | `%95,60` |
| **Yeni Kör Son Test (240, `882026`)** · `V1` | `134 / 159` | `0` (`0 + 0`) | `11` / `14` | `1` | `%100,00` | `%84,28` |
| **Yeni Kör Son Test (240, `882026`)** · **`V2`** | **`148 / 159`** | **`1` (`1 + 0`)** | **`3` / `8`** | `1` | **`%99,33`** | **`%93,08`** |
| **Geriye Dönük Eylem Testi (240)** · `ORIG` | `152 / 159` | `21` (`18 + 3`) | `1` / `6` | `1` | `%87,86` | `%95,60` |
| **Geriye Dönük Eylem Testi (240)** · `V1` | `140 / 159` | `9` (`9 + 0`) | `3` / `16` | `0` | `%93,96` | `%88,05` |
| **Geriye Dönük Eylem Testi (240)** · **`V2`** | **`156 / 159`** | **`9` (`9 + 0`)** | **`1` / `2`** | **`0`** | **`%94,55`** | **`%98,11`** |

## 4. Ana 288, Kör 240 Kamera, Prova Çevrimleri ve Gecikme

- **Ana 288 çift (`test-seti/`)** · `0 / 3.456` göz sınıfı farkı (`Hata makro F1 = %99,29`, `282 / 288` tam eşleşme, `3 / 216` kaçan kit, `0 / 72` yanlış alarm). Önceki kuralda `p023_mixed` içinde oluşan hatalı taşıma engellenmeye devam ederken ilk taslağın gereksiz yere elle karşılaştırmaya düşürdüğü `11` gerçek takas ve taşıma geri kazanıldı.
- **PC CPU gecikmesi (ayrı Windows x86-64 OpenCV CPU koşusu, `288` çift)** · Yalnızca `compare()` ortalama süresi 3 ısınmış turda `0,079 ms → 0,198 ms` (`ok` kitlerde `0,079 ms`, hatalı kitlerde `0,240 ms`) ölçüldü. Aynı süreçte 1 ısınmış turda her çift için ardışık `encode(ref) + encode(now) + compare()` zamanlaması `ORIG` için `7,711 ms`, `V2` için `7,751 ms` (`+0,040 ms`, `+%0,5`) verdi. Bu koşu, [olcum-pc/sonuc.json](olcum-pc/sonuc.json) içindeki daha önceki ayrı `evaluate.py` PC koşusundan (`17,36 ms` ortalama, `22,21 ms` p95, `encode(ref) + encode(now) + classify()`, `compare()` hariç) bağımsızdır; iki ayrı PC koşusunun mutlak değerleri karşılaştırılmaz, yalnızca aynı koşudaki `ORIG → V2` ek yükü raporlanır ve ölçüm fiziksel O1 hızını temsil etmez.
- **Kör 240 sentetik kamera + 24 olumsuz kontrol (CPU ve TI SDK 11.0 INT16 emülasyonu)** · `Hata makro F1 = %99,92`, `239 / 240` tam eşleşme, `0 / 160` kaçan kit, `0 / 80` yanlış alarm ve `24 / 24` olumsuz kontrol reddi korundu. Dondurulmuş `f478663` kaydında `k236_karisik` çiftinde oluşan tek hatalı taşıma önerisi (`1 / 266`) güncel kuralda **`0 / 266`** düzeyine indi ve `yanlis_duzeltme_cift` **`2 / 240 → 1 / 240`** oldu. Kalan tek eksik düzeltme çifti, `classify()` eşiği altında kalan `k188_uclu_degisim` örneğidir. OpenCV CPU ile TI SDK 11.0 INT16 emülasyonu arasında **`0 / 2.880` göz**, **`0 / 240` çift** ve **`0 / 240` eylem farkı** ölçüldü.
- **Sentetik prova çevrimleri** · `330 / 330` üçlü çevrim ve `66 / 66` ikili takas/taşıma korundu ([DONGU.md](DONGU.md)).

## 5. Sınırlar ve Dürüstlük Notu

- **Fiziksel benzer kopyalar** · Geriye dönük eylem testinde kalan `9` hatalı taşımanın tamamı aynı şekil ve renkte yalnızca farklı açıyla çizilmiş ikiz parçalardan kaynaklanır. Dönüşe dayanıklı bir görsel eşleştirici bu kopyaları ayırmayı hedeflemez.
- **Güvenli geri düşüş** · Aday çift gömme marjını veya 64×64 radyal şekil eşiklerini geçemediğinde sistem yanlış taşıma ya da takas dayatmak yerine güvenli `"<göz> parçasını referansla karşılaştırın."` veya ayrık ekle/çıkar önerisine düşer.
- **Tekrar doğrulama** · Birim testleri `python3 -m unittest discover -s tests -p test_eylem.py -v` komutuyla çalıştırılır. Tüm sayısal özet [olcum-pc/eylem-v2.json](olcum-pc/eylem-v2.json) dosyasındadır.
