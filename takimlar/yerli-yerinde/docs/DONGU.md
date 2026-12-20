# Yerli Yerinde — Genel Permütasyon Çevrimi Çözümü (`src/core.py`)

## 1. Sorun ve Amaç

Önceki sürümde `reciprocal_swaps` yalnızca iki göz arasındaki karşılıklı yer değişimlerini (`k = 2`) ele alıyordu. Üç veya daha fazla parçanın döngüsel olarak yer değiştirdiği durumlarda (`A → B → C → A` gibi `k ≥ 3` çevrimler):

- Benzer iki parçanın köşegen mesafesi karar eşiğinin (`0.20`) altında kaldığında çevrimin bir gözü kaçırılabiliyordu.
- Tüm gözler `wrong` olarak yakalansa bile uygulanabilir sıralı takas planı üretilemiyor, yalnızca genel `"<göz> parçasını referansla karşılaştırın."` uyarısı veriliyordu.

`src/core.py` içinde `permutation_cycles` ve `cycle_swaps` bu dizilimleri çözer. `compare()` aynı `cells`, `actions`, `ok` alanlarını döndürür. Boş göze taşınan parçalar için taşıma talimatı korunur.

---

## 2. Önce / Sonra Ölçüm Karşılaştırması

İlk dört satır aynı sentetik prova kitinden üretilen 192×192 piksel görüntü bloklarıyla sınandı. Her düzeni `model/yerli-yerinde.onnx` işledi. Bunlar aynı görselin farklı dizilimleridir. Yeni parçalarla saha başarısını göstermez. Son üç satır diğer deneylere aittir.

| Sınama | Önce (`reciprocal_swaps`) | Sonra (`permutation_cycles`) |
|---|---:|---:|
| 11 dolu prova gözünde **330 üçlü dönüş** — tam tespit (`3 wrong`) | 296 / 330 | **330 / 330** |
| 11 dolu prova gözünde **330 üçlü dönüş** — uygulanabilir 2 adımlı düzeltme (simülasyonla doğrulandı) | 0 / 330 | **330 / 330** |
| 66 ikili takas ve boş göz taşıması (`demo("ok")`) | 66 / 66 | **66 / 66** |
| 4'lü, 5'li, 11'li ve ayrık çoklu döngüler (`k - 1` sıralı takas + ONNX yeniden doğrulama) | Ölçülmedi | **Tam çözüm** |
| `test-seti/` (288 çift) — Hata makro F1 / Tam eşleşme / Kaçan / Yanlış alarm | %99,29 · 282/288 · 3 · 0 | **%99,29 · 282/288 · 3 · 0** *(0 gerileme)* |
| `holdout --split stress` (120 çift) — Hata makro F1 / Kaçan / Yanlış alarm | %98,62 · 1 · 0 | **%98,62 · 1 · 0** *(0 gerileme)* |
| `holdout --split final` (120 çift) — Hata makro F1 / Kaçan / Yanlış alarm | %98,04 · 2 · 3 | **%98,04 · 2 · 3** *(0 gerileme)* |

---

## 3. Algoritma ve Kararlı Sıralama

1. **Dolu göz koşulu:** Yalnızca hem referans hem mevcut karede dolu (`present[a] and seen[a]`) olan gözler çevrim adayı olabilir. Boş göz içeren açık/kırık yapılar çevrim sayılmaz.
2. **Çift yönlü benzersiz eşleşme ve marj kapısı:** Tüm dolu gözler arasındaki kosinüs mesafe matrisinde `a → b` kenarı (referans `a` parçasının şu an `b` gözünde olması) yalnızca şu koşullar aynı anda sağlanıyorsa kabul edilir:
   - `a ≠ b`,
   - `row_argmin[a] == b` ve `col_argmin[b] == a` (hem satırda hem sütunda benzersiz en yakın komşu),
   - `d = dist[a, b] ≤ 0.08`,
   - `3 * d + 0.03 < min(row_next[a], col_next[b])` (satır ve sütundaki ikinci en iyi tüm adaylara karşı açık marj).
3. **Yalnızca kapanan basit çevrimler:** Her düğümün giriş ve çıkış derecesi en fazla 1 olduğundan yönlü grafik ayrık basit yollar ve basit çevrimlere ayrılır; yalnızca `k ≥ 2` uzunlukta kapanan çevrimler seçilir, açık zincirler reddedilir.
4. **Harf sırasına göre kararlı plan ve `k - 1` sıralı takas:**
   - Her çevrim harf sırasına göre en küçük gözü (`c_0`) başa gelecek biçimde döndürülür ve birden çok çevrim ilk gözüne göre sıralanır (hiçbir sabit göz adı/indeksi ezberi yoktur).
   - `c_0 → c_1 → ... → c_{k-1} → c_0` çevrimi en az sayıdaki **`k - 1` sıralı takasa** ayrılır: `(c_0, c_1), (c_1, c_2), ..., (c_{k-2}, c_{k-1})`.
   - **Sıra kritiktir:** `k ≥ 3` için her adım bir gözü kesin yerine oturtur ve yerinden çıkan parçayı bir sonraki adıma aktarır. Adımlar ters sırayla uygulanırsa kit çözülmez.

---

## 4. Kısıtlar ve Güvenlik Sınırları

- **Özdeş / tekrarlı veya çok benzer parçalar:** Satır ya da sütundaki ikinci en iyi aday mesafesi yakın kaldığında marj koşulu sağlanmaz; yanlış yönlendirme yerine güvenli `"<göz> parçasını referansla karşılaştırın."` uyarısına düşülür.
- **Kapalı olmayan zincirler:** Döngüdeki bir parça sette olmayan başka bir parçayla değiştirildiyse veya bir göz boşsa çevrim kapanmaz ve kesin takas talimatı verilmez.
- **Gürültülü / düşük ışıkta yüksek kenar mesafesi:** Bir kenarın mesafesi `0.08` sınırını aşarsa `k ≥ 3` çevrim planı üretilmez; sistem genel uyarı verir.
- **Boş göz taşıması ve kalan aday eşleşmeleri** · `permutation_cycles` dışında kalan `wrong` gözlerinde kapalı çevrimler (`k ≥ 2`, `d ≤ 0,14`) ve `missing + extra` gözlerinde en küçük mesafeden başlayan kısmi atama (`d ≤ 0,08`) uygulanır. Her aday kenar tüm dolu gözlerde karşılıklı en yakın komşu koşulunu (taşımalarda `1,5 × d < en yakın rakip`), çözülmemiş gözler arasında `2 × d + 0,03` rakip marjını ve yalnızca aday hücrelerde beyaz dengeli 64×64 radyal şekil tutarlılığını (`uw1` ve yumuşak radyal profil) geçmezse doğrudan yönlendirme yerine güvenli ayrık ekle/çıkar veya elle karşılaştırma önerisine düşülür. Ayrıntılı parametreler, bozulma dayanıklılığı ve 240 çiftlik eylem kıyaslamaları [EYLEM.md](EYLEM.md) belgesindedir.

---

## 5. Tekrar Çalıştırma Komutları

Komutları `takimlar/yerli-yerinde/` klasöründen çalıştırın.

```bash
python3 -m unittest discover -s tests -p test_dongu.py -v
python3 -m unittest discover -s tests -v
python3 src/evaluate.py --test-seti test-seti --sonuc cikti/dongu/sonuc.json
python3 tests/holdout.py --split stress
python3 tests/holdout.py --split final
```
