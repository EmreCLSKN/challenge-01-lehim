# Model A vs. Model B Ablasyon Raporu (G-22 / G-26 / K-30)

Bu rapor, yalnızca temiz stüdyo verisiyle (**Model A: yalnız TrashNet `MIT`**) eğitilen baz model ile gerçek saha kırpımları eklenmiş (**Model B: TrashNet `MIT` + TACO `CC BY 4.0 / CC`, ODbL hariç**) üretim modelinin kontrollü ablasyon karşılaştırmasını içerir. Makine okunur tam sonuçlar [ablasyon_model_a_b.json](ablasyon_model_a_b.json) dosyasındadır.

---

## 1. Kontrollü Deney Düzeni

Her iki model birebir aynı `training/egit.py` kodu, aynı K2 kilitli bölme ([bolme_raporu.json](bolme_raporu.json)), aynı `tohum=42` ve aynı temel hiperparametrelerle eğitilmiştir; değişen tek veri değişkeni eğitim kaynağıdır (çok kaynaklı örnekleme oranı `saha_orani=0.45` ve birleşik doğrulama seçim ölçütü `0.55 * val_makro_f1 + 0.45 * val_saha_f1` yalnızca Model B'de devrededir; tek kaynaklı Model A sınıf-dengeli TrashNet üzerinde doğrudan `val_makro_f1` ile seçilmiştir):

- **Mimari ve lisans:** `MobileNetV2` (`torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V2`, BSD-3-Clause), `Dropout(0.3) -> Linear(1280, 4)`, Softmax'sız ham logit (`opset=13`).
- **Önişleme (`K-26`):** `src/onisleme.py` ile bit-birebir (`224×224 BILINEAR`, ImageNet mean/std, `NCHW float32`, `max_fark=0.0`).
- **Hiperparametreler:** `5` epoch başlık ısıtma (`lr=1.5e-3`) + `16` epoch üst blok ince ayarı (`donuk_blok=10`, `lr_govde=6e-5`, `wd=5e-4`, `label_smoothing=0.05`, `yigin=32`).
- **Değerlendirme:** `src/degerlendir.py` (`CPUExecutionProvider`, FP32, `T=1.0`, `esik=null`), kilitli `test-seti/` (4×30 = `120` gerçek saha TACO görüntüsü; eğitim/seçimde kesinlikle kullanılmadı).
- **Model dosyası:** `model/model.onnx` üretim modeli olan **Model B** olarak korunmuştur; Model A yalnızca ablasyon ölçümü için geçici ortamda değerlendirilmiştir.

---

## 2. Kilitli Test Seti Sonuçları (`test-seti/`, 120 Gerçek Saha Görüntüsü)

| Metrik | Model A *(yalnız TrashNet)* | Model B *(TrashNet + 193 TACO)* | Fark (`B − A`) |
|---|---:|---:|---:|
| **Top-1 Doğruluk (`dogruluk`)** | **%60,83** *(73/120)* | **%72,50** *(87/120)* | **+%11,67 puan** |
| **Makro-F1 (`makro_f1`)** | **%56,34** | **%70,85** | **+%14,51 puan** |
| **DOA / Mavi Kutu Karar Doğruluğu** | **%78,33** *(94/120)* | **%91,67** *(110/120)* | **+%13,33 puan** |
| `pet` doğruluğu (`30` örnek) | %70,00 *(21/30)* | **%83,33** *(25/30)* | **+%13,33 puan** |
| `cam` doğruluğu (`30` örnek) | %13,33 *(4/30)* | **%33,33** *(10/30)* | **+%20,00 puan** |
| `metal` doğruluğu (`30` örnek) | %70,00 *(21/30)* | **%80,00** *(24/30)* | **+%10,00 puan** |
| `kagit-karton` doğruluğu (`30` örnek) | %90,00 *(27/30)* | **%93,33** *(28/30)* | **+%3,33 puan** |

> **FP32 vs. TIDL 16-bit (`K-25` çapraz kontrol notu):** Yukarıdaki değerler FP32 CPU (`CPUExecutionProvider`) ölçümüdür (`makro_f1 = %70,85`). PR `#59` ile üretilen TIDL 16-bit (`tensor_bits=16`) host emülasyonunda (`docs/tidl_derleme_raporu.json`) aynı `dogruluk = %72,50` ile `makro_f1 = %70,72` ölçülmüştür; bu `0,13` puanlık fark 1 sınır cam örneğindeki host ve O1 arası libjpeg/Pillow/ONNX Runtime önişleme/sürüm farkından kaynaklanır; O1 kartında CPU ve 16-bit TIDL top-1 tahminleri %100,0 uyumludur. Bu nedenle `README.md` (`G-38`/`G-42`) tablolarında FP32 ve TIDL satırları ayrı etiketlenmelidir.

### Karışıklık Matrisleri (`test-seti/`, satır = gerçek, sütun = tahmin)

**Model A (yalnız TrashNet):**

| Gerçek \ Tahmin | `pet` | `cam` | `metal` | `kagit-karton` |
|---|---:|---:|---:|---:|
| `pet` | **21** | 1 | 1 | 7 |
| `cam` | 8 | **4** | 7 | 11 |
| `metal` | 3 | 1 | **21** | 5 |
| `kagit-karton` | 2 | 0 | 1 | **27** |

**Model B (TrashNet + TACO saha):**

| Gerçek \ Tahmin | `pet` | `cam` | `metal` | `kagit-karton` |
|---|---:|---:|---:|---:|
| `pet` | **25** | 0 | 2 | 3 |
| `cam` | 16 | **10** | 2 | 2 |
| `metal` | 3 | 0 | **24** | 3 |
| `kagit-karton` | 2 | 0 | 0 | **28** |

---

## 3. Alan Kayması (Domain Shift) Analizi — K2 `val` Bölmeleri

| Doğrulama Alt Kümesi | Örnek | Model A Doğruluk / F1 | Model B Doğruluk / F1 | Fark (`B − A`) |
|---|---:|---:|---:|---:|
| K2 `val` — TrashNet stüdyo | 359 | **%95,54** / %94,62 | %93,31 / %92,06 | -%2,23 / -%2,56 |
| K2 `val` — TACO gerçek saha | 34 | %67,65 / %67,75 | **%94,12** / **%87,80** | **+%26,47 / +%20,05** |
| K2 `val` — Genel toplam | 393 | %93,13 / %92,29 | **%93,38** / %92,27 | +%0,25 / -%0,02 |

---

## 4. Temel Bulgular ve Çıkarımlar

1. **Tek başına stüdyo verisi sahada ciddi alan kayması yaratıyor:** Model A beyaz arka planlı TrashNet doğrulamasında `%95,54` alırken, gerçek saha TACO test setinde `%60,83`'e düşüyor (`-34,71` puan). Özellikle şeffaf/yansımalı `cam` örneklerinin `%86,7`'si yanlış sınıflanıyor (`11` cam örneği `kagit-karton` olarak mavi kutuya yönleniyor).
2. **Yalnızca 193 gerçek saha örneği (`taco_ek_egitim`; eğitimde sınıf dengeli örnekleme ile) büyük kazanım sağlıyor:** Model B, TrashNet stüdyo başarımından yalnızca `2,23` puan ödün vererek kilitli gerçek saha test setinde **+%11,67 puan Top-1**, **+%14,51 puan Makro-F1** ve **+%13,33 puan DOA karar doğruluğu** (%78,33 → **%91,67**) artışı elde ediyor; 4 sınıfın tamamında iyileşme var.
3. **Kalan hata analizi ve sonraki tur hedefi:** Model B'deki en büyük kalan karışıklık `cam → pet` (`16/30`) yönündedir. Bunun doğrudan nedeni açık TACO eğitim setinde yalnızca **`13`** `cam` örneği bulunmasıdır. Her iki sınıf da DOA kararında `"DOA'ya uygun"` çıktısına eşlendiği için son kullanıcı kararı yüksek kalsa da (%91,67), canlı demo / sonraki saha turunda `docs/cekim_protokolu.md` uyarınca gerçek ışık kutusu `cam` ve `pet` fotoğrafları eklenerek sınıf ayrımı daha da yükseltilecektir.
