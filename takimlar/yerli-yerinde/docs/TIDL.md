# 16 düğüm tek alt grafikte

Ağ, AM67A hedefi için TI araçlarıyla derlendi. Seçilen **INT16** dosyaları [model/artifacts](../model/artifacts/) altında. Kartta yeniden derleme gerekmez. [Kurulum ve karşılaştırma komutları](O1.md) ile [ölçüm verileri](olcum-pc/tidl-emulasyon.json) birlikte kullanılabilir.

**Ölçüm ortamı** Aşağıdaki altı derleme adayının karşılaştırması Ubuntu 22.04 x86-64, TI Edge AI araçları `11_00_06_00`, ONNX Runtime TIDL `1.15.0`, hedef `SOC=am67a`, C7x firmware `11_00_00_00` üzerinde host emülasyonuyla alınmıştır ([olcum-pc/tidl-emulasyon.json](olcum-pc/tidl-emulasyon.json)). Seçilen **INT16 (`accuracy_level=0`, 50/1)** dosyaları ayrıca fiziksel T3 Gemstone O1 kartında (`faba859`, aynı 288 sabit çift × 3 seri tur, [olcum-o1/ozet.json](olcum-o1/ozet.json)) doğrulanmıştır: `TIDL EP` medyan `55,63` ms (`55,52–56,31`, p95 `56,22` ms, `17,98` çift/sn), O1 `OpenCV CPU` medyan `83,75` ms (`83,11–85,27`, p95 `84,82` ms, `11,94` çift/sn; `1,51×` hızlanma), yerel kartta internetsiz `olcum/calistir.py` medyan `55,69` ms (`basarili`, jüri kararı değildir) ve tüm 3 turda `0 / 3.456` göz farkı ölçülmüştür. Sıcaklık, enerji/güç tüketimi ve canlı kamera testi henüz ölçülmemiştir.

## Model neden değişti?

İlk ONNX dosyasında ara tensör boyutları yazılı değildi. Şekil bilgisi eklendiğinde de 8×8 ortalama havuzlama tek alt grafik oluşturulmasına engel oluyordu. Burada adım pencere boyuna eşit ve kenar dolgusu sıfır. Üç ardışık 2×2 ortalama, aynı 64 girdiyi eşit ağırlıkla birleştirir.

Yeni dosyada **14 ağırlık ve sapma tensörünün tamamı bayt düzeyinde aynı**. Yeniden eğitim yapılmadı. İlk sürüm ve yeni sürüm için kaydedilen en yüksek mutlak çıktı farkı OpenCV ve ONNX Runtime denemelerinde yaklaşık `3,81 × 10⁻⁶` oldu. Sabit test setinde CPU sınıfları değişmedi.

| Aşama | Sorumlu birim | Denetim |
|---|---|---|
| İşaret bulma, perspektif düzeltme ve beyaz dengesi | CPU | Dört ArUco köşesi, her gözün dış kenarları |
| 7 evrişim, 6 ReLU, 3 ortalama havuzlama | Derleyici tarafından C7x’e atanan tek alt grafik | [Düğüm numaraları](../model/artifacts/allowedNode.txt) 0–15, [girdi ve çıktı](../model/artifacts/onnxrtMetaData.txt) `rgb → slots` |
| Benzerlik, eşik, döngüleri çözme ve arayüz | CPU | Her göz için sınıf ve sıralı düzeltme önerisi |

Derleyici özetindeki sıfır CPU düğümü yalnızca ONNX ağı için geçerlidir. Görüntü hazırlama ve karar hesaplamaları bu ağın dışındadır.

## Altı derlemenin karşılaştırması

Her aday aynı 288 çiftte, 3.456 göz üzerinde değerlendirildi. Kalibrasyonda sadece `training/shapes.py` ile üretilen parçalar ve boş gözler kullanıldı. Referans FP32 OpenCV CPU çalıştırmasıdır. Fark, CPU kararından farklı sınıflandırılan göz sayısıdır.

| Tür | accuracy_level | Kare / yineleme | Makro F1 | Kaçan / 216 | Yanlış alarm / 72 | Fark |
|---|---:|---:|---:|---:|---:|---:|
| **INT16** | **0** | **50 / 1** | **%99,29** | **3** | **0** | **0** |
| INT16 | 1 | 20 / 10 | %99,17 | 4 | 0 | 1 |
| INT16 | 1 | 50 / 20 | %99,17 | 4 | 0 | 1 |
| INT8 ve seçilmiş INT16 çıkışlar | 1 | 20 / 10 | %99,17 | 4 | 0 | 1 |
| INT8 | 1 | 50 / 50 | %98,27 | 3 | 3 | 9 |
| INT8 | 1 | 20 / 10 | %98,26 | 4 | 1 | 9 |

İlk satır tüm CPU sınıflarını koruduğu için seçildi. Seçimde bu test sonuçları kullanıldığından tablo bağımsız son doğrulama sayılmaz. Ayrıca seçilen dosyalarla altı prova senaryosu ve 66 ikili takas veya taşıma kontrolü geçti. Üçlü takasların kapsamlı sınaması OpenCV CPU üzerinde yapıldı.

## Kartta doğrulama

1. [O1 rehberindeki](O1.md) ortamda `--backend tidl` ile çalıştırın. Bu seçenek hızlandırıcı başlatılamazsa hata verir. Çalışma dosyalarının SHA256 özetleri ve kullanılan model [derleme kaydında](../model/artifacts/compile_meta.json) yer alır.
2. Aynı kartta CPU ve TIDL sonuçlarını ayrı klasörlere yazın. `tests/sonuc_kontrolu.py` model, test seti, sınıf ve tahminleri kontrol eder. `--birebir` seçeneği, bir göz bile farklıysa başarısız döner.
3. Resmî ölçümü repo kökünde yapın. Çalışan motoru, O1 gecikmesini, kartın yazılım sürümünü ve farkları ayrı kaydedin. Kimlik, bağlantı bilgileri veya tam sistem günlüğü yayımlamayın.
