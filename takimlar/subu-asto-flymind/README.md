# SUBÜ ASTO Flymind

Flymind, *Drosophila melanogaster* (meyve sineği) optik lobunun biyolojik bağlantı topolojisini (**connectome**) ve Dale Yasası'nı temel alan iki ultra-hafif sinir ağıyla çift kamera görüntülerinden su şişesini tespit eder ve binoküler mesafesini tahmin eder.

## Problem ve kullanım senaryosu

Küçük robotlar, otonom araçlar ve sınırlı işlem gücüne sahip uç cihazlar (edge AI) için klasik yoğun stereo eşleştirme (`StereoSGBM`) ve milyonlarca parametreli nesne dedektörleri yüksek CPU/enerji tüketir ve gecikme üretir. Bu projede meyve sineğinin görme devrelerinden (Retina → Lamina → Medulla → Lobula/LPTC) esinlenen, toplamda yalnızca **84.164 parametreli (539 KB ONNX)** iki ağın tek çekirdek CPU'da dahi gerçek zamanlı çalışarak nesne tespiti ve mesafe ölçümü yapabilmesi hedeflenmiştir. Çıkarımın tamamı bulut veya harici sunucu olmadan doğrudan uçta (yerel/kart üzerinde) ve internet bağlantısı gerekmeden çalışır.

## Donanım düzeneği

- **Hedef platform:** T3 Gemstone O1 (TI AM67A, Quad ARM Cortex-A53 + Dual C7x-MMA 4 TOPS NPU).
- **Kamera düzeneği:** İki adet MIPI CSI kamera (`CSI0` ve `CSI1`), `~146.8 mm` taban mesafeli (*baseline*) stereo kurulum (`768×432` rektifiye görüntü, kalibrasyon dosyası: [`model/stereo_calibration.json`](model/stereo_calibration.json)).
- **Akış mimarisi:** Kameralardan alınan ham Bayer akışları rektifiye edilir; sol göz görüntüsü şişe tespiti için, sol+sağ göz çifti ise sanal foveal sakad ile şişeye odaklı binoküler mesafe tahmini için kullanılır.

## Kurulum ve çalıştırma

Referans ortam: T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) + t3-gem-o1-edgeai 11.0.

Kurulum tamamlandıktan sonra uygulama ve değerlendirme internet bağlantısı olmadan çalışır.

```bash
# Kurulum (çevrimdışı değerlendirme için yalnızca referans ortamdaki numpy, opencv ve onnxruntime yeterlidir)
pip install -r takimlar/subu-asto-flymind/requirements.txt

# test-seti/ ile çevrimdışı değerlendirme (repo kök dizininden; degerlendir.sh'ı çalıştırır)
sudo python3 olcum/calistir.py --takim subu-asto-flymind

# Canlı ROS 2 stereo akışı üzerinde merkez mesafe ölçümü
python3 takimlar/subu-asto-flymind/src/fly_depth_live.py

# Canlı ROS 2 stereo akışı üzerinde su şişesi tespiti + binoküler mesafe ölçümü
python3 takimlar/subu-asto-flymind/src/fly_bottle_live.py --threshold 0.25
```

## Model

- **Mimari:** İki görev-odaklı Drosophila konnektom ağı:
  1. **`FlyBottleConnectomeNet`** (`128×72` RGB → `64×36` ON/OFF + renk fotoreseptörleri → `ConnectomeConv2d` Retina→Lamina→Medulla→Lobula `LC11/LC4` → `18×32` retinotopik LPTC haritası, **79.803 parametre**, **0.078 GFLOPs**).
  2. **`FlyStereoDepthV3`** (`128×72` sol+sağ RGB → `36×128` yatay yüksek çözünürlüklü ON/OFF yanal inhibisyonlu bileşik göz → `ConnectomeConv2d` Retina→Lamina→Medulla → 3 ölçekli sabit merkez ROI sıfır-ortalamalı NCC + popülasyon-vektörü *soft-argmax* geometrik mesafe okuması, **4.361 parametre**, **0.069 GFLOPs**).
  - Her iki ağda eğitim boyunca FlyWire konnektom maskesi (**`0.0` sızıntı**) ve Dale Yasası nörotransmitter işaretleri (**`%0.0` ihlal**) sıkı biçimde korunmuş, ONNX dışa aktarımında `0.0` sayısal farkla standart `Conv2d` katmanlarına katlanmıştır.
- **Model biçimi:** ONNX (opset 17, FP32; yalnızca standart `Conv`, `Relu`, `AveragePool`, `Sigmoid`, `Softmax`, `ReduceMean`, `ReduceSum`, `Resize` vb. operatörler).
- **Model dosyaları:** [`model/fly_bottle_connectome.onnx`](model/fly_bottle_connectome.onnx) (316 KB), [`model/fly_stereo_depth_v3.onnx`](model/fly_stereo_depth_v3.onnx) (223 KB) ve [`model/stereo_calibration.json`](model/stereo_calibration.json).
- **Görev türü:** Nesne tespiti (su şişesi) + binoküler stereo mesafe tahmini.
- **Başarım metriği ve gerekçesi:** Birincil metrik olarak fiziksel mesafe hatasını doğrudan metre cinsinden ifade eden **Ortalama Mutlak Hata (`stereo_depth_mae_m`)** seçilmiştir; ek metriklerde gerçek/sentetik MAE, medyan hata (`MedAE`), Pearson korelasyonu (`r`) ve şişe tespiti `F1` / `precision` / `recall` / `IoU` değerleri raporlanır.
- **Eğitim verisi:**
  - *Stereo derinlik:* 3 canlı kamera oturumundan toplanan toplam 200 rektifiye stereo çiftin eğitim bölümü (150 örnek, `StereoSGBM` zayıf etiketleri) + kalibre kamera katsayısıyla ($f \cdot B = 21.4975\text{ m}\cdot\text{px}$) üretilen sentetik düzlemsel stereo kaydırmaları (`0.45–7.5 m`).
  - *Su şişesi tespiti:* COCO `val2017` (CC-BY 4.0) eğitim bölümü (146 gerçek şişe görüntüsü, 143 poligon şişe kesimi, 140 şişe-olmayan zor negatif nesne kesimi, 360 iç mekan negatif görüntüsü) + oda arka planları ve gerçek kamera su şişesi kayıtlarından ayrılan 45 eğitim karesi ile ince ayar.
- **Test verisi:** [`test-seti/`](test-seti/README.md) klasöründe eğitimden tamamen ayrılmış ve kişisel veri/yüz içermeyen toplam **123 örnek** bulunur: 35 gerçek unseen stereo çift (`0.52–6.81 m`) + 16 kalibre sentetik stereo çift (`0.55–6.50 m`) (`girdi/` + `hedef/`) ve 36 unseen COCO `val2017` şişe + 36 unseen COCO `val2017` negatif görüntü (`goruntuler/` + `etiketler/` + `siniflar.txt`).
- **Eğitim süreci:** Geliştirme bilgisayarında PyTorch (CUDA) ile eğitilmiş ve ONNX opset 17 olarak dışa aktarılmıştır; tüm eğitim ve veri hazırlama betikleri [`training/`](training/README.md) altındadır.
- **Hızlandırıcıya derleme:** Modeller TI AM67A C7x-MMA NPU (TIDL) ile uyumlu standart ONNX operatörleriyle dışa aktarılmıştır; bu sürümde değerlendirme betiği taşınabilirlik ve sıfır ek bağımlılık için doğrudan `CPUExecutionProvider` (tek çekirdek) üzerinde çalışır.
- **Hızlandırıcıda / CPU'da çalışan kısım:** Mevcut sürümde tüm çıkarım (`Conv`, `AveragePool`, `NCC`, `Softmax`) tek çekirdek CPU üzerinde `~5.25 ms` toplam gecikmeyle çalışmaktadır; TIDL INT8 derlemesiyle `Conv` gövdesi C7x-MMA NPU'ya aktarılabilir.
- **Hazır model kullanıldıysa:** Kullanılmadı; iki ağ da sıfırdan Drosophila konnektom mimarisiyle tasarlanıp eğitildi.

## Sonuçlar

[`src/degerlendir.py`](src/degerlendir.py) ile [`test-seti/`](test-seti/README.md) (123 örnek, tek çekirdek CPU ONNXRuntime) üzerinde elde edilen sonuçlar:

| | Değer |
|---|---|
| `stereo_depth_mae_m` (51 stereo çifti ort.) | `1.0467 m` (MedAE `0.541 m`, `r = 0.761`) |
| Sentetik / Gerçek stereo MAE | `0.109 m` (kalibre) / `1.475 m` (MedAE `0.967 m`) |
| Şişe tespiti (72 görülmemiş COCO görüntüsü) | `F1 = 0.610` (Recall `0.694`, Precision `0.544`) |
| Birleşik hat FPS (tespit + derinlik, 1 çekirdek CPU) | `190.5 FPS` |
| Gecikme ortalama / p95 (ms) | `5.25 ms` / `6.61 ms` (`1.36 ms` şişe + `3.89 ms` stereo) |

Karşılaştırma ölçümleri ([`docs/fly_stereo_depth_comparison.json`](docs/fly_stereo_depth_comparison.json)):
- **Klasik çift geçişli `StereoSGBM` (`768×432`) vs `FlyStereoDepthV3`:** Aynı geliştirme bilgisayarında `StereoSGBM` **`49.88 ms` (20 FPS)** sürerken `FlyStereoDepthV3` tek çekirdek CPU'da **`3.14 ms` (318 FPS)** ile **~15.9× daha hızlı** çalışmakta ve SGBM'nin geçersiz (`None`) döndüğü düşük dokulu bölgelerde de kesintisiz tahmin üretmektedir.
- **Gerçek kamera şişe holdout değerlendirmesi ([`docs/fly_bottle_metrics.json`](docs/fly_bottle_metrics.json)):** Ayrı tutulan 15 gerçek kamera karesinde ortalama kutu örtüşmesi **IoU `0.704`**, açık tutulan şişede **6/6 yakalama**, şişesiz yüz zor negatiflerinde **`%0.0`** ve boş odada **`%2.0`** yanlış alarm elde edilmiştir.

## Demo videosu

[SUBÜ ASTO Flymind demosunu YouTube'da izle](https://youtu.be/oFnM-DzEzNg)

## Bu yarışmadaki katkı

Proje bu yarışma için geliştirilmiştir: Drosophila optik lob konnektom kısıtları ve Dale Yasası korunarak su şişesi tespiti (`FlyBottleConnectomeNet`) ve yüksek yatay çözünürlüklü binoküler derinlik tahmini (`FlyStereoDepthV3`) için iki ultra-hafif ONNX modeli sıfırdan tasarlanmış, eğitilmiş ve canlı stereo kamera akışına entegre edilmiştir.

## Kullanılan yapay zekâ araçları

Kod geliştirme, mimari deneyler, performans analizi ve dokümantasyon süreçlerinde Google Antigravity ve ChatGPT asistanlarından yararlanılmıştır.

## Takım ve lisans

- **Takım:** SUBÜ ASTO Flymind
- **Takım Kaptanı:** wroomhers
- **Üyeler:** wroomhers
- **Danışman:** Yok (üniversite takımı)
- **Lisans:** Bu repodaki çalışmalar referans repodaki lisans koşullarına tabidir; [LICENSE](LICENSE) dosyasına bakın.
- **Üçüncü taraf model, veri seti ve kütüphaneler:**
  - COCO 2017 veri seti (https://cocodataset.org — CC-BY 4.0)
  - PyTorch (BSD-3-Clause), ONNX & ONNXRuntime (MIT / Apache-2.0), OpenCV (Apache-2.0), NumPy (BSD-3-Clause)
